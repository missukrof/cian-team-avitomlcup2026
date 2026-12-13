"""Orthogonal TabR-Sink + SessionConv + ClickContrast Cold-Aware Dual-Teacher ranker (TabR-Conv V2)."""

from __future__ import annotations

import copy
import importlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn


LOGGER = logging.getLogger(__name__)
import os

C46A_ROOT = Path(os.environ.get("AVITO_C46A_ROOT", "work/fresh12_1126/c46a"))
DATA_ROOT = Path(os.environ.get("AVITO_FRESH_ROOT", "work/fresh_1113/data"))
SRC_DIR = Path(__file__).resolve().parent
RUNS_ROOT = Path(os.environ.get("AVITO_C46A_RUNS", str(C46A_ROOT / "runs")))


def load_cadg_module() -> Any:
    """Import cadg_train module for shared data, losses, and optimizers."""
    src_str = str(SRC_DIR)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    return importlib.import_module("cadg_train")


# Адаптация блока HistoryRetrieval из avito_ranker/model/blocks.py (публичное решение участника hivaze, https://github.com/hivaze/avito-personal-ranking-2026, коммит aeb69b7 от 20.11.2026, лицензия MIT):
# та же архитектура и константы, переименованы переменные, ReLU заменён на GELU.
class TabrSinkRetrieval(nn.Module):
    """TabR-style top-K history neighbour lookup with learnable sink slot and 64D key differences."""

    KEY_DIM = 64
    NUM_REC_BUCKETS = 9

    def __init__(self, dim: int, num_slots: int = 16, drop: float = 0.1) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.key_proj = nn.Linear(128, self.KEY_DIM, bias=False)
        self.sim_scale = nn.Parameter(torch.tensor(4.0))
        self.type_bias = nn.Embedding(16, 1)
        nn.init.zeros_(self.type_bias.weight)
        self.sink = nn.Parameter(torch.zeros(1))
        self.et_emb = nn.Embedding(16, dim)
        self.es_emb = nn.Embedding(32, dim)
        self.rec_emb = nn.Embedding(self.NUM_REC_BUCKETS, dim)
        self.diff_in = nn.Linear(self.KEY_DIM, 128)
        self.diff_out = nn.Linear(128, dim, bias=False)
        self.dropout = nn.Dropout(drop)
        self.val_norm = nn.LayerNorm(dim)
        self.out_proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        cand_emb: torch.Tensor,
        hist_emb: torch.Tensor,
        hist_valid: torch.Tensor,
        cand_has_emb: torch.Tensor,
        packed_hist: torch.Tensor,
        sim_ch: torch.Tensor,
    ) -> torch.Tensor:
        bsz, max_cand, _ = cand_emb.shape
        max_hist = hist_emb.shape[1]
        slots = min(self.num_slots, max_hist)

        top_sim, top_idx = (
            sim_ch.float()
            .masked_fill(~hist_valid[:, None, :], -2.0)
            .topk(slots, dim=-1)
        )
        valid_slot = (top_sim > -1.5) & cand_has_emb[..., None]

        cand_key = self.key_proj(cand_emb)
        hist_key = self.key_proj(hist_emb)
        flat_idx = (
            top_idx
            + (torch.arange(bsz, device=cand_emb.device) * max_hist)[:, None, None]
        ).reshape(-1)
        nbr_key = hist_key.reshape(bsz * max_hist, -1)[flat_idx].view(
            bsz, max_cand, slots, -1
        )
        key_diff = cand_key[:, :, None, :] - nbr_key

        etype = ((packed_hist >> 8) & 255).clamp(max=15)
        esrc = ((packed_hist >> 16) & 255).clamp(max=31)
        nbr_et = etype.reshape(-1)[flat_idx].view(bsz, max_cand, slots)
        nbr_es = esrc.reshape(-1)[flat_idx].view(bsz, max_cand, slots)
        rec_b = (
            torch.floor(torch.log2(1.0 + top_idx.float()))
            .long()
            .clamp(max=self.NUM_REC_BUCKETS - 1)
        )

        with torch.autocast("cuda", enabled=False):
            logits = (
                -(key_diff.float() ** 2).sum(dim=-1)
                + self.sim_scale.float() * top_sim
                + self.type_bias(nbr_et).squeeze(-1).float()
            )
            logits = logits.masked_fill(~valid_slot, float("-inf"))
            logits_with_sink = torch.cat(
                [self.sink.float().expand(bsz, max_cand, 1), logits], dim=-1
            )
            weights = torch.softmax(logits_with_sink, dim=-1)

        val = (
            self.et_emb(nbr_et)
            + self.es_emb(nbr_es)
            + self.rec_emb(rec_b)
            + self.diff_out(self.dropout(fn.gelu(self.diff_in(key_diff))))
        )
        summary = (weights[..., 1:, None].to(val.dtype) * self.val_norm(val)).sum(dim=2)
        return self.out_proj(summary)


def compute_click_view_contrast(
    cand_emb: torch.Tensor,
    hist_emb: torch.Tensor,
    hist_valid: torch.Tensor,
    packed_hist: torch.Tensor,
    sim_ch: torch.Tensor,
) -> torch.Tensor:
    """Retrieve separate content summaries for all valid history vs deep/click events (bug-fixed h_emb>=0)."""
    age = torch.arange(hist_emb.shape[1], device=hist_emb.device, dtype=torch.float32)
    logits = 12.0 * sim_ch.float() - 0.5 * torch.log1p(age / 8.0)[None, None, :]
    etype = (packed_hist >> 8) & 255
    esrc = (packed_hist >> 16) & 255
    is_deep = ((etype == 1) & (esrc == 1)) | (etype >= 3)

    pools: list[torch.Tensor] = []
    for mask in (hist_valid, hist_valid & is_deep):
        has_any = mask.any(dim=1)[:, None, None]
        safe_logits = logits.masked_fill(~mask[:, None, :], -1e4)
        attn = torch.softmax(safe_logits, dim=-1) * mask[:, None, :].float()
        pooled = (
            fn.normalize(torch.bmm(attn, hist_emb.float()), dim=-1) * has_any.float()
        )
        pools.append(pooled)

    all_nbr, deep_nbr = pools[0], pools[1]
    cand_f32 = cand_emb.float()
    return torch.cat(
        [
            16.0 * cand_f32 * all_nbr,
            16.0 * cand_f32 * deep_nbr,
            4.0 * (deep_nbr - all_nbr),
        ],
        dim=-1,
    )


def build_tabr_conv_ranker(
    cadg_mod: Any,
    base_module: Any,
    args: Any,
    xf_names: list[str],
    xf_dims: list[int],
    xfr_dims: list[int],
    model_opt: dict[str, Any],
) -> nn.Module:
    """Build orthogonal TabR-Sink + SessionConv1d + ClickContrast ranker."""
    ist_xf_idx = next((i for i, n in enumerate(xf_names) if n.startswith("ist2")), -1)

    class TabrConvCadgRanker(base_module.Ranker):
        def __init__(self) -> None:
            super().__init__(
                d=args.d,
                heads=args.heads,
                nh=args.nh,
                nc=args.nc,
                drop=args.drop,
                hmax=args.hmax,
                selfattn=True,
                simbias=True,
                feedctx=True,
                i2v=0,
                cf=args.cf,
                xf=xf_dims,
                xr=xfr_dims,
                opt=model_opt,
            )
            cadg_mod.replace_with_gated_attention(self, args.d, args.heads, args.drop)
            self.session_conv5 = nn.Conv1d(
                args.d, args.d, kernel_size=5, padding=2, groups=args.d
            )
            self.session_conv_proj = nn.Linear(args.d, args.d)
            nn.init.zeros_(self.session_conv_proj.weight)
            nn.init.zeros_(self.session_conv_proj.bias)

            self.tabr_retrieval = TabrSinkRetrieval(
                args.d, num_slots=16, drop=args.drop
            )
            self.contrast_proj = nn.Linear(384, args.d)
            nn.init.zeros_(self.contrast_proj.weight)
            nn.init.zeros_(self.contrast_proj.bias)

            self.cand_graph_weights = nn.Parameter(torch.zeros(args.nc, args.heads, 4))
            self.NF = self.NF + cadg_mod.KNN_FEATURE_DIM + cadg_mod.EXTRA_DENSE_DIM
            self.num = nn.Sequential(
                nn.Linear(self.NF, 2 * args.d), nn.GELU(), nn.Linear(2 * args.d, args.d)
            )
            self.wide = nn.Linear(self.NF, 2)
            nn.init.zeros_(self.wide.weight)
            nn.init.zeros_(self.wide.bias)

        def numfeat(self, batch: dict[str, Any], sim_ch: torch.Tensor) -> torch.Tensor:
            features = super().numfeat(batch, sim_ch)
            cand_cos = torch.bmm(batch["Ec"], batch["Ec"].transpose(1, 2)).float()
            knn_feats = cadg_mod.compute_knn_feed_features(batch, sim_ch, cand_cos)
            extra_feats = cadg_mod.compute_extra_dense_features(
                base_module, batch, sim_ch, ist_xf_idx
            )
            return torch.cat([features, knn_feats, extra_feats], dim=2)

        def forward(self, batch: dict[str, Any]) -> torch.Tensor:
            cand_mask = batch["cm"]
            hist_mask = batch["hm"]
            hist_valid = hist_mask & (batch["he"] >= 0)
            bsz = cand_mask.shape[0]
            max_hist = hist_mask.shape[1]

            sim_ch = torch.bmm(batch["Ec"], batch["Eh"].transpose(1, 2))
            with torch.autocast("cuda", enabled=False):
                raw_x = self.numfeat(batch, sim_ch.float())
                wide_in = (
                    torch.nan_to_num(raw_x, nan=0.0, posinf=15.0, neginf=-15.0).clamp(
                        -15.0, 15.0
                    )
                    / 4.0
                )
                contrast_raw = compute_click_view_contrast(
                    batch["Ec"], batch["Eh"], hist_valid, batch["hx"], sim_ch
                )

            packed_hist = batch["hx"]
            recency_idx = torch.arange(max_hist, device=cand_mask.device)[
                None, :
            ].expand(bsz, max_hist)
            hist_tok = (
                self.history_tokens(batch["Eh"], packed_hist) * hist_mask[..., None]
            )
            conv_feat = fn.gelu(
                self.session_conv5(hist_tok.transpose(1, 2)).transpose(1, 2)
            )
            hist_tok = (hist_tok + self.session_conv_proj(conv_feat)) * hist_mask[
                ..., None
            ]

            user_tok = self.user(batch["ue"] / 128.0)[:, None, :]
            mem = self.hin(torch.cat([user_tok, hist_tok], dim=1))
            mem_mask = torch.cat(
                [
                    torch.ones(bsz, 1, dtype=torch.bool, device=cand_mask.device),
                    hist_mask,
                ],
                dim=1,
            )
            hmask = mem_mask[:, None, None, :]

            num_tok = self.num(raw_x.to(mem.dtype))
            base_cand = (
                self.item(batch["Ec"]) + self.cat(batch["cat"]) + num_tok + user_tok
            )
            if self.h2c:
                cand_init = self.cin(base_cand)
                mem = mem + self.h2c_at(
                    self.h2c_n(mem), cand_init, cand_mask[:, None, None, :]
                )
            for hist_layer in self.hl:
                mem = hist_layer(mem, hmask)

            top_k = min(10, max_hist)
            mean_h10 = fn.normalize(
                (batch["Eh"][:, :top_k] * hist_valid[:, :top_k, None]).sum(1), dim=-1
            )
            user_unit = fn.normalize(batch["ue"], dim=-1)
            up_in = (
                torch.cat(
                    [
                        batch["Ec"] * user_unit[:, None, :],
                        batch["Ec"] * mean_h10[:, None, :],
                    ],
                    dim=2,
                )
                * 11.3
            )
            up_tok = self.up(up_in.to(mem.dtype))

            tabr_tok = self.tabr_retrieval(
                batch["Ec"],
                batch["Eh"],
                hist_valid,
                (batch["ce"] >= 0) & cand_mask,
                packed_hist,
                sim_ch,
            )
            contrast_tok = self.contrast_proj(contrast_raw.to(mem.dtype))

            if "prand" in batch:
                prob_rand = batch["prand"][:, None, None].to(mem.dtype)
                dom_tok = (1.0 - prob_rand) * self.dom.weight[0][
                    None, None, :
                ] + prob_rand * self.dom.weight[1][None, None, :]
            else:
                dom_tok = self.dom.weight[1][None, None, :]

            cand_state = (
                self.cin(up_tok + base_cand + dom_tok) + tabr_tok + contrast_tok
            )
            return self._run_cand_layers(
                batch,
                cand_state,
                mem,
                mem_mask,
                sim_ch,
                packed_hist,
                recency_idx,
                wide_in,
            )

        def _run_cand_layers(
            self,
            batch: dict[str, Any],
            cand_state: torch.Tensor,
            mem: torch.Tensor,
            mem_mask: torch.Tensor,
            sim_ch: torch.Tensor,
            packed_hist: torch.Tensor,
            recency_idx: torch.Tensor,
            wide_in: torch.Tensor,
        ) -> torch.Tensor:
            cand_mask = batch["cm"]
            hist_mask = batch["hm"]
            bsz, max_cand = cand_mask.shape
            max_hist = hist_mask.shape[1]

            zero_u = torch.zeros(
                bsz, max_cand, 1, device=sim_ch.device, dtype=sim_ch.dtype
            )
            sim_with_user = torch.cat([zero_u, sim_ch], dim=2)
            neg_hist = torch.zeros(
                bsz, 1, 1, 1 + max_hist, device=sim_ch.device, dtype=mem.dtype
            ).masked_fill(~mem_mask[:, None, None, :], float("-inf"))

            etype = (packed_hist >> 8) & 255
            esrc = (packed_hist >> 16) & 255
            buckets = torch.tensor(
                [1, 3, 10, 30, 60, 100, 180], device=recency_idx.device
            )
            rec_bucket = torch.bucketize(recency_idx.contiguous(), buckets)
            gate = (
                self.pb_et(etype.clamp(max=15))
                + self.pb_es(esrc.clamp(max=31))
                + self.pb_rc(rec_bucket)
            ).view(bsz, max_hist, self.nc, self.heads)
            same_ch = (
                (batch["cat"][:, :, None] == (packed_hist & 255)[:, None, :])
                & hist_mask[:, None, :]
            ).float()
            sim_f32 = sim_ch.float()
            zero_col = torch.zeros(bsz, 1, max_cand, 1, device=sim_ch.device)

            cand_cos = torch.bmm(batch["Ec"], batch["Ec"].transpose(1, 2)).float()
            same_cc = (
                (batch["cat"][:, :, None] == batch["cat"][:, None, :])
                & cand_mask[:, None, :]
            ).float()
            neg_cand = torch.zeros(
                bsz, 1, 1, max_cand, device=sim_ch.device, dtype=mem.dtype
            ).masked_fill(~cand_mask[:, None, None, :], float("-inf"))

            for layer_idx, cand_layer in enumerate(self.cl):
                alpha_l = self.alpha[layer_idx].to(mem.dtype)[None, :, None, None]
                xmask = alpha_l * sim_with_user[:, None].to(mem.dtype) + neg_hist

                weights_pb = self.pb_w[layer_idx].float()
                gate_layer = (
                    gate[:, :, layer_idx, :].permute(0, 2, 1)[:, :, None, :].float()
                )
                pb_term = (
                    weights_pb[None, :, None, None, 0] * (sim_f32 * sim_f32)[:, None]
                    + weights_pb[None, :, None, None, 1] * same_ch[:, None]
                    + weights_pb[None, :, None, None, 2] * (sim_f32 * same_ch)[:, None]
                    + gate_layer * sim_f32[:, None]
                )
                pb_pad = torch.cat(
                    [zero_col.expand(bsz, self.heads, max_cand, 1), pb_term], dim=3
                )
                xmask = xmask + pb_pad.to(mem.dtype)

                weights_cg = self.cand_graph_weights[layer_idx].float()
                cg_bias = (
                    weights_cg[None, :, None, None, 0] * cand_cos[:, None]
                    + weights_cg[None, :, None, None, 1]
                    * (cand_cos * cand_cos)[:, None]
                    + weights_cg[None, :, None, None, 2] * same_cc[:, None]
                    + weights_cg[None, :, None, None, 3] * (cand_cos * same_cc)[:, None]
                )
                layer_cmask = cg_bias.to(mem.dtype) + neg_cand
                cand_state = cand_layer(cand_state, layer_cmask, mem, xmask)

            with torch.autocast("cuda", enabled=False):
                scores = self.out(cand_state.float()) + self.wide(wide_in)
            return scores

    return TabrConvCadgRanker()


def build_v2_optimizers(
    model: nn.Module,
    adam_lr: float,
    muon_mult: float,
) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
    """Split v2 parameters into 2D Muon matrices and AdamW groups."""
    excluded = (
        "revtab",
        "out.",
        "wide.",
        "cat",
        "pb_",
        "dom",
        "et",
        "es",
        "rc",
        "cand_graph_weights",
        "type_bias",
        "et_emb",
        "es_emb",
        "rec_emb",
        "session_conv",
        "out_proj",
        "contrast_proj",
    )
    muon_params = [
        param
        for name, param in model.named_parameters()
        if param.ndim == 2
        and min(param.shape) >= 16
        and not any(tok in name for tok in excluded)
    ]
    muon_ids = {id(param) for param in muon_params}
    decay_params = [
        param
        for name, param in model.named_parameters()
        if param.ndim >= 2 and id(param) not in muon_ids and name != "revtab"
    ]
    nodecay_params = [param for _, param in model.named_parameters() if param.ndim < 2]
    opt_muon = torch.optim.Muon(
        muon_params, lr=adam_lr * muon_mult, weight_decay=0.01, momentum=0.95
    )
    opt_adam = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.01, "m": 1.0},
            {"params": nodecay_params, "weight_decay": 0.0, "m": 1.0},
            {"params": [model.revtab], "weight_decay": 0.0, "m": 30.0},
        ],
        lr=adam_lr,
        betas=(0.9, 0.98),
    )
    LOGGER.info(
        "MUON_V2_INIT %d matrices lr_m=%.5f adam_lr=%.5f",
        len(muon_params),
        adam_lr * muon_mult,
        adam_lr,
    )
    return opt_muon, opt_adam


def main() -> None:
    """Train orthogonal TabR-Sink + SessionConv + ClickContrast ranker and predict test."""
    cadg_mod = load_cadg_module()
    args = cadg_mod.parse_args()
    base_module = cadg_mod.load_base_module()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    out_dir = RUNS_ROOT / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    model_opt = {
        "kp": True,
        "pbias": True,
        "uprod": True,
        "itemmlp": True,
        "h2c": True,
        "f5w_drop": args.f5w_drop,
    }
    base_module.OPT.clear()
    base_module.OPT.update(model_opt)

    prandom_arr = None
    if args.prandom_path is not None:
        prandom_arr = (
            np.nan_to_num(np.load(args.prandom_path), nan=0.0)
            .clip(0.0, 1.0)
            .astype(np.float32)
        )

    t_load = time.time()
    val_split = base_module.Split(
        "val",
        device,
        args.hmax,
        emb_gpu=True,
        E2=None,
        cf=args.cf,
        xf=args.xf,
        xfr=args.xfr,
    )
    cadg_mod.attach_split_extensions(val_split, "val", None, None, None, 0.0)
    train_split = base_module.Split(
        "train",
        device,
        args.hmax,
        emb_gpu=False,
        E2=None,
        cf=args.cf,
        xf=args.xf,
        xfr=args.xfr,
    )
    cadg_mod.attach_split_extensions(
        train_split,
        "train",
        prandom_arr,
        args.warm_teacher,
        args.cold_teacher,
        args.covis_extra_drop,
    )
    LOGGER.info(
        "loaded v2 splits in %.1fs | train feeds=%d",
        time.time() - t_load,
        train_split.N,
    )

    val_clean_mask = np.load(DATA_ROOT / "feat/val_clean_feed_mask.npy").astype(bool)
    val_ist_p = DATA_ROOT / "feat/val_ist2c.npy"
    val_ist = np.load(
        val_ist_p if val_ist_p.exists() else DATA_ROOT / "feat/val_ist2.npy",
        mmap_mode="r",
    )[:, 0]
    val_starts = np.r_[0, np.cumsum(val_split.M)[:-1]]
    val_cold_frac = (
        np.add.reduceat((val_ist == 0).astype(np.float64), val_starts) / val_split.M
    )
    val_cold_b3_mask = val_clean_mask & (val_cold_frac >= 0.45)

    xf_names = [x for x in args.xf.split(",") if x]
    xf_dims = [arr.shape[1] for arr in val_split.xfs]
    xfr_dims = [arr.shape[1] for arr in val_split.xrs]
    model = build_tabr_conv_ranker(
        cadg_mod, base_module, args, xf_names, xf_dims, xfr_dims, model_opt
    ).to(device)
    LOGGER.info(
        "v2 params=%.2fM NF=%d",
        sum(p.numel() for p in model.parameters()) / 1e6,
        model.NF,
    )

    opt_muon, opt_adam = build_v2_optimizers(model, args.lr, args.muon_mult)
    ema_model = copy.deepcopy(model).eval() if args.ema > 0 else None
    if ema_model is not None:
        for param in ema_model.parameters():
            param.requires_grad_(False)

    best_ndcg, best_ema, killed = cadg_mod.run_training_loop(
        base_module,
        model,
        ema_model,
        train_split,
        val_split,
        prandom_arr,
        opt_muon,
        opt_adam,
        val_cold_b3_mask,
        val_clean_mask,
        out_dir,
        args,
    )
    LOGGER.info(
        "DONE v2 best=%.5f best_ema=%.5f killed=%s", best_ndcg, best_ema, killed
    )
    if args.smoke_steps > 0 and not (out_dir / "ema.pt").exists():
        torch.save(
            {"model": (ema_model or model).state_dict(), "step": args.smoke_steps},
            out_dir / "ema.pt",
        )
    if args.predict_test and not killed and args.smoke_steps == 0:
        cadg_mod.predict_test_splits(
            base_module, model, val_split, out_dir, args, device
        )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )
    main()
