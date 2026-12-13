"""Cold-Aware Dual-Teacher Gated-Wide StatGraph ranker (CADG V1)."""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn


LOGGER = logging.getLogger(__name__)
FRESH_ROOT = Path(os.environ.get("AVITO_FRESH_ROOT", "work/fresh_1113/data"))
FRESH2_ROOT = Path(os.environ.get("AVITO_FRESH2_ROOT", "work/fresh2_1117/data"))
FRESH4_ROOT = Path(os.environ.get("AVITO_FRESH4_ROOT", "work/fresh4_1118/data"))
FRESH7_ROOT = Path(os.environ.get("AVITO_FRESH7_ROOT", "work/fresh7_1120/data"))
C46A_ROOT = Path(os.environ.get("AVITO_C46A_ROOT", "work/fresh12_1126/c46a"))
DATA_ROOT = FRESH_ROOT
SRC_DIR = Path(__file__).resolve().parent
RUNS_ROOT = Path(os.environ.get("AVITO_C46A_RUNS", str(C46A_ROOT / "runs")))

KNN_FEATURE_DIM = 12
EXTRA_DENSE_DIM = 38
KNN_NEIGHBORS = 5
DUPLICATE_COS_THRESHOLD = 0.85
NUM_ETYPES = 10


def load_base_module() -> Any:
    """Import base nn7d module and register extended feature paths."""
    src_str = str(SRC_DIR)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    mod = importlib.import_module("nn7d_base")

    def extended_fpath(split_name: str, feat_key: str) -> str:
        if feat_key == "stat27":
            return str(C46A_ROOT / "feat" / f"{split_name}_stat27.npy")
        if feat_key == "f5w":
            if split_name == "train":
                return str(FRESH4_ROOT / "feat/train_f5wt.npy")
            return str(FRESH_ROOT / "feat" / f"{split_name}_f5w.npy")
        if feat_key == "prev2t":
            return str(FRESH_ROOT / "feat" / f"{split_name}_prev2t.npy")
        if feat_key == "multigap":
            return str(FRESH7_ROOT / "matching/multigap" / f"{split_name}.npy")
        if feat_key == "ist2c":
            if split_name == "train":
                return str(FRESH2_ROOT / "feat/train_ist2c.npy")
            p_c = FRESH_ROOT / "feat" / f"{split_name}_ist2c.npy"
            return str(
                p_c if p_c.exists() else FRESH_ROOT / "feat" / f"{split_name}_ist2.npy"
            )
        if feat_key == "ist2vt":
            p_vt = FRESH4_ROOT / "feat" / f"{split_name}_ist2vt.npy"
            return str(
                p_vt
                if p_vt.exists()
                else FRESH_ROOT / "feat" / f"{split_name}_ist2.npy"
            )
        if feat_key == "covis2":
            return str(FRESH_ROOT / "feat" / f"{split_name}_covis2.npy")
        raise FileNotFoundError(f"Unknown feature {split_name}_{feat_key}")

    mod.fpath = extended_fpath
    return mod


def sync_artifact_noop(
    local_path: Path, artifact_sync_dest: str, wait: bool = False
) -> None:
    """Disabled in code-only reproducibility mode."""
    _ = (local_path, artifact_sync_dest, wait)


class GatedAttn(nn.Module):
    """Multi-head QK-RMSNorm attention with elementwise sigmoid output gate."""

    def __init__(self, dim: int, heads: int, drop: float = 0.0) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.gate = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.drop = drop

    def forward(
        self, x: torch.Tensor, mem: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        bsz, len_q, dim = x.shape
        len_k = mem.shape[1]
        query = self.q(x).view(bsz, len_q, self.heads, self.head_dim).transpose(1, 2)
        key_raw, val_raw = self.kv(mem).chunk(2, dim=-1)
        key_t = key_raw.view(bsz, len_k, self.heads, self.head_dim).transpose(1, 2)
        val_t = val_raw.view(bsz, len_k, self.heads, self.head_dim).transpose(1, 2)
        query = fn.rms_norm(query, (self.head_dim,), eps=1e-6)
        key_t = fn.rms_norm(key_t, (self.head_dim,), eps=1e-6)
        attn_drop = self.drop if self.training else 0.0
        out = fn.scaled_dot_product_attention(
            query, key_t, val_t, attn_mask=mask, dropout_p=attn_drop
        )
        merged = out.transpose(1, 2).reshape(bsz, len_q, dim)
        return self.o(merged * torch.sigmoid(self.gate(x)))


def replace_with_gated_attention(
    ranker: nn.Module, dim: int, heads: int, drop: float
) -> None:
    """Upgrade all standard Attn blocks in HistLayer, h2c, and CandLayer to GatedAttn."""
    if getattr(ranker, "h2c", False):
        ranker.h2c_at = GatedAttn(dim, heads, drop)
    for hist_layer in ranker.hl:
        hist_layer.at = GatedAttn(dim, heads, drop)
    for cand_layer in ranker.cl:
        if getattr(cand_layer, "sa", False):
            cand_layer.at = GatedAttn(dim, heads, drop)
        cand_layer.ca = GatedAttn(dim, heads, drop)


def attach_split_extensions(
    split: Any,
    split_name: str,
    prandom_arr: np.ndarray | None,
    warm_teacher_path: Path | None,
    cold_teacher_path: Path | None,
    covis_extra_drop: float,
) -> None:
    """Attach h_item_id, user_id, prandom, structured cold-dropout, and dual teachers to Split."""
    big = split_name == "train"
    arr_dir = DATA_ROOT / f"{split_name}_arrs"
    if not arr_dir.exists():
        arr_dir = DATA_ROOT / split_name
    split.hist_item_arr = np.load(
        arr_dir / "h_item_id.npy", mmap_mode="r" if big else None
    )
    split.uid = np.load(arr_dir / "user_id.npy").astype(np.int64)
    split.prandom = prandom_arr if big else None
    split.warm_teacher = (
        np.load(warm_teacher_path, mmap_mode="r")
        if (big and warm_teacher_path)
        else None
    )
    split.cold_teacher = (
        np.load(cold_teacher_path, mmap_mode="r")
        if (big and cold_teacher_path)
        else None
    )
    split.covis_extra_drop = covis_extra_drop
    split.colddrop = 0.0

    orig_batch = split.batch

    def custom_batch(ids: np.ndarray) -> dict[str, Any]:
        out = orig_batch(ids)
        src = out["src"]
        bsz, max_cand = out["cm"].shape
        max_hist = out["hm"].shape[1]

        cand_lens = split.M[ids]
        hist_lens = np.minimum(split.H[ids], split.hmax)
        row_cand = np.repeat(np.arange(bsz), cand_lens)
        col_cand = np.arange(cand_lens.sum()) - np.repeat(
            np.cumsum(cand_lens) - cand_lens, cand_lens
        )
        row_hist = np.repeat(np.arange(bsz), hist_lens)
        col_hist = np.arange(hist_lens.sum()) - np.repeat(
            np.cumsum(hist_lens) - hist_lens, hist_lens
        )
        src_hist = np.repeat(split.hoff[ids], hist_lens) + col_hist

        hist_items = np.full((bsz, max_hist), -1, dtype=np.int64)
        if len(src_hist) > 0 and len(row_hist) == out["hm"].sum().item():
            hist_items[row_hist, col_hist] = split.hist_item_arr[src_hist]
        out["hi"] = torch.from_numpy(hist_items)
        out["uid_zero"] = torch.from_numpy((split.uid[ids] == 0).astype(np.float32))

        if split_name == "train":
            apply_structured_colddrop_and_teacher(
                split, out, src, row_cand, col_cand, bsz, max_cand
            )
            if split.prandom is not None:
                out["prand"] = torch.from_numpy(split.prandom[ids].astype(np.float32))
        return out

    def custom_to_dev(raw: dict[str, Any]) -> dict[str, Any]:
        dev_dict = {
            key: (val.to(split.dev, non_blocking=True) if torch.is_tensor(val) else val)
            for key, val in raw.items()
        }
        emb_table = split.E
        ce_idx = dev_dict["ce"]
        he_idx = dev_dict["he"]

        raw_c = (
            emb_table[ce_idx.clamp(min=0).to(emb_table.device)].to(split.dev).float()
        )
        valid_c = (ce_idx >= 0).unsqueeze(-1)
        raw_c = raw_c * valid_c
        dev_dict["c_norm_log"] = torch.log1p(raw_c.norm(dim=-1)) * (ce_idx >= 0).float()
        dev_dict["dot_user"] = (raw_c * dev_dict["ue"][:, None, :]).sum(
            dim=-1
        ) / 10_000.0
        dev_dict["Ec"] = fn.normalize(raw_c, dim=-1) * valid_c

        raw_h = (
            emb_table[he_idx.clamp(min=0).to(emb_table.device)].to(split.dev).float()
        )
        valid_h = (he_idx >= 0).unsqueeze(-1)
        dev_dict["Eh"] = fn.normalize(raw_h, dim=-1) * valid_h
        return dev_dict

    split.batch = custom_batch
    split.to_dev = custom_to_dev


def apply_structured_colddrop_and_teacher(
    split: Any,
    out: dict[str, Any],
    src: np.ndarray,
    row_cand: np.ndarray,
    col_cand: np.ndarray,
    bsz: int,
    max_cand: int,
) -> None:
    """Apply feed-correlated structured cold-dropout and assemble Cold-Aware Dual-Teacher targets."""
    rng = np.random.default_rng()
    regime = rng.random(bsz)
    p_feed = np.where(
        regime < 0.15,
        rng.uniform(0.0, 0.15, bsz),
        np.where(
            regime < 0.85, rng.uniform(0.15, 0.65, bsz), rng.uniform(0.65, 0.92, bsz)
        ),
    )
    cd_flat = rng.random(len(src)) < p_feed[row_cand]
    cd_mask = np.zeros((bsz, max_cand), dtype=bool)
    cd_mask[row_cand, col_cand] = cd_flat
    cdt = torch.from_numpy(cd_mask)

    for idx_xf, xf_name in enumerate(split.xfn):
        xx = out[f"xf{idx_xf}"]
        if xf_name.startswith("covis"):
            xx[cdt] = 0.0
            if split.covis_extra_drop > 0.0:
                extra_mask = (
                    torch.from_numpy(
                        rng.random((bsz, max_cand)) < split.covis_extra_drop
                    )
                    & out["cm"]
                )
                xx[extra_mask] = 0.0
        elif xf_name.startswith("ist2"):
            prior = torch.tensor([0.0, 0.0, 1.0, 0.4, 0.0, 0.0], dtype=xx.dtype)
            keep_expo = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=xx.dtype)
            xx[cdt] = prior + xx[cdt] * keep_expo

    if "cfx" in out:
        cf_keep = torch.tensor([0.0] * 14 + [1.0, 0.0], dtype=out["cfx"].dtype)
        out["cfx"][cdt] = out["cfx"][cdt] * cf_keep

    for idx_xr, xr_arr in enumerate(split.xrs):
        if xr_arr.shape[1] == 3:
            out[f"xr{idx_xr}"][cdt] = torch.tensor(
                [0.0, 0.0, 0.25], dtype=out[f"xr{idx_xr}"].dtype
            )

    if split.warm_teacher is not None and split.cold_teacher is not None:
        ist_idx = next((i for i, n in enumerate(split.xfn) if n.startswith("ist2")), -1)
        has_ist = (
            (out[f"xf{ist_idx}"][row_cand, col_cand, 0].numpy() > 1e-5)
            if ist_idx >= 0
            else np.zeros(len(src), dtype=bool)
        )
        has_cf = (
            (np.abs(out["cfx"][row_cand, col_cand, :14].numpy()).sum(axis=1) > 1e-5)
            if "cfx" in out
            else np.zeros(len(src), dtype=bool)
        )
        eff_cold = cd_flat | ((~has_ist) & (~has_cf))

        t_cold = np.asarray(split.cold_teacher[src], dtype=np.float32)
        t_warm = np.asarray(split.warm_teacher[src], dtype=np.float32)
        if t_warm.ndim == 2:
            t_warm = t_warm[:, 0]
        soft_flat = np.empty((len(src), 2), dtype=np.float32)
        soft_flat[:, 0] = np.where(eff_cold, t_cold[:, 0], t_warm)
        soft_flat[:, 1] = t_cold[:, 1]
        soft_pad = np.zeros((bsz, max_cand, 2), dtype=np.float32)
        soft_pad[row_cand, col_cand] = soft_flat
        out["distill_targets"] = torch.from_numpy(soft_pad)


def compute_knn_feed_features(
    batch: dict[str, Any],
    cand_hist_sim: torch.Tensor,
    cand_cos_matrix: torch.Tensor,
) -> torch.Tensor:
    """Compute 12 stationary 128D local-competition kNN features per candidate on GPU."""
    cand_mask = batch["cm"]
    hist_mask = batch["hm"]
    hist_valid = hist_mask & (batch["he"] >= 0)
    batch_size, max_cand = cand_mask.shape
    max_hist = hist_mask.shape[1]

    cand_feats = batch["cf"]
    feat_f1, feat_f3, feat_f4, feat_f5 = (
        cand_feats[..., 0],
        cand_feats[..., 2],
        cand_feats[..., 3],
        cand_feats[..., 4],
    )
    user_norm = fn.normalize(batch["ue"], dim=-1)
    user_cos = torch.bmm(batch["Ec"], user_norm[:, :, None]).squeeze(2)

    masked_sim = cand_hist_sim.masked_fill(~hist_valid[:, None, :], -2.0)
    has_hist = hist_valid.any(1, keepdim=True)
    sim_max = torch.where(
        has_hist, masked_sim.max(2).values, torch.zeros_like(user_cos)
    )
    hist_steps = torch.arange(max_hist, device=cand_hist_sim.device).float()
    decay = (0.95**hist_steps)[None, None, :] * hist_valid[:, None, :]
    sim_decay = (cand_hist_sim * decay).sum(2) / decay.sum(2).clamp(min=1e-6)
    top_hist = min(10, max_hist)
    mean_hist_emb = fn.normalize(
        (batch["Eh"][:, :top_hist] * hist_valid[:, :top_hist, None]).sum(1), dim=-1
    )
    cos_mean10 = torch.bmm(batch["Ec"], mean_hist_emb[:, :, None]).squeeze(2)

    diag_mask = torch.eye(max_cand, device=cand_hist_sim.device, dtype=torch.bool)[
        None, :, :
    ]
    valid_other = cand_mask[:, None, :] & (~diag_mask)
    cos_other = cand_cos_matrix.masked_fill(~valid_other, -2.0)
    num_neighbors = min(KNN_NEIGHBORS, max(max_cand - 1, 1))
    top_vals, top_indices = cos_other.topk(num_neighbors, dim=2)
    valid_top = top_vals > -1.5
    valid_count = valid_top.sum(2).float().clamp(min=1.0)

    knn5_cos = (top_vals.clamp(min=-1.0) * valid_top).sum(2) / valid_count
    knn1_cos = torch.where(
        valid_top[:, :, 0],
        top_vals[:, :, 0].clamp(min=-1.0),
        torch.zeros_like(knn5_cos),
    )
    same_cat = (batch["cat"][:, :, None] == batch["cat"][:, None, :]) & valid_other
    same_cat_cos = (cand_cos_matrix * same_cat).sum(2) / same_cat.sum(2).float().clamp(
        min=1.0
    )
    dup_count = torch.log1p(
        ((cos_other > DUPLICATE_COS_THRESHOLD) & valid_other).sum(2).float()
    )

    signals = torch.stack(
        [feat_f1, feat_f3, feat_f4, feat_f5, user_cos, sim_max, sim_decay, cos_mean10],
        dim=2,
    )
    flat_idx = top_indices.reshape(batch_size, max_cand * num_neighbors)
    nbr_signals = torch.gather(
        signals, 1, flat_idx[:, :, None].expand(batch_size, max_cand * num_neighbors, 8)
    )
    nbr_signals = nbr_signals.view(batch_size, max_cand, num_neighbors, 8)
    nbr_mean = (nbr_signals * valid_top[:, :, :, None]).sum(2) / valid_count[:, :, None]
    diff_knn5 = torch.where(
        valid_top.any(2, keepdim=True), signals - nbr_mean, torch.zeros_like(signals)
    )

    stats = torch.stack([knn5_cos, knn1_cos, same_cat_cos, dup_count], dim=2)
    return torch.cat([stats, diff_knn5], dim=2) * cand_mask[..., None]


def compute_etype_and_funnel_features(
    batch: dict[str, Any], cand_hist_sim: torch.Tensor
) -> torch.Tensor:
    """Compute 20 per-etype (1..10) features and 6 h_item_id repeat-funnel features."""
    cand_mask = batch["cm"]
    hist_mask = batch["hm"]
    hist_valid = hist_mask & (batch["he"] >= 0)
    bsz, max_cand = cand_mask.shape
    max_hist = hist_mask.shape[1]
    dev = cand_hist_sim.device

    packed_hist = batch["hx"]
    same_cat = (
        batch["cat"][:, :, None] == (packed_hist & 255)[:, None, :]
    ) & hist_mask[:, None, :]
    et_ids = torch.arange(1, NUM_ETYPES + 1, device=dev)[None, None, :]
    et_mask = (((packed_hist >> 8) & 255)[:, :, None] == et_ids) & hist_mask[:, :, None]
    et_valid = et_mask & (batch["he"] >= 0)[:, :, None]

    sim_4d = cand_hist_sim[:, :, :, None].masked_fill(~et_valid[:, None, :, :], -2.0)
    et_max_cos = torch.where(
        et_valid.any(dim=1)[:, None, :],
        sim_4d.max(dim=2).values,
        torch.zeros(bsz, max_cand, NUM_ETYPES, device=dev),
    )
    et_cat_cnt = torch.log1p(
        (same_cat[:, :, :, None] & et_mask[:, None, :, :]).sum(dim=2).float()
    )

    hist_items = batch["hi"]
    hi_ok = hist_mask & (hist_items >= 0)
    same_hi = (
        (hist_items[:, :, None] == hist_items[:, None, :])
        & hi_ok[:, :, None]
        & hi_ok[:, None, :]
    )
    arange_h = torch.arange(max_hist, device=dev)[None, :]
    is_dedup = (same_hi.int().argmax(dim=-1) == arange_h) & hist_valid
    is_rep2 = (same_hi.sum(dim=-1) >= 2) & hist_valid

    decay_w = (0.95 ** torch.arange(max_hist, device=dev).float())[
        None, None, :
    ] * is_dedup[:, None, :].float()
    sim_dedup_dec = (cand_hist_sim * decay_w).sum(2) / decay_w.sum(2).clamp(min=1e-6)
    sim_dedup_mean = (cand_hist_sim * is_dedup[:, None, :]).sum(2) / is_dedup.sum(
        1
    ).float()[:, None].clamp(min=1.0)
    sim_rep2_m = cand_hist_sim.masked_fill(~is_rep2[:, None, :], -2.0)
    sim_rep2_max = torch.where(
        is_rep2.any(1, keepdim=True),
        sim_rep2_m.max(2).values,
        torch.zeros_like(sim_dedup_mean),
    )
    sim_rep2_mean = (cand_hist_sim * is_rep2[:, None, :]).sum(2) / is_rep2.sum(
        1
    ).float()[:, None].clamp(min=1.0)

    hv_cnt = hist_valid.sum(1).float()[:, None].clamp(min=1.0)
    uniq_ratio = (is_dedup.sum(1).float()[:, None] / hv_cnt).expand(bsz, max_cand)
    rep2_share = (is_rep2.sum(1).float()[:, None] / hv_cnt).expand(bsz, max_cand)
    funnel = torch.stack(
        [
            sim_dedup_dec,
            sim_dedup_mean,
            sim_rep2_max,
            sim_rep2_mean,
            uniq_ratio,
            rep2_share,
        ],
        dim=2,
    )
    return torch.cat([et_max_cos, et_cat_cnt, funnel], dim=2)


def compute_extra_dense_features(
    base_module: Any,
    batch: dict[str, Any],
    cand_hist_sim: torch.Tensor,
    ist_xf_idx: int,
) -> torch.Tensor:
    """Compute all 38 extra features: 26 etype+funnel and 12 int8-norm/ODS/coldness flags."""
    cand_mask = batch["cm"]
    bsz, max_cand = cand_mask.shape
    et_funnel = compute_etype_and_funnel_features(batch, cand_hist_sim)

    c_norm = batch["c_norm_log"]
    c_norm_z = base_module.feed_z(c_norm, cand_mask)
    dot_u = batch["dot_user"]
    dot_u_z = base_module.feed_z(dot_u, cand_mask)

    uid_z = batch["uid_zero"][:, None].expand(bsz, max_cand)
    uid_zh = uid_z * (torch.log1p(batch["Hb"][:, None]) / 5.5)
    uemb_z = (
        (batch["ue"].abs().sum(dim=-1, keepdim=True) < 1e-6)
        .float()
        .expand(bsz, max_cand)
    )
    has_cemb = (batch["ce"] >= 0).float()

    has_ist = (
        (batch[f"xf{ist_xf_idx}"][..., 0] > 1e-5).float()
        if ist_xf_idx >= 0
        else torch.zeros_like(has_cemb)
    )
    has_cf = (
        (batch["cfx"][..., :14].abs().sum(dim=-1) > 1e-5).float()
        if "cfx" in batch
        else torch.zeros_like(has_cemb)
    )
    num_valid = cand_mask.sum(1, keepdim=True).float().clamp(min=1.0)
    warm_share = ((has_ist * cand_mask).sum(1, keepdim=True) / num_valid).expand(
        bsz, max_cand
    )
    cold_share = 1.0 - warm_share
    warm_rel = has_ist - warm_share

    flags = torch.stack(
        [
            c_norm,
            c_norm_z,
            dot_u,
            dot_u_z,
            uid_z,
            uid_zh,
            uemb_z,
            has_cemb,
            has_ist,
            has_cf,
            cold_share,
            warm_rel,
        ],
        dim=2,
    )
    return torch.cat([et_funnel, flags], dim=2) * cand_mask[..., None]


def build_cadg_ranker(
    base_module: Any,
    args: argparse.Namespace,
    xf_names: list[str],
    xf_dims: list[int],
    xfr_dims: list[int],
    model_opt: dict[str, Any],
) -> nn.Module:
    """Build Cold-Aware Dual-Teacher Gated-Wide StatGraphRanker."""
    ist_xf_idx = next((i for i, n in enumerate(xf_names) if n.startswith("ist2")), -1)

    class CadgStatGraphRanker(base_module.Ranker):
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
            replace_with_gated_attention(self, args.d, args.heads, args.drop)
            self.cand_graph_weights = nn.Parameter(torch.zeros(args.nc, args.heads, 4))
            self.NF = self.NF + KNN_FEATURE_DIM + EXTRA_DENSE_DIM
            self.num = nn.Sequential(
                nn.Linear(self.NF, 2 * args.d), nn.GELU(), nn.Linear(2 * args.d, args.d)
            )
            self.wide = nn.Linear(self.NF, 2)
            nn.init.zeros_(self.wide.weight)
            nn.init.zeros_(self.wide.bias)

        def numfeat(self, batch: dict[str, Any], sim_ch: torch.Tensor) -> torch.Tensor:
            features = super().numfeat(batch, sim_ch)
            cand_cos = torch.bmm(batch["Ec"], batch["Ec"].transpose(1, 2)).float()
            knn_feats = compute_knn_feed_features(batch, sim_ch, cand_cos)
            extra_feats = compute_extra_dense_features(
                base_module, batch, sim_ch, ist_xf_idx
            )
            return torch.cat([features, knn_feats, extra_feats], dim=2)

        def forward(self, batch: dict[str, Any]) -> torch.Tensor:
            cand_mask = batch["cm"]
            hist_mask = batch["hm"]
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

            packed_hist = batch["hx"]
            recency_idx = torch.arange(max_hist, device=cand_mask.device)[
                None, :
            ].expand(bsz, max_hist)
            hist_tok = self.history_tokens(batch["Eh"], packed_hist)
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

            hist_valid = hist_mask & (batch["he"] >= 0)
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

            if "prand" in batch:
                prob_rand = batch["prand"][:, None, None].to(mem.dtype)
                dom_tok = (1.0 - prob_rand) * self.dom.weight[0][
                    None, None, :
                ] + prob_rand * self.dom.weight[1][None, None, :]
            else:
                dom_tok = self.dom.weight[1][None, None, :]

            cand_state = self.cin(up_tok + base_cand + dom_tok)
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

    return CadgStatGraphRanker()


def build_optimizers(
    model: nn.Module,
    adam_lr: float,
    muon_mult: float,
) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
    """Split parameters into 2D Muon matrices and AdamW groups."""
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
        "MUON_INIT %d matrices lr_m=%.5f adam_lr=%.5f",
        len(muon_params),
        adam_lr * muon_mult,
        adam_lr,
    )
    return opt_muon, opt_adam


def weighted_list_loss(
    score: torch.Tensor,
    target: torch.Tensor,
    cand_mask: torch.Tensor,
    bias: torch.Tensor | None,
    feed_weight: torch.Tensor | None,
) -> torch.Tensor:
    """Listwise cross-entropy loss with optional position bias and feed weights."""
    logits = score if bias is None else score + bias
    log_probs = fn.log_softmax(logits.masked_fill(~cand_mask, -1e4), dim=1)
    n_pos = target.sum(1).clamp(min=1e-6)
    per_feed = -(log_probs * target).sum(1) / n_pos
    if feed_weight is None:
        return per_feed.mean()
    return (per_feed * feed_weight).sum() / feed_weight.sum().clamp(min=1e-6)


def weighted_pos_loss(
    score_pos: torch.Tensor,
    pos_vals: torch.Tensor,
    cand_mask: torch.Tensor,
    prod_weight: torch.Tensor | None,
    compact_pos: bool,
) -> torch.Tensor:
    """Production position loss weighted by 1 - p_random."""
    if compact_pos:
        masked_pos = pos_vals.masked_fill(~cand_mask, 1e9)
        eff_pos = masked_pos.argsort(dim=1).argsort(dim=1).float() * cand_mask.float()
    else:
        eff_pos = pos_vals
    target_q = ((1.0 + eff_pos) ** -1.0) * cand_mask.float()
    target_q = target_q / target_q.sum(dim=1, keepdim=True).clamp(min=1e-9)
    log_p = fn.log_softmax(score_pos.masked_fill(~cand_mask, -1e4), dim=1)
    per_feed = -(target_q * log_p).sum(dim=1)
    if prod_weight is None:
        return per_feed.mean()
    return (per_feed * prod_weight).sum() / prod_weight.sum().clamp(min=1e-6)


def train_step(
    base_module: Any,
    model: nn.Module,
    ema_model: nn.Module | None,
    prandom_arr: np.ndarray | None,
    opt_muon: torch.optim.Optimizer,
    opt_adam: torch.optim.Optimizer,
    batch: dict[str, Any],
    args: argparse.Namespace,
    step: int,
    est_steps: int,
) -> tuple[float, float]:
    """Execute single mixed-precision training step with Muon + AdamW + EMA."""
    warmup_mult = min(1.0, (step + 1) / args.warm)
    cos_mult = (
        0.5 * (1.0 + math.cos(math.pi * min(1.0, step / est_steps))) * 0.98 + 0.02
    )
    lr_now = args.lr * warmup_mult * cos_mult
    for grp in opt_adam.param_groups:
        grp["lr"] = lr_now * grp["m"]
    for grp in opt_muon.param_groups:
        grp["lr"] = lr_now * args.muon_mult

    with torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = model(batch)
    score_click, score_pos = outputs[..., 0], outputs[..., 1]

    p_rand_t: torch.Tensor | None = None
    feed_w: torch.Tensor | None = None
    if prandom_arr is not None:
        p_rand_t = torch.from_numpy(prandom_arr[batch["ids"]]).to(
            score_click.device, dtype=torch.float32
        )
        if args.prandom_boost > 0:
            feed_w = 1.0 + args.prandom_boost * (p_rand_t > 0.5).float()

    pos_bias: torch.Tensor | None = None
    if args.eta != 0:
        eta_vec = (
            args.eta * (1.0 - p_rand_t[:, None]) if p_rand_t is not None else args.eta
        )
        pos_bias = -eta_vec * torch.log1p(batch["pos"])

    loss = weighted_list_loss(score_click, batch["y"], batch["cm"], pos_bias, feed_w)
    if args.pos_w > 0:
        prod_w = (1.0 - p_rand_t).clamp(min=0.0) if p_rand_t is not None else None
        loss = loss + args.pos_w * weighted_pos_loss(
            score_pos, batch["pos"], batch["cm"], prod_w, args.compact_pos
        )
    if args.distill_weight > 0:
        soft_loss = base_module.distillation_loss(
            outputs,
            batch["distill_targets"],
            batch["cm"],
            None,
            args.distill_temperature,
            "click",
            args.pos_w,
        )
        loss = loss + args.distill_weight * soft_loss

    opt_muon.zero_grad(set_to_none=True)
    opt_adam.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt_muon.step()
    opt_adam.step()

    if ema_model is not None:
        decay = min(args.ema, 1.0 - 1.0 / (step + 20.0))
        with torch.no_grad():
            for p_ema, p_src in zip(
                ema_model.parameters(), model.parameters(), strict=False
            ):
                p_ema.lerp_(p_src, 1.0 - decay)

    return float(loss.detach()), lr_now


def evaluate_and_checkpoint(
    base_module: Any,
    model: nn.Module,
    ema_model: nn.Module | None,
    val_split: Any,
    val_cold_b3_mask: np.ndarray,
    val_clean_mask: np.ndarray,
    out_dir: Path,
    step: int,
    mean_loss: float,
    elapsed: float,
    best_ndcg: float,
    best_ema: float,
    log_handle: Any,
    artifact_sync_dest: str,
) -> tuple[float, float, float]:
    """Evaluate model and EMA on val (overall, clean, cold>=0.45) and save checkpoints."""
    preds = base_module.predict(model, val_split, budget=55000)
    metrics = base_module.eval_all(preds, val_split, None, 0.25)
    val_ndcg = max(float(metrics["c"]), float(metrics["lam"]))
    record = {
        "step": step,
        "loss": round(mean_loss, 4),
        "val_ndcg": val_ndcg,
        **metrics,
        "t": round(elapsed),
    }
    LOGGER.info("%s", json.dumps(record))
    log_handle.write(json.dumps(record) + "\n")
    log_handle.flush()

    if val_ndcg > best_ndcg:
        best_ndcg = val_ndcg
        p_best = out_dir / "val_pred_best.npy"
        np.save(p_best, preds)
        torch.save({"model": model.state_dict(), "step": step}, out_dir / "best.pt")
        sync_artifact_noop(p_best, artifact_sync_dest)

    ema_ndcg = val_ndcg
    if ema_model is not None:
        ema_preds = base_module.predict(ema_model, val_split, budget=55000)
        ema_m = base_module.eval_all(ema_preds, val_split, None, 0.25)
        ema_ndcg = max(float(ema_m["c"]), float(ema_m["lam"]))
        lam_opt = 0.25 if float(ema_m["lam"]) >= float(ema_m["c"]) else 0.0
        sc_opt = ema_preds[:, 0] + lam_opt * ema_preds[:, 1]
        feed_idx = np.repeat(np.arange(val_split.N), val_split.M)
        nd_vec = base_module.ndcg_np(
            sc_opt.astype(np.float64),
            np.asarray(val_split.tg, dtype=np.float64),
            feed_idx,
        )
        ema_rec = {
            "step": step,
            "ema_val_ndcg": ema_ndcg,
            "ema_c": float(ema_m["c"]),
            "ema_s025": float(ema_m["lam"]),
            "ema_cln": round(float(nd_vec[val_clean_mask].mean()), 5),
            "ema_b3": round(float(nd_vec[val_cold_b3_mask].mean()), 5),
        }
        LOGGER.info("%s", json.dumps(ema_rec))
        log_handle.write(json.dumps(ema_rec) + "\n")
        log_handle.flush()
        np.save(out_dir / f"val_pred_s{step}.npy", ema_preds)
        if ema_ndcg > best_ema:
            best_ema = ema_ndcg
            p_ema = out_dir / "val_pred_ema.npy"
            np.save(p_ema, ema_preds)
            torch.save(
                {"model": ema_model.state_dict(), "step": step}, out_dir / "ema.pt"
            )
            sync_artifact_noop(p_ema, artifact_sync_dest)

    last_ckpt = {
        "model": model.state_dict(),
        "step": step,
        "best": best_ndcg,
        "best_ema": best_ema,
    }
    torch.save(last_ckpt, out_dir / "last.pt")
    return best_ndcg, best_ema, max(val_ndcg, ema_ndcg)


def predict_test_splits(
    base_module: Any,
    model: nn.Module,
    val_split: Any,
    out_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    """Predict test for best, ema, and last checkpoints."""
    test_split = base_module.Split(
        "test",
        device,
        args.hmax,
        emb_gpu=True,
        E2=None,
        cf=args.cf,
        xf=args.xf,
        xfr=args.xfr,
    )
    attach_split_extensions(test_split, "test", None, None, None, 0.0)
    for tag in ("best", "ema", "last"):
        ckpt_path = out_dir / f"{tag}.pt"
        if not ckpt_path.exists():
            continue
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"], strict=False)
        out_t = out_dir / f"test_pred_{tag}.npy"
        np.save(out_t, base_module.predict(model, test_split, budget=55000))
        sync_artifact_noop(out_t, args.artifact_sync_dest, wait=True)
        if tag == "last":
            out_v = out_dir / "val_pred_last.npy"
            np.save(out_v, base_module.predict(model, val_split, budget=55000))
            sync_artifact_noop(out_v, args.artifact_sync_dest, wait=True)
    LOGGER.info("TEST_PREDICTED_AND_SYNCED")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--d", type=int, default=384)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--nh", type=int, default=2)
    parser.add_argument("--nc", type=int, default=4)
    parser.add_argument("--drop", type=float, default=0.14)
    parser.add_argument("--hmax", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--muon-mult", type=float, default=4.0)
    parser.add_argument("--epochs", type=float, default=4.0)
    parser.add_argument("--budget", type=int, default=80000)
    parser.add_argument("--bmax", type=int, default=512)
    parser.add_argument("--warm", type=int, default=600)
    parser.add_argument("--eta", type=float, default=0.30)
    parser.add_argument("--pos-w", type=float, default=0.5)
    parser.add_argument("--ema", type=float, default=0.9992)
    parser.add_argument("--eval-every", type=int, default=3000)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--seed", type=int, default=9401)
    parser.add_argument("--cf", action="store_true")
    parser.add_argument("--xf", default="covis2,ist2c")
    parser.add_argument("--xfr", default="stat27,f5w,prev2t,multigap")
    parser.add_argument("--f5w-drop", type=float, default=0.08)
    parser.add_argument("--covis-extra-drop", type=float, default=0.35)
    parser.add_argument("--warm-teacher", type=Path, required=True)
    parser.add_argument("--cold-teacher", type=Path, required=True)
    parser.add_argument("--distill-weight", type=float, default=2.5)
    parser.add_argument("--distill-temperature", type=float, default=1.6)
    parser.add_argument("--ep1-kill-gate", type=float, default=0.3960)
    parser.add_argument("--prandom-path", type=Path, default=None)
    parser.add_argument("--prandom-boost", type=float, default=0.0)
    parser.add_argument("--compact-pos", action="store_true")
    parser.add_argument("--predict-test", action="store_true")
    parser.add_argument("--artifact-sync-dest", default="")
    parser.add_argument("--smoke-steps", type=int, default=0)
    return parser.parse_args()


def run_training_loop(
    base_module: Any,
    model: nn.Module,
    ema_model: nn.Module | None,
    train_split: Any,
    val_split: Any,
    prandom_arr: np.ndarray | None,
    opt_muon: torch.optim.Optimizer,
    opt_adam: torch.optim.Optimizer,
    val_cold_b3_mask: np.ndarray,
    val_clean_mask: np.ndarray,
    out_dir: Path,
    args: argparse.Namespace,
) -> tuple[float, float, bool]:
    """Execute epoch loop with periodic validation and ep1 kill-gate."""
    rng = np.random.default_rng(args.seed)
    step = 0
    best_ndcg = -1.0
    best_ema = -1.0
    est_steps: int | None = None
    batches_per_ep = 0
    killed = False
    loss_sum = 0.0
    loss_cnt = 0
    train_start = time.time()

    with (out_dir / "log.jsonl").open("a") as log_handle:
        for epoch_idx in range(math.ceil(args.epochs)):
            batches = base_module.make_batches(
                train_split.M,
                train_split.H,
                args.hmax,
                args.budget,
                args.bmax,
                True,
                rng,
            )
            if est_steps is None:
                batches_per_ep = len(batches)
                est_steps = (
                    args.smoke_steps
                    if args.smoke_steps > 0
                    else int(batches_per_ep * args.epochs)
                )
                LOGGER.info(
                    "batches/epoch=%d total_steps=%d", batches_per_ep, est_steps
                )

            prefetch = base_module.Prefetch(
                train_split,
                batches,
                workers=args.workers,
                depth=3 * args.workers,
                ordered=True,
            )
            for raw_batch in prefetch:
                batch = train_split.to_dev(raw_batch)
                step_loss, lr_now = train_step(
                    base_module,
                    model,
                    ema_model,
                    prandom_arr,
                    opt_muon,
                    opt_adam,
                    batch,
                    args,
                    step,
                    est_steps,
                )
                loss_sum += step_loss
                loss_cnt += 1
                step += 1

                if step % 200 == 0 or (
                    args.smoke_steps > 0 and step == args.smoke_steps
                ):
                    LOGGER.info(
                        "step %d/%d loss=%.4f lr=%.6f t=%.0fs vram=%.1fG",
                        step,
                        est_steps,
                        loss_sum / max(loss_cnt, 1),
                        lr_now,
                        time.time() - train_start,
                        torch.cuda.max_memory_allocated() / 1e9,
                    )

                if (
                    step % args.eval_every == 0
                    or step == batches_per_ep
                    or step >= est_steps
                ):
                    best_ndcg, best_ema, cur_best = evaluate_and_checkpoint(
                        base_module,
                        model,
                        ema_model,
                        val_split,
                        val_cold_b3_mask,
                        val_clean_mask,
                        out_dir,
                        step,
                        loss_sum / max(loss_cnt, 1),
                        time.time() - train_start,
                        best_ndcg,
                        best_ema,
                        log_handle,
                        args.artifact_sync_dest,
                    )
                    loss_sum = 0.0
                    loss_cnt = 0
                    if (
                        args.smoke_steps == 0
                        and args.ep1_kill_gate > 0
                        and step >= batches_per_ep
                        and epoch_idx == 0
                        and max(best_ndcg, best_ema, cur_best) < args.ep1_kill_gate
                    ):
                        LOGGER.info(
                            "EP1_KILL_GATE: %.5f < %.5f",
                            max(best_ndcg, best_ema),
                            args.ep1_kill_gate,
                        )
                        killed = True
                        break
                if step >= est_steps:
                    break
            if killed or step >= est_steps:
                break
    return best_ndcg, best_ema, killed


def train(args: argparse.Namespace) -> None:
    """Initialize datasets, model, optimizers, and run training + test prediction."""
    base_module = load_base_module()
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

    load_start = time.time()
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
    attach_split_extensions(val_split, "val", None, None, None, 0.0)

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
    attach_split_extensions(
        train_split,
        "train",
        prandom_arr,
        args.warm_teacher,
        args.cold_teacher,
        args.covis_extra_drop,
    )
    LOGGER.info(
        "loaded splits in %.1fs | train feeds=%d",
        time.time() - load_start,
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
    model = build_cadg_ranker(
        base_module, args, xf_names, xf_dims, xfr_dims, model_opt
    ).to(device)
    LOGGER.info(
        "params=%.2fM NF=%d", sum(p.numel() for p in model.parameters()) / 1e6, model.NF
    )

    opt_muon, opt_adam = build_optimizers(model, args.lr, args.muon_mult)
    ema_model = copy.deepcopy(model).eval() if args.ema > 0 else None
    if ema_model is not None:
        for param in ema_model.parameters():
            param.requires_grad_(False)

    best_ndcg, best_ema, killed = run_training_loop(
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
    LOGGER.info("DONE best=%.5f best_ema=%.5f killed=%s", best_ndcg, best_ema, killed)
    if args.smoke_steps > 0 and not (out_dir / "ema.pt").exists():
        torch.save(
            {"model": (ema_model or model).state_dict(), "step": args.smoke_steps},
            out_dir / "ema.pt",
        )
    if args.predict_test and not killed and args.smoke_steps == 0:
        predict_test_splits(base_module, model, val_split, out_dir, args, device)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )
    train(parse_args())
