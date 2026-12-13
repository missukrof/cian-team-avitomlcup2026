"""UNet-DCN V3-Zero ranker: unified Pre-RMSNorm + SwiGLU transformer with 4-head lsim bias and DCNHead."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as fn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from zero_v3_model import (
    EMB_INIT_STD,
    EMB_SCALE,
    EMBEDDING_DIM,
    LSIM_INIT_ALPHA,
    N_AB23_DENSE,
    N_CATEGORIES,
    N_CLASSIC_DENSE,
    N_CORE_DENSE,
    N_DF_DENSE,
    N_EVENT_SOURCES,
    N_F5W_DENSE,
    N_IST_DENSE,
    N_LSIM_HEADS,
    BaseZeroV3Ranker,
    MultiScaleSessionConv,
    TabrSinkRetrieval,
    ZeroV3Config,
    build_item_tower,
    build_user_tower,
    build_zero_tower,
    init_lsim_cross_weights,
    init_small_embeddings,
    scale_user_emb,
)


try:
    from torch.nn.attention.flex_attention import flex_attention as _raw_flex_attention

    HAS_FLEX_ATTN = True
except ImportError:
    _raw_flex_attention = None  # type: ignore[assignment]
    HAS_FLEX_ATTN = False

_COMPILED_FLEX_CACHE: dict[str, Any] = {"fn": None}


def _get_flex_attention_fn() -> Any:
    """Return raw flex_attention inside torch.compile or lazily compiled flex_attention outside it."""
    if torch.compiler.is_compiling():
        return _raw_flex_attention
    if _COMPILED_FLEX_CACHE["fn"] is None:
        _COMPILED_FLEX_CACHE["fn"] = torch.compile(_raw_flex_attention, dynamic=True)
    return _COMPILED_FLEX_CACHE["fn"]


def _make_ulayer_score_mod(
    valid: Tensor,
    ch_bias: Tensor,
    hc_bias: Tensor,
    cc_bias: Tensor,
) -> Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]:
    """Build FlexAttention score_mod with single-indexed lsim biases and padding mask."""

    def score_mod(
        score: Tensor,
        batch_idx: Tensor,
        head_idx: Tensor,
        q_idx: Tensor,
        kv_idx: Tensor,
    ) -> Tensor:
        max_cand = ch_bias.shape[2]
        max_hist = ch_bias.shape[3]
        c_start = 1 + max_hist
        is_q_cand = q_idx >= c_start
        is_kv_hist = (kv_idx >= 1) & (kv_idx < c_start)
        is_q_hist = (q_idx >= 1) & (q_idx < c_start)
        is_kv_cand = kv_idx >= c_start

        q_cand = (q_idx - c_start).clamp(0, max_cand - 1)
        k_cand = (kv_idx - c_start).clamp(0, max_cand - 1)
        q_hist = (q_idx - 1).clamp(0, max_hist - 1)
        k_hist = (kv_idx - 1).clamp(0, max_hist - 1)

        ch_term = ch_bias[batch_idx, head_idx, q_cand, k_hist]
        hc_term = hc_bias[batch_idx, head_idx, q_hist, k_cand]
        cc_term = cc_bias[batch_idx, head_idx, q_cand, k_cand]
        bias = torch.where(
            is_q_cand & is_kv_hist,
            ch_term,
            torch.where(
                is_q_hist & is_kv_cand,
                hc_term,
                torch.where(is_q_cand & is_kv_cand, cc_term, 0.0),
            ),
        )
        return torch.where(
            valid[batch_idx, kv_idx], score + bias.to(score.dtype), float("-inf")
        )

    return score_mod


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)

    def forward(self, inputs: Tensor) -> Tensor:
        gate, val = self.w12(inputs).chunk(2, dim=-1)
        return self.w3(fn.silu(gate) * val)


class ULayer(nn.Module):
    """Pre-RMSNorm unified transformer block with per-layer learned lsim Sl/Scc biases (SDPA or FlexAttention)."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        dropout: float,
        qk_norm: bool = False,
        use_flex_attn: bool = False,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.use_flex_attn = use_flex_attn
        self.norm1 = nn.RMSNorm(dim, eps=1e-6)
        self.norm2 = nn.RMSNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm: nn.RMSNorm | None = (
            nn.RMSNorm(self.head_dim, eps=1e-6) if qk_norm else None
        )
        self.k_norm: nn.RMSNorm | None = (
            nn.RMSNorm(self.head_dim, eps=1e-6) if qk_norm else None
        )
        self.proj_out = nn.Linear(dim, dim, bias=False)
        hidden = max(64, int(8 * dim / 3) // 64 * 64)
        self.ffn = SwiGLU(dim, hidden)
        self.drop = nn.Dropout(dropout)

        self.lsim_ch_w = nn.Parameter(
            init_lsim_cross_weights(1, n_heads, LSIM_INIT_ALPHA)[0]
        )
        self.lsim_hc_w = nn.Parameter(
            init_lsim_cross_weights(1, n_heads, 0.5 * LSIM_INIT_ALPHA)[0]
        )
        self.lsim_cc_w = nn.Parameter(torch.zeros(n_heads, N_LSIM_HEADS))

    def _build_attn_bias(
        self, valid: Tensor, sl_mat: Tensor, scc_mat: Tensor, dtype: torch.dtype
    ) -> Tensor:
        bsz, seq_len = valid.shape
        max_hist = sl_mat.shape[3]
        max_cand = sl_mat.shape[2]
        ch_bias = torch.einsum("bkmn,hk->bhmn", sl_mat, self.lsim_ch_w.float()).to(
            dtype
        )
        hc_bias = torch.einsum("bkmn,hk->bhnm", sl_mat, self.lsim_hc_w.float()).to(
            dtype
        )
        cc_bias = torch.einsum("bkmn,hk->bhmn", scc_mat, self.lsim_cc_w.float()).to(
            dtype
        )
        row_user = torch.zeros(
            (bsz, self.n_heads, 1, seq_len), device=valid.device, dtype=dtype
        )
        row_hist = torch.cat(
            [
                torch.zeros(
                    (bsz, self.n_heads, max_hist, 1 + max_hist),
                    device=valid.device,
                    dtype=dtype,
                ),
                hc_bias,
            ],
            dim=-1,
        )
        row_cand = torch.cat(
            [
                torch.zeros(
                    (bsz, self.n_heads, max_cand, 1), device=valid.device, dtype=dtype
                ),
                ch_bias,
                cc_bias,
            ],
            dim=-1,
        )
        bias = torch.cat([row_user, row_hist, row_cand], dim=-2)
        return bias.masked_fill(~valid[:, None, None, :], float("-inf"))

    def forward(
        self,
        tokens: Tensor,
        valid: Tensor,
        sl_mat: Tensor | None = None,
        scc_mat: Tensor | None = None,
        max_hist: int = 0,
    ) -> Tensor:
        _ = max_hist
        bsz, seq_len, dim = tokens.shape
        qkv = (
            self.qkv(self.norm1(tokens))
            .view(bsz, seq_len, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        query, key, value = qkv[0], qkv[1], qkv[2]
        if self.q_norm is not None and self.k_norm is not None:
            query = self.q_norm(query)
            key = self.k_norm(key)

        head_pow2 = (self.head_dim >= 16) and (
            (self.head_dim & (self.head_dim - 1)) == 0
        )
        if (
            self.use_flex_attn
            and HAS_FLEX_ATTN
            and query.is_cuda
            and sl_mat is not None
            and scc_mat is not None
            and head_pow2
        ):
            ch_bias = torch.einsum("bkmn,hk->bhmn", sl_mat, self.lsim_ch_w.float()).to(
                query.dtype
            )
            hc_bias = torch.einsum("bkmn,hk->bhnm", sl_mat, self.lsim_hc_w.float()).to(
                query.dtype
            )
            cc_bias = torch.einsum("bkmn,hk->bhmn", scc_mat, self.lsim_cc_w.float()).to(
                query.dtype
            )
            score_mod = _make_ulayer_score_mod(valid, ch_bias, hc_bias, cc_bias)
            flex_fn = _get_flex_attention_fn()
            attn: Tensor = flex_fn(query, key, value, score_mod=score_mod)
        else:
            if sl_mat is not None and scc_mat is not None:
                attn_mask = self._build_attn_bias(valid, sl_mat, scc_mat, query.dtype)
            else:
                attn_mask = valid[:, None, None, :]
            attn = fn.scaled_dot_product_attention(
                query, key, value, attn_mask=attn_mask, dropout_p=0.0
            )
        tokens = tokens + self.drop(
            self.proj_out(attn.transpose(1, 2).reshape(bsz, seq_len, dim))
        )
        return tokens + self.drop(self.ffn(self.norm2(tokens)))


class CrossNetV2(nn.Module):
    """Low-rank DCN-v2 cross layers with zero-init residual projections and final LayerNorm."""

    def __init__(self, dim: int, layers: int = 3, rank: int = 64) -> None:
        super().__init__()
        self.down = nn.ModuleList(
            [nn.Linear(dim, rank, bias=False) for _ in range(layers)]
        )
        self.up = nn.ModuleList([nn.Linear(rank, dim) for _ in range(layers)])
        for proj in self.up:
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x0: Tensor) -> Tensor:
        state = x0
        for down_proj, up_proj in zip(self.down, self.up, strict=True):
            state = x0 * up_proj(down_proj(state)) + state
        return self.norm(state)


class DCNHead(nn.Module):
    """Parallel CrossNetV2 and normalized deep MLP over [transformer_out, tower_sum]."""

    def __init__(
        self,
        dim: int,
        hidden: int,
        layers: int = 3,
        rank: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.cross = CrossNetV2(dim, layers=layers, rank=rank)
        self.deep = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.out_norm = nn.LayerNorm(dim + hidden)
        self.out_drop = nn.Dropout(dropout)
        self.out = nn.Linear(dim + hidden, 1)

    def forward(self, inputs: Tensor) -> Tensor:
        normed = self.norm(inputs)
        return self.out(
            self.out_drop(
                self.out_norm(
                    torch.cat([self.cross(normed), self.deep(normed)], dim=-1)
                )
            )
        )

    @torch.no_grad()
    def inspect_branches(self, inputs: Tensor, mask: Tensor) -> dict[str, float]:
        """Return std of cross/deep branches and positive activation rate after first deep Linear."""
        normed = self.norm(inputs)
        cross_v = self.cross(normed)[mask]
        d0_v = self.deep[0](normed)[mask]
        deep_v = self.deep(normed)[mask]
        return {
            "cross_std": float(cross_v.std().item()),
            "deep_std": float(deep_v.std().item()),
            "d0_pos": float((d0_v > 0.0).float().mean().item()),
        }


class UNetDCNV3ZeroRanker(BaseZeroV3Ranker):
    """UNet-DCN V3-Zero ranker: unified [user | hist | cand] transformer with lsim biases and DCNHead."""

    def __init__(self, cfg: ZeroV3Config) -> None:
        super().__init__(cfg)
        dim = cfg.d_model
        n_layers = cfg.n_unet_layers

        self.item = build_item_tower(dim, cfg.dropout)
        self.user = build_user_tower(dim, cfg.dropout)
        self.cat = nn.Embedding(N_CATEGORIES, dim)
        self.et = nn.Embedding(16, dim)
        self.es = nn.Embedding(N_EVENT_SOURCES, dim)
        self.rec = nn.Embedding(cfg.hmax + 1, dim)
        self.typ = nn.Embedding(3, dim)
        init_small_embeddings((self.cat, self.et, self.es, self.rec, self.typ))
        self.cand_missing_vec = nn.Parameter(torch.zeros(dim))
        self.hist_missing_vec = nn.Parameter(torch.zeros(dim))

        self.core_mlp = nn.Sequential(
            nn.Linear(N_CORE_DENSE, 2 * dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(2 * dim, dim),
            nn.LayerNorm(dim),
        )
        self.ab_tower = (
            build_zero_tower(N_AB23_DENSE, dim, cfg.dropout) if cfg.use_ab else None
        )
        self.classic_tower = (
            build_zero_tower(N_CLASSIC_DENSE, dim, cfg.dropout)
            if cfg.use_classic
            else None
        )
        self.f5_tower = build_zero_tower(N_F5W_DENSE, dim, cfg.dropout)
        self.ist_tower = (
            build_zero_tower(N_IST_DENSE, dim, cfg.dropout) if cfg.use_ist else None
        )
        self.df_tower = (
            build_zero_tower(N_DF_DENSE, dim, cfg.dropout) if cfg.use_df else None
        )
        self.session_conv: MultiScaleSessionConv | None = (
            MultiScaleSessionConv(dim) if cfg.unet_tabr_v33 else None
        )
        self.tabr_retrieval: TabrSinkRetrieval | None = (
            TabrSinkRetrieval(
                dim, num_slots=cfg.tabr_slots, drop=cfg.dropout, key_scale=True
            )
            if cfg.unet_tabr_v33
            else None
        )

        self.layers = nn.ModuleList(
            [
                ULayer(
                    dim,
                    cfg.n_heads,
                    cfg.dropout,
                    qk_norm=cfg.qk_norm,
                    use_flex_attn=cfg.use_flex_attn,
                )
                for _ in range(n_layers)
            ]
        )
        scale_std = 0.02 / math.sqrt(2.0 * max(n_layers, 1))
        for layer in self.layers:
            nn.init.normal_(layer.proj_out.weight, std=scale_std)
            nn.init.normal_(layer.ffn.w3.weight, std=scale_std)
        self.out_norm = nn.RMSNorm(dim, eps=1e-6)

        hz_dim = 2 * dim
        self.head = DCNHead(
            hz_dim,
            2 * dim,
            layers=cfg.dcn_layers,
            rank=cfg.dcn_rank,
            dropout=cfg.dropout,
        )
        self.f5_wide = nn.Linear(N_F5W_DENSE, 1, bias=False)
        self.f5_tok_skip = nn.Linear(dim, 1, bias=False)
        nn.init.zeros_(self.f5_wide.weight)
        nn.init.zeros_(self.f5_tok_skip.weight)

        # Strictly attached to transformer cand_hidden (dim) WITHOUT tower_sum shortcut
        self.position_head = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1)
        )
        self.incat_pos_head = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1)
        )

        self.hist_ssl_mask_vec = nn.Parameter(torch.randn(dim) * EMB_INIT_STD)
        self.ssl_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, EMBEDDING_DIM),
        )

    def compile_hot_blocks(self) -> None:
        """Compile clean flat-tensor submodules in-place after EMA deepcopy (preserves state_dict keys)."""
        self._compile_base_blocks()
        for layer in self.layers:
            if isinstance(layer, ULayer) and not layer.use_flex_attn:
                layer.compile(dynamic=True, mode="default")  # type: ignore[no-untyped-call]
        for submod in (self.head, self.item, self.core_mlp):
            submod.compile(dynamic=True, mode="default")  # type: ignore[no-untyped-call]
        if self.tabr_retrieval is not None:
            self.tabr_retrieval.compile(dynamic=True, mode="default")  # type: ignore[no-untyped-call]
        if self.session_conv is not None:
            self.session_conv.compile(dynamic=True, mode="default")  # type: ignore[no-untyped-call]

    def _build_hist_tokens(
        self,
        batch: dict[str, Tensor],
        dtype: torch.dtype,
        ssl_mask: Tensor | None = None,
    ) -> Tensor:
        """Build [B, H, d] history token embeddings with 11.3x 128D scaling and optional SSL masking."""
        hist_mask = batch["hm"]
        bsz, max_hist = hist_mask.shape
        packed = batch["hx"]
        hist_valid = hist_mask & (batch["he"] >= 0)
        eh_scaled = (batch["Eh"] * EMB_SCALE).to(dtype)
        content = self.item(eh_scaled) * hist_valid[..., None].to(dtype) + (
            (~hist_valid)[..., None].to(dtype) * self.hist_missing_vec
        )
        if ssl_mask is not None:
            content = torch.where(
                ssl_mask[..., None], self.hist_ssl_mask_vec.to(content.dtype), content
            )
        rec_idx = torch.arange(max_hist, device=hist_mask.device)[None, :].expand(
            bsz, max_hist
        )
        hist_tok = (
            content
            + self.cat((packed & 255).clamp(0, N_CATEGORIES - 1))
            + self.et(((packed >> 8) & 255).clamp(0, 15))
            + self.es(((packed >> 16) & 255).clamp(0, N_EVENT_SOURCES - 1))
            + self.rec(rec_idx.clamp(max=self.cfg.hmax))
            + self.typ.weight[1]
        )
        if self.session_conv is not None:
            hist_tok = self.session_conv(hist_tok, hist_mask)
        return hist_tok

    def _run_unified_stack(
        self,
        user_tok: Tensor,
        hist_tok: Tensor,
        cand_tok: Tensor | None,
        hist_mask: Tensor,
        cand_mask: Tensor | None,
        sl_mat: Tensor | None = None,
        scc_mat: Tensor | None = None,
    ) -> Tensor:
        """Run unified Pre-RMSNorm + SwiGLU transformer over [user | history | optional candidates]."""
        bsz = user_tok.shape[0]
        user_one = torch.ones(bsz, 1, dtype=torch.bool, device=hist_mask.device)
        if cand_tok is not None and cand_mask is not None:
            tokens = torch.cat([user_tok, hist_tok, cand_tok], dim=1)
            valid = torch.cat([user_one, hist_mask, cand_mask], dim=1)
        else:
            tokens = torch.cat([user_tok, hist_tok], dim=1)
            valid = torch.cat([user_one, hist_mask], dim=1)

        for layer in self.layers:
            if self.cfg.grad_ckpt and self.training and cand_tok is not None:
                tokens = grad_checkpoint(
                    layer, tokens, valid, sl_mat, scc_mat, use_reentrant=False
                )
            else:
                tokens = layer(tokens, valid, sl_mat, scc_mat)
        return self.out_norm(tokens)

    def compute_history_ssl_loss(
        self, batch: dict[str, Tensor], no_sync: bool = False
    ) -> Tensor:
        """15% masked history event symmetric InfoNCE with item_id false-negative masking."""
        hist_mask = batch["hm"]
        ssl_mask, rand_key = self._sample_ssl_mask(batch)
        if no_sync:
            ue_scaled, has_ue = scale_user_emb(batch["ue"])
            user_tok = (self.user(ue_scaled) * has_ue)[:, None, :] + self.typ.weight[0]
            hist_tok = self._build_hist_tokens(batch, user_tok.dtype, ssl_mask=ssl_mask)
            encoded = self._run_unified_stack(
                user_tok, hist_tok, None, hist_mask, None
            )[:, 1:]
            return self._compute_ssl_nosync(
                encoded, batch, ssl_mask, rand_key, self.ssl_proj
            )

        pos_coords = torch.nonzero(ssl_mask, as_tuple=False)
        if len(pos_coords) < 32:
            return torch.zeros((), device=hist_mask.device, dtype=torch.float32)

        ue_scaled, has_ue = scale_user_emb(batch["ue"])
        user_tok = (self.user(ue_scaled) * has_ue)[:, None, :] + self.typ.weight[0]
        hist_tok = self._build_hist_tokens(batch, user_tok.dtype, ssl_mask=ssl_mask)
        encoded = self._run_unified_stack(user_tok, hist_tok, None, hist_mask, None)[
            :, 1:
        ]
        if len(pos_coords) > self.cfg.ssl_cap:
            perm = torch.randperm(len(pos_coords), device=hist_mask.device)[
                : self.cfg.ssl_cap
            ]
            pos_coords = pos_coords[perm]

        b_idx, k_idx = pos_coords[:, 0], pos_coords[:, 1]
        return self.compute_symmetric_infonce(
            encoded[b_idx, k_idx],
            batch["Eh"][b_idx, k_idx],
            batch["hi"][b_idx, k_idx],
            self.ssl_proj,
        )

    def _build_tokens(self, batch: dict[str, Tensor]) -> dict[str, Any]:
        """Build user, history, and candidate tokens plus active tower outputs and lsim matrices."""
        batch, ab_raw, cls_raw, f5_raw, ist_raw, df_raw = (
            self._apply_calibrated_dropout(batch)
        )
        cand_mask = batch["cm"]
        hist_mask = batch["hm"]
        hist_valid = hist_mask & (batch["he"] >= 0)
        has_cemb = (batch["ce"] >= 0) & cand_mask

        sim_ch = torch.bmm(batch["Ec"], batch["Eh"].transpose(1, 2))
        cand_cos = torch.bmm(batch["Ec"], batch["Ec"].transpose(1, 2)).float()
        sl_mat, scc_mat = self.compute_lsim(batch, has_cemb, hist_valid)

        with torch.autocast("cuda", enabled=False):
            blocks, feed_has_f5 = self.build_feature_blocks(
                batch,
                ab_raw,
                cls_raw,
                f5_raw,
                ist_raw,
                df_raw,
                sim_ch.float(),
                cand_cos,
                sl_mat,
            )
            normed = self.normalize_feature_blocks(blocks, feed_has_f5)

        ue_scaled, has_ue = scale_user_emb(batch["ue"])
        user_base = (self.user(ue_scaled) * has_ue)[:, None, :]
        user_tok = user_base + self.typ.weight[0]
        dtype = user_tok.dtype

        item_tok = self.item((batch["Ec"] * EMB_SCALE).to(dtype)) * has_cemb[
            ..., None
        ].to(dtype)
        cat_tok = self.cat(batch["cat"].clamp(0, N_CATEGORIES - 1))
        core_tok = self.core_mlp(normed["core"].to(dtype))  # type: ignore[union-attr]
        f5_tok = self.f5_tower(normed["f5"].to(dtype)) * feed_has_f5.to(dtype)  # type: ignore[union-attr]

        ab_tok = (
            self.ab_tower(normed["ab"].to(dtype))
            if (self.ab_tower is not None and normed["ab"] is not None)
            else None
        )
        cls_tok = (
            self.classic_tower(normed["classic"].to(dtype))
            if (self.classic_tower is not None and normed["classic"] is not None)
            else None
        )
        ist_tok = (
            self.ist_tower(normed["ist"].to(dtype))
            if (self.ist_tower is not None and normed["ist"] is not None)
            else None
        )
        df_tok = (
            self.df_tower(normed["df"].to(dtype))
            if (self.df_tower is not None and normed["df"] is not None)
            else None
        )

        tower_sum = core_tok + f5_tok
        for extra_tok in (ab_tok, cls_tok, ist_tok, df_tok):
            if extra_tok is not None:
                tower_sum = tower_sum + extra_tok

        tabr_tok = (
            self.tabr_retrieval(
                batch["Ec"], batch["Eh"], hist_valid, has_cemb, batch["hx"], sim_ch
            ).to(dtype)
            * cand_mask[..., None].to(dtype)
            if self.tabr_retrieval is not None
            else None
        )
        cand_tok = (
            item_tok
            + cat_tok
            + tower_sum
            + self.typ.weight[2]
            + (~has_cemb)[..., None].to(dtype) * self.cand_missing_vec
        )
        if tabr_tok is not None:
            cand_tok = cand_tok + tabr_tok
        hist_tok = self._build_hist_tokens(batch, dtype)
        return {
            "batch": batch,
            "user_tok": user_tok,
            "hist_tok": hist_tok,
            "cand_tok": cand_tok,
            "tower_sum": tower_sum,
            "sl_mat": sl_mat,
            "scc_mat": scc_mat,
            "f5_norm": normed["f5"],
            "f5_tok": f5_tok,
            "feed_has_f5": feed_has_f5,
            "cand_mask": cand_mask,
            "hist_mask": hist_mask,
            "scale_terms": {
                "item_tok": item_tok,
                "user_tok": user_base.expand_as(item_tok),
                "cat": cat_tok,
                "core_mlp": core_tok,
                "ab_tower": ab_tok,
                "f5_tower": f5_tok,
                "classic_tower": cls_tok,
                "ist_tower": ist_tok,
                "tabr_out_std": tabr_tok,
            },
        }

    def forward(
        self, batch: dict[str, Tensor], with_aux: bool = False
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Forward pass returning (score, pos_score, incat_score) in float32."""
        ctx = self._build_tokens(batch)
        max_hist = ctx["hist_mask"].shape[1]
        cand_hidden = self._run_unified_stack(
            ctx["user_tok"],
            ctx["hist_tok"],
            ctx["cand_tok"],
            ctx["hist_mask"],
            ctx["cand_mask"],
            ctx["sl_mat"],
            ctx["scc_mat"],
        )[:, 1 + max_hist :]
        cand_wide = torch.cat(
            [cand_hidden, ctx["tower_sum"].to(cand_hidden.dtype)], dim=-1
        )
        with torch.autocast("cuda", enabled=False):
            cand_hidden_f = cand_hidden.float()
            cand_wide_f = cand_wide.float()
            f5_has_2d = (
                ctx["feed_has_f5"].squeeze(-1).float() * ctx["cand_mask"].float()
            )
            f5_skip = (
                self.f5_tok_skip(ctx["f5_tok"].float()).squeeze(-1)
                + self.f5_wide(ctx["f5_norm"].float()).squeeze(-1)
            ) * f5_has_2d
            score = self.head(cand_wide_f).squeeze(-1).float() + f5_skip
            pos_sc = (
                self.position_head(cand_hidden_f).squeeze(-1).float()
                if with_aux
                else None
            )
            incat_sc = (
                self.incat_pos_head(cand_hidden_f).squeeze(-1).float()
                if with_aux
                else None
            )
        return score, pos_sc, incat_sc

    @torch.no_grad()
    def inspect_init_scales(self, batch: dict[str, Tensor]) -> dict[str, float]:
        """Measure std of cand_tok summands and optional TabrSinkRetrieval key_diff for INIT SCALE CHECK."""
        was_train = self.training
        self.eval()
        if self.tabr_retrieval is not None:
            self.tabr_retrieval.track_stats = True
        try:
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=batch["Ec"].is_cuda
            ):
                ctx = self._build_tokens(batch)
        finally:
            if self.tabr_retrieval is not None:
                self.tabr_retrieval.track_stats = False
        mask = ctx["cand_mask"]
        out: dict[str, float] = {}
        for name, tensor in ctx["scale_terms"].items():
            if tensor is None:
                continue
            out[name] = float(tensor.float()[mask].std().item())
        if self.tabr_retrieval is not None:
            out["tabr_key_diff_std"] = self.tabr_retrieval.last_key_diff_std
        if was_train:
            self.train()
        return out

    @torch.no_grad()
    def inspect_head_on_batch(self, batch: dict[str, Tensor]) -> dict[str, float]:
        """Measure DCNHead cross/deep branch std, d0>0 fraction, and f5_skip/score std on one eval batch."""
        was_train = self.training
        self.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=batch["Ec"].is_cuda):
            ctx = self._build_tokens(batch)
            cand_hidden = self._run_unified_stack(
                ctx["user_tok"],
                ctx["hist_tok"],
                ctx["cand_tok"],
                ctx["hist_mask"],
                ctx["cand_mask"],
                ctx["sl_mat"],
                ctx["scc_mat"],
            )[:, 1 + ctx["hist_mask"].shape[1] :]
            cand_wide_f = torch.cat(
                [cand_hidden, ctx["tower_sum"].to(cand_hidden.dtype)], dim=-1
            ).float()
        cand_mask = ctx["cand_mask"]
        f5_skip = (
            self.f5_tok_skip(ctx["f5_tok"].float()).squeeze(-1)
            + self.f5_wide(ctx["f5_norm"].float()).squeeze(-1)
        ) * (ctx["feed_has_f5"].squeeze(-1).float() * cand_mask.float())
        stats = self.head.inspect_branches(cand_wide_f, cand_mask)
        score = self.head(cand_wide_f).squeeze(-1).float() + f5_skip
        stats["f5_skip_std"] = float(f5_skip[cand_mask].std().item())
        stats["score_std"] = float(score[cand_mask].std().item())
        if was_train:
            self.train()
        return stats
