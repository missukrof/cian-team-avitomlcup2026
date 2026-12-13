"""PairGraph-2D V3.3-Zero: 2D pairwise candidate graph with Edge-Gated MP, TabR key_scale, and bilinear head."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as fn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from unet_dcn_zero_model import SwiGLU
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
    N_SASHA_CF_DENSE,
    N_SASHA_POP_DENSE,
    N_SASHA_X2_DENSE,
    BaseZeroV3Ranker,
    MultiScaleSessionConv,
    TabrSinkRetrieval,
    ZeroV3Config,
    build_item_tower,
    build_user_tower,
    build_zero_tower,
    feed_rank,
    feed_z,
    init_lsim_cross_weights,
    init_small_embeddings,
    scale_user_emb,
)


PAIR_EDGE_DIM = 16
PAIR_LATENT_DIM = 32
PAIR_EDGE_HEADS = 4
N_STATIC_PAIR_FEATS = 12
N_RAW_PAIR_FEATS = N_STATIC_PAIR_FEATS + N_LSIM_HEADS + 2
AB_CTR_COL = 1
F5W_NEXT_COL = 0
F5W_NEXTRUN_COL = 11


class HistSelfBlock(nn.Module):
    """Pre-RMSNorm Flash-SDPA history transformer block with SwiGLU FFN and LayerScale."""

    def __init__(self, dim: int, n_heads: int, ffn_hidden: int, dropout: float, ls_init: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = nn.RMSNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj_out = nn.Linear(dim, dim, bias=False)
        self.ls1 = nn.Parameter(torch.full((dim,), ls_init))
        self.norm2 = nn.RMSNorm(dim, eps=1e-6)
        self.ffn = SwiGLU(dim, ffn_hidden)
        self.ls2 = nn.Parameter(torch.full((dim,), ls_init))
        self.drop = nn.Dropout(dropout)

    def forward(self, tokens: Tensor, mask: Tensor) -> Tensor:
        bsz, seq_len, dim = tokens.shape
        qkv = self.qkv(self.norm1(tokens)).view(bsz, seq_len, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        attn = fn.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=mask, dropout_p=0.0)
        out = self.proj_out(attn.transpose(1, 2).reshape(bsz, seq_len, dim))
        tokens = tokens + self.drop(self.ls1 * out)
        return tokens + self.drop(self.ls2 * self.ffn(self.norm2(tokens)))


class HistToCandCross(nn.Module):
    """Query-aware history-to-candidate Flash-SDPA cross-attention block with LayerScale."""

    def __init__(self, dim: int, n_heads: int, dropout: float, ls_init: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm_q = nn.RMSNorm(dim, eps=1e-6)
        self.norm_kv = nn.RMSNorm(dim, eps=1e-6)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.layer_scale = nn.Parameter(torch.full((dim,), ls_init))
        self.drop = nn.Dropout(dropout)

    def forward(self, mem: Tensor, cand: Tensor, cand_mask: Tensor) -> Tensor:
        bsz, len_q, dim = mem.shape
        len_k = cand.shape[1]
        query = self.q_proj(self.norm_q(mem)).view(bsz, len_q, self.n_heads, self.head_dim).transpose(1, 2)
        key_raw, val_raw = self.kv_proj(self.norm_kv(cand)).chunk(2, dim=-1)
        key_t = key_raw.view(bsz, len_k, self.n_heads, self.head_dim).transpose(1, 2)
        val_t = val_raw.view(bsz, len_k, self.n_heads, self.head_dim).transpose(1, 2)
        attn = fn.scaled_dot_product_attention(query, key_t, val_t, attn_mask=cand_mask[:, None, None, :])
        merged = attn.transpose(1, 2).reshape(bsz, len_q, dim)
        return mem + self.drop(self.layer_scale * self.out_proj(merged))


class CandHistCrossBlock(nn.Module):
    """Candidate-to-history cross-attention with sim_ch + 4-head lsim bias and sigmoid output gate."""

    def __init__(self, dim: int, n_heads: int, dropout: float, ls_init: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm_q = nn.RMSNorm(dim, eps=1e-6)
        self.norm_kv = nn.RMSNorm(dim, eps=1e-6)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.out_gate = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.layer_scale = nn.Parameter(torch.full((dim,), ls_init))
        self.drop = nn.Dropout(dropout)
        self.alpha_sim = nn.Parameter(torch.full((n_heads,), 2.0))
        self.lsim_ch_w = nn.Parameter(init_lsim_cross_weights(1, n_heads, LSIM_INIT_ALPHA)[0])
        self._compiled_update: Any = None

    def compile_update(self) -> None:
        """Compile compute_update for callers needing the raw context update without residual."""
        self._compiled_update = torch.compile(self.compute_update, dynamic=True, mode='default')

    def run_update(self, cand: Tensor, mem: Tensor, mem_mask: Tensor, sim_ch: Tensor, sl_mat: Tensor) -> Tensor:
        """Invoke compiled compute_update when active, else eager compute_update."""
        if self._compiled_update is not None:
            out: Tensor = self._compiled_update(cand, mem, mem_mask, sim_ch, sl_mat)
            return out
        return self.compute_update(cand, mem, mem_mask, sim_ch, sl_mat)

    def compute_update(self, cand: Tensor, mem: Tensor, mem_mask: Tensor, sim_ch: Tensor, sl_mat: Tensor) -> Tensor:
        """Compute gated cross-attention context vector [B, M, d] without residual addition."""
        bsz, max_cand, dim = cand.shape
        len_mem = mem.shape[1]
        normed_q = self.norm_q(cand)
        query = self.q_proj(normed_q).view(bsz, max_cand, self.n_heads, self.head_dim).transpose(1, 2)
        key_raw, val_raw = self.kv_proj(self.norm_kv(mem)).chunk(2, dim=-1)
        key_t = key_raw.view(bsz, len_mem, self.n_heads, self.head_dim).transpose(1, 2)
        val_t = val_raw.view(bsz, len_mem, self.n_heads, self.head_dim).transpose(1, 2)

        ch_bias = self.alpha_sim.float()[None, :, None, None] * sim_ch.float()[:, None] + torch.einsum(
            'bkmn,hk->bhmn', sl_mat, self.lsim_ch_w.float()
        )
        zero_user = torch.zeros((bsz, self.n_heads, max_cand, 1), device=cand.device, dtype=query.dtype)
        bias = torch.cat([zero_user, ch_bias.to(query.dtype)], dim=-1)
        bias = bias.masked_fill(~mem_mask[:, None, None, :], float('-inf'))

        attn = fn.scaled_dot_product_attention(query, key_t, val_t, attn_mask=bias, dropout_p=0.0)
        merged = attn.transpose(1, 2).reshape(bsz, max_cand, dim)
        return self.out_proj(merged * torch.sigmoid(self.out_gate(normed_q)))

    def forward(self, cand: Tensor, mem: Tensor, mem_mask: Tensor, sim_ch: Tensor, sl_mat: Tensor) -> Tensor:
        update = self.compute_update(cand, mem, mem_mask, sim_ch, sl_mat)
        return cand + self.drop(self.layer_scale * update)


class PairEdgeBuilder(nn.Module):
    """Build compact 2D pairwise edge tensor E[B, M, M, d_edge] in model dtype (bf16 on GPU)."""

    def __init__(self, dim: int, edge_dim: int = PAIR_EDGE_DIM, latent_dim: int = PAIR_LATENT_DIM) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.inv_sqrt_latent = 1.0 / math.sqrt(float(latent_dim))
        self.cand_norm = nn.RMSNorm(dim, eps=1e-6)
        self.hist_norm = nn.RMSNorm(dim, eps=1e-6)
        self.pair_cand_q = nn.Linear(dim, latent_dim, bias=False)
        self.pair_cand_k = nn.Linear(dim, latent_dim, bias=False)
        self.pair_hist_q = nn.Linear(dim, latent_dim, bias=False)
        self.pair_hist_k = nn.Linear(dim, latent_dim, bias=False)
        self.edge_proj = nn.Linear(N_RAW_PAIR_FEATS, edge_dim)
        self.edge_norm = nn.RMSNorm(edge_dim, eps=1e-6)

    @torch.no_grad()
    def _build_static_pair(
        self,
        cand_mask: Tensor,
        cand_cat: Tensor,
        cand_num: Tensor,
        cand_cos: Tensor,
        has_cemb: Tensor,
        ab_raw: Tensor | None,
        f5_raw: Tensor | None,
        x2_raw: Tensor | None,
        feed_has_leak: Tensor,
        use_ab: bool,
        mask_2d: Tensor,
        dtype: torch.dtype,
    ) -> Tensor:
        """Assemble 12 non-differentiable pairwise channels from flat tensors without fp32 autograd graphs."""
        same_cat = (cand_cat[:, :, None] == cand_cat[:, None, :]).float()
        both_cemb = (has_cemb[:, :, None] & has_cemb[:, None, :]).float()
        cos_masked = cand_cos.float() * both_cemb

        cand_num_f = cand_num.float()
        diff_f: list[Tensor] = []
        for col_idx in range(5):
            col_z = feed_z(cand_num_f[..., col_idx], cand_mask)
            diff_f.append(torch.tanh((col_z[:, :, None] - col_z[:, None, :]) * 0.5))

        if use_ab and ab_raw is not None:
            ab_f = ab_raw.float()
            has_ab = (ab_f[..., 0] > 0.5) & cand_mask
            both_ab = (has_ab[:, :, None] & has_ab[:, None, :]).float()
            ab_z = feed_z(ab_f[..., AB_CTR_COL], has_ab)
            diff_ab = torch.tanh((ab_z[:, :, None] - ab_z[:, None, :]) * 0.5) * both_ab
        else:
            both_ab = torch.zeros_like(same_cat)
            diff_ab = torch.zeros_like(same_cat)

        has_leak_feed = feed_has_leak.squeeze(-1).float()[:, :, None]
        if f5_raw is not None:
            f5_f = f5_raw.float()
            f5_r0 = feed_rank(f5_f[..., F5W_NEXT_COL], cand_mask)
            f5_r11 = feed_rank(f5_f[..., F5W_NEXTRUN_COL], cand_mask)
            diff_leak_a = (f5_r0[:, :, None] - f5_r0[:, None, :]) * has_leak_feed
            diff_leak_b = (f5_r11[:, :, None] - f5_r11[:, None, :]) * has_leak_feed
        elif x2_raw is not None:
            x2_f = x2_raw.float()
            x2_r0 = feed_rank(x2_f[..., 0], cand_mask)
            x2_rl = feed_rank(x2_f[..., -1], cand_mask)
            diff_leak_a = (x2_r0[:, :, None] - x2_r0[:, None, :]) * has_leak_feed
            diff_leak_b = (x2_rl[:, :, None] - x2_rl[:, None, :]) * has_leak_feed
        else:
            diff_leak_a = torch.zeros_like(same_cat)
            diff_leak_b = torch.zeros_like(same_cat)

        static_pair = torch.stack(
            [same_cat, cos_masked, both_cemb, *diff_f, diff_ab, both_ab, diff_leak_a, diff_leak_b], dim=-1
        )
        return (static_pair * mask_2d[..., None].float()).to(dtype)

    def forward(
        self,
        cand_mask: Tensor,
        cand_cat: Tensor,
        cand_num: Tensor,
        cand_tok: Tensor,
        hist_ctx: Tensor,
        cand_cos: Tensor,
        has_cemb: Tensor,
        scc_mat: Tensor,
        ab_raw: Tensor | None,
        f5_raw: Tensor | None,
        x2_raw: Tensor | None,
        feed_has_leak: Tensor,
        use_ab: bool,
    ) -> Tensor:
        mask_2d = cand_mask[:, :, None] & cand_mask[:, None, :]
        dtype = cand_tok.dtype
        static_pair = self._build_static_pair(
            cand_mask,
            cand_cat,
            cand_num,
            cand_cos,
            has_cemb,
            ab_raw,
            f5_raw,
            x2_raw,
            feed_has_leak,
            use_ab,
            mask_2d,
            dtype,
        )

        norm_cand = self.cand_norm(cand_tok)
        lat_cand = torch.tanh(
            torch.bmm(self.pair_cand_q(norm_cand), self.pair_cand_k(norm_cand).transpose(1, 2)) * self.inv_sqrt_latent
        )
        norm_hist = self.hist_norm(hist_ctx)
        lat_hist = torch.tanh(
            torch.bmm(self.pair_hist_q(norm_hist), self.pair_hist_k(norm_hist).transpose(1, 2)) * self.inv_sqrt_latent
        )

        pair_raw = torch.cat(
            [static_pair, scc_mat.permute(0, 2, 3, 1).to(dtype), lat_cand[..., None], lat_hist[..., None]], dim=-1
        )
        return fn.silu(self.edge_norm(self.edge_proj(pair_raw))) * mask_2d[..., None].to(dtype)


class EdgeMessagePassing(nn.Module):
    """QK-independent edge-gated message passing over compact 2D edge features E[B, M, M, d_edge]."""

    def __init__(
        self,
        dim: int,
        edge_dim: int = PAIR_EDGE_DIM,
        edge_heads: int = PAIR_EDGE_HEADS,
        dropout: float = 0.0,
        ls_init: float = 0.20,
    ) -> None:
        super().__init__()
        self.edge_dim = edge_dim
        self.edge_heads = edge_heads
        self.msg_dim = max(16, dim // (2 * edge_heads))
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.edge_logits = nn.Linear(edge_dim, edge_heads, bias=False)
        nn.init.normal_(self.edge_logits.weight, std=EMB_INIT_STD)
        self.val_proj = nn.Linear(dim, edge_heads * self.msg_dim, bias=False)
        self.out_proj = nn.Linear(edge_heads * (self.msg_dim + edge_dim), dim, bias=False)
        self.out_gate = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.layer_scale = nn.Parameter(torch.full((dim,), ls_init))

    def forward(self, x: Tensor, edge_feat: Tensor, cand_mask: Tensor) -> Tensor:
        bsz, max_cand, _ = x.shape
        normed = self.norm(x)
        logits = self.edge_logits(edge_feat).permute(0, 3, 1, 2)
        logits = logits.masked_fill(~cand_mask[:, None, None, :], float('-inf'))
        attn_edge = torch.softmax(logits, dim=-1) * cand_mask[:, None, :, None].to(logits.dtype)

        val_t = self.val_proj(normed).view(bsz, max_cand, self.edge_heads, self.msg_dim).transpose(1, 2)
        msg = torch.matmul(attn_edge, val_t).transpose(1, 2).reshape(bsz, max_cand, self.edge_heads * self.msg_dim)
        attn_bm = attn_edge.permute(0, 2, 1, 3).reshape(bsz * max_cand, self.edge_heads, max_cand)
        edge_bm = edge_feat.reshape(bsz * max_cand, max_cand, self.edge_dim)
        edge_summary = torch.bmm(attn_bm, edge_bm).view(bsz, max_cand, self.edge_heads * self.edge_dim)
        fused = self.out_proj(torch.cat([msg, edge_summary], dim=-1))
        gated = fused * torch.sigmoid(self.out_gate(normed))
        return x + self.drop(self.layer_scale * gated)


class PairGraphLayer(nn.Module):
    """2D-biased candidate attention + QK-independent EdgeMessagePassing + SwiGLU FFN with LayerScale."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        ffn_hidden: int,
        edge_dim: int,
        edge_heads: int,
        dropout: float,
        ls_init: float,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = nn.RMSNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.edge_to_bias = nn.Linear(edge_dim, n_heads, bias=False)
        nn.init.normal_(self.edge_to_bias.weight, std=EMB_INIT_STD)
        self.proj_out = nn.Linear(dim, dim, bias=False)
        self.ls1 = nn.Parameter(torch.full((dim,), ls_init))

        self.edge_mp = EdgeMessagePassing(
            dim, edge_dim=edge_dim, edge_heads=edge_heads, dropout=dropout, ls_init=ls_init
        )

        self.norm2 = nn.RMSNorm(dim, eps=1e-6)
        self.ffn = SwiGLU(dim, ffn_hidden)
        self.ls2 = nn.Parameter(torch.full((dim,), ls_init))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, edge_feat: Tensor, cand_mask: Tensor) -> Tensor:
        bsz, max_cand, dim = x.shape
        qkv = self.qkv(self.norm1(x)).view(bsz, max_cand, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        bias = self.edge_to_bias(edge_feat).permute(0, 3, 1, 2).to(qkv.dtype)
        bias = bias.masked_fill(~cand_mask[:, None, None, :], float('-inf'))
        attn = fn.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=bias, dropout_p=0.0)
        x = x + self.drop(self.ls1 * self.proj_out(attn.transpose(1, 2).reshape(bsz, max_cand, dim)))
        x = self.edge_mp(x, edge_feat, cand_mask)
        return x + self.drop(self.ls2 * self.ffn(self.norm2(x)))


class MultiScaleBilinearHead(nn.Module):
    """Multi-scale graph/input fusion with feed-user bilinear interaction and SwiGLU scoring head."""

    def __init__(self, dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.in_norm = nn.RMSNorm(dim, eps=1e-6)
        self.early_norm = nn.RMSNorm(dim, eps=1e-6)
        self.mid_norm = nn.RMSNorm(dim, eps=1e-6)
        self.final_norm = nn.RMSNorm(dim, eps=1e-6)
        self.ms_proj = nn.Linear(4 * dim, dim)
        self.ms_norm = nn.RMSNorm(dim, eps=1e-6)

        self.pool_score = nn.Linear(dim, 1, bias=False)
        self.ctx_proj = nn.Linear(2 * dim, dim)
        self.ctx_norm = nn.RMSNorm(dim, eps=1e-6)

        self.bi_left = nn.Linear(dim, dim, bias=False)
        self.bi_right = nn.Linear(dim, dim, bias=False)

        self.joint_norm = nn.RMSNorm(2 * dim, eps=1e-6)
        self.head_w12 = nn.Linear(2 * dim, 4 * dim, bias=False)
        self.head_w3 = nn.Linear(2 * dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, 1)

    def forward(
        self,
        cand_input: Tensor,
        h_early: Tensor,
        h_mid: Tensor,
        h_final: Tensor,
        user_tok: Tensor,
        cand_mask: Tensor,
    ) -> Tensor:
        h_final_norm = self.final_norm(h_final)
        ms_cat = torch.cat(
            [self.in_norm(cand_input), self.early_norm(h_early), self.mid_norm(h_mid), h_final_norm], dim=-1
        )
        ms_feat = self.ms_norm(self.ms_proj(ms_cat))

        pool_logits = self.pool_score(h_final_norm).squeeze(-1).masked_fill(~cand_mask, float('-inf'))
        pool_weights = torch.softmax(pool_logits, dim=-1) * cand_mask.to(h_final_norm.dtype)
        feed_attn_ctx = (pool_weights[..., None] * h_final_norm).sum(dim=1, keepdim=True)
        feed_ctx = self.ctx_norm(self.ctx_proj(torch.cat([feed_attn_ctx, user_tok], dim=-1)))

        bilinear = self.bi_left(ms_feat) * self.bi_right(feed_ctx)
        joint = self.joint_norm(torch.cat([ms_feat, bilinear], dim=-1))
        gate, val = self.head_w12(joint).chunk(2, dim=-1)
        hidden = self.head_w3(self.drop(fn.silu(gate) * val))
        return self.out(self.out_norm(hidden))


class PairGraphV33ZeroRanker(BaseZeroV3Ranker):
    """PairGraph-2D V3.3-Zero ranker: 2D pairwise graph + Edge-Gated MP + TabR(key_scale=True) + bilinear head."""

    def __init__(self, cfg: ZeroV3Config) -> None:
        super().__init__(cfg)
        dim = cfg.d_model
        hist_hidden = max(64, (2 * dim) // 64 * 64)
        graph_hidden = max(64, (2 * dim) // 64 * 64)

        self.item = build_item_tower(dim, cfg.dropout)
        self.user = build_user_tower(dim, cfg.dropout)
        self.cat = nn.Embedding(N_CATEGORIES, dim)
        self.et = nn.Embedding(16, dim)
        self.es = nn.Embedding(N_EVENT_SOURCES, dim)
        self.rec = nn.Embedding(cfg.hmax + 1, dim)
        init_small_embeddings((self.cat, self.et, self.es, self.rec))
        self.cand_missing_vec = nn.Parameter(torch.zeros(dim))
        self.hist_missing_vec = nn.Parameter(torch.zeros(dim))

        self.core_mlp = nn.Sequential(
            nn.Linear(N_CORE_DENSE, 2 * dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(2 * dim, dim),
            nn.LayerNorm(dim),
        )
        self.ab_tower = build_zero_tower(N_AB23_DENSE, dim, cfg.dropout) if cfg.use_ab else None
        self.classic_tower = build_zero_tower(N_CLASSIC_DENSE, dim, cfg.dropout) if cfg.use_classic else None
        self.f5_tower = build_zero_tower(N_F5W_DENSE, dim, cfg.dropout) if cfg.use_f5 else None
        self.ist_tower = build_zero_tower(N_IST_DENSE, dim, cfg.dropout) if cfg.use_ist else None
        self.df_tower = build_zero_tower(N_DF_DENSE, dim, cfg.dropout) if cfg.use_df else None
        self.sasha_cf_tower = build_zero_tower(N_SASHA_CF_DENSE, dim, cfg.dropout) if cfg.use_sasha_cf else None
        self.sasha_pop_tower = build_zero_tower(N_SASHA_POP_DENSE, dim, cfg.dropout) if cfg.use_sasha_pop else None
        self.sasha_x2_tower = build_zero_tower(N_SASHA_X2_DENSE, dim, cfg.dropout) if cfg.use_sasha_x2 else None

        self.session_conv = MultiScaleSessionConv(dim)
        self.tabr_retrieval = TabrSinkRetrieval(dim, num_slots=cfg.tabr_slots, drop=cfg.dropout, key_scale=True)

        self.hist_in_norm = nn.RMSNorm(dim, eps=1e-6)
        self.cand_in_norm = nn.RMSNorm(dim, eps=1e-6)
        self.h2c_cross = HistToCandCross(dim, cfg.n_heads, cfg.dropout, cfg.layer_scale_init)
        self.hist_layers = nn.ModuleList(
            HistSelfBlock(dim, cfg.n_heads, hist_hidden, cfg.dropout, cfg.layer_scale_init)
            for _ in range(cfg.n_hist_layers)
        )
        self.c2h_early = CandHistCrossBlock(dim, cfg.n_heads, cfg.dropout, cfg.layer_scale_init)
        self.c2h_mid = CandHistCrossBlock(dim, cfg.n_heads, cfg.dropout, cfg.layer_scale_init)

        self.edge_builder = PairEdgeBuilder(dim, edge_dim=PAIR_EDGE_DIM, latent_dim=PAIR_LATENT_DIM)
        self.graph_layers = nn.ModuleList(
            PairGraphLayer(
                dim,
                cfg.n_heads,
                graph_hidden,
                edge_dim=PAIR_EDGE_DIM,
                edge_heads=PAIR_EDGE_HEADS,
                dropout=cfg.dropout,
                ls_init=cfg.layer_scale_init,
            )
            for _ in range(cfg.n_cand_layers)
        )
        self._init_residual_scales(cfg.n_hist_layers, cfg.n_cand_layers)
        self.out_norm = nn.RMSNorm(dim, eps=1e-6)

        self.head = MultiScaleBilinearHead(dim, dropout=cfg.dropout)
        self.f5_wide = nn.Linear(N_F5W_DENSE, 1, bias=False) if cfg.use_f5 else None
        self.f5_tok_skip = nn.Linear(dim, 1, bias=False) if cfg.use_f5 else None
        if self.f5_wide is not None and self.f5_tok_skip is not None:
            nn.init.zeros_(self.f5_wide.weight)
            nn.init.zeros_(self.f5_tok_skip.weight)
        self.x2_wide = nn.Linear(N_SASHA_X2_DENSE, 1, bias=False) if cfg.use_sasha_x2 else None
        self.x2_tok_skip = nn.Linear(dim, 1, bias=False) if cfg.use_sasha_x2 else None
        if self.x2_wide is not None and self.x2_tok_skip is not None:
            nn.init.zeros_(self.x2_wide.weight)
            nn.init.zeros_(self.x2_tok_skip.weight)

        self.position_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.incat_pos_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.hist_ssl_mask_vec = nn.Parameter(torch.randn(dim) * EMB_INIT_STD)
        self.ssl_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, EMBEDDING_DIM))

    def compile_hot_blocks(self) -> None:
        """Compile clean flat-tensor submodules in-place after EMA deepcopy (preserves state_dict keys)."""
        self._compile_base_blocks()
        self.edge_builder.compile(dynamic=True, mode='default')  # type: ignore[no-untyped-call]
        for graph_layer in self.graph_layers:
            graph_layer.compile(dynamic=True, mode='default')
        for hist_layer in self.hist_layers:
            hist_layer.compile(dynamic=True, mode='default')
        self.c2h_early.compile_update()
        for submod in (
            self.h2c_cross,
            self.c2h_mid,
            self.head,
            self.tabr_retrieval,
            self.session_conv,
            self.item,
            self.core_mlp,
        ):
            submod.compile(dynamic=True, mode='default')  # type: ignore[no-untyped-call]

    def _init_residual_scales(self, n_hist_layers: int, n_cand_layers: int) -> None:
        """Apply depth-scaled initialization to output projections in history and 2D graph blocks."""
        hist_std = EMB_INIT_STD / math.sqrt(2.0 * max(n_hist_layers, 1))
        for hist_layer in self.hist_layers:
            if isinstance(hist_layer, HistSelfBlock):
                nn.init.normal_(hist_layer.proj_out.weight, std=hist_std)
                nn.init.normal_(hist_layer.ffn.w3.weight, std=hist_std)

        graph_std = EMB_INIT_STD / math.sqrt(3.0 * max(n_cand_layers, 1))
        for graph_layer in self.graph_layers:
            if isinstance(graph_layer, PairGraphLayer):
                nn.init.normal_(graph_layer.proj_out.weight, std=graph_std)
                nn.init.normal_(graph_layer.edge_mp.out_proj.weight, std=graph_std)
                nn.init.normal_(graph_layer.ffn.w3.weight, std=graph_std)

    def _encode_history(
        self,
        batch: dict[str, Tensor],
        user_tok: Tensor,
        cand_init: Tensor | None,
        cand_mask: Tensor | None,
        ssl_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Encode [user, history] via 11.3x item tower, MultiScaleSessionConv, h2c cross-attn, and HistSelfBlocks."""
        hist_mask = batch['hm']
        bsz, max_hist = hist_mask.shape
        packed = batch['hx']
        hist_valid = hist_mask & (batch['he'] >= 0)
        dtype = user_tok.dtype

        content = self.item((batch['Eh'] * EMB_SCALE).to(dtype)) * hist_valid[..., None].to(dtype) + (
            (~hist_valid)[..., None].to(dtype) * self.hist_missing_vec
        )
        if ssl_mask is not None:
            content = torch.where(ssl_mask[..., None], self.hist_ssl_mask_vec.to(content.dtype), content)
        rec_idx = torch.arange(max_hist, device=hist_mask.device)[None, :].expand(bsz, max_hist)
        hist_tok = (
            content
            + self.cat((packed & 255).clamp(0, N_CATEGORIES - 1))
            + self.et(((packed >> 8) & 255).clamp(0, 15))
            + self.es(((packed >> 16) & 255).clamp(0, N_EVENT_SOURCES - 1))
            + self.rec(rec_idx.clamp(max=self.cfg.hmax))
        )
        hist_tok = self.session_conv(hist_tok, hist_mask)
        mem = self.hist_in_norm(torch.cat([user_tok, hist_tok], dim=1))
        mem_mask = torch.cat([torch.ones(bsz, 1, dtype=torch.bool, device=hist_mask.device), hist_mask], dim=1)
        if cand_init is not None and cand_mask is not None:
            mem = self.h2c_cross(mem, cand_init, cand_mask)
        attn_mask = mem_mask[:, None, None, :]
        for hist_layer in self.hist_layers:
            mem = hist_layer(mem, attn_mask)
        return mem, mem_mask

    def compute_history_ssl_loss(self, batch: dict[str, Tensor], no_sync: bool = False) -> Tensor:
        """15% masked history event symmetric InfoNCE with item_id false-negative masking."""
        ssl_mask, rand_key = self._sample_ssl_mask(batch)
        if no_sync:
            ue_scaled, has_ue = scale_user_emb(batch['ue'])
            user_tok = (self.user(ue_scaled) * has_ue)[:, None, :]
            encoded_mem, _ = self._encode_history(batch, user_tok, None, None, ssl_mask=ssl_mask)
            return self._compute_ssl_nosync(encoded_mem[:, 1:], batch, ssl_mask, rand_key, self.ssl_proj)

        pos_coords = torch.nonzero(ssl_mask, as_tuple=False)
        if len(pos_coords) < 32:
            return torch.zeros((), device=ssl_mask.device, dtype=torch.float32)

        ue_scaled, has_ue = scale_user_emb(batch['ue'])
        user_tok = (self.user(ue_scaled) * has_ue)[:, None, :]
        encoded_mem, _ = self._encode_history(batch, user_tok, None, None, ssl_mask=ssl_mask)
        if len(pos_coords) > self.cfg.ssl_cap:
            perm = torch.randperm(len(pos_coords), device=ssl_mask.device)[: self.cfg.ssl_cap]
            pos_coords = pos_coords[perm]

        b_idx, k_idx = pos_coords[:, 0], pos_coords[:, 1]
        return self.compute_symmetric_infonce(
            encoded_mem[b_idx, k_idx + 1], batch['Eh'][b_idx, k_idx], batch['hi'][b_idx, k_idx], self.ssl_proj
        )

    def _build_tokens(self, batch: dict[str, Tensor]) -> dict[str, Any]:
        """Build user/candidate tokens, TabrSinkRetrieval residual, active towers, and lsim matrices."""
        batch, dropped = self._apply_calibrated_dropout(batch)
        cand_mask = batch['cm']
        hist_mask = batch['hm']
        hist_valid = hist_mask & (batch['he'] >= 0)
        has_cemb = (batch['ce'] >= 0) & cand_mask

        sim_ch = torch.bmm(batch['Ec'], batch['Eh'].transpose(1, 2))
        cand_cos = torch.bmm(batch['Ec'], batch['Ec'].transpose(1, 2)).float()
        sl_mat, scc_mat = self.compute_lsim(batch, has_cemb, hist_valid)

        with torch.autocast('cuda', enabled=False):
            blocks, feed_has_leak = self.build_feature_blocks(batch, dropped, sim_ch.float(), cand_cos, sl_mat)
            normed = self.normalize_feature_blocks(blocks, feed_has_leak)

        ue_scaled, has_ue = scale_user_emb(batch['ue'])
        user_tok = (self.user(ue_scaled) * has_ue)[:, None, :]
        dtype = user_tok.dtype

        item_tok = self.item((batch['Ec'] * EMB_SCALE).to(dtype)) * has_cemb[..., None].to(dtype)
        cat_tok = self.cat(batch['cat'].clamp(0, N_CATEGORIES - 1))
        core_tok = self.core_mlp(normed['core'].to(dtype))  # type: ignore[union-attr]

        f5_tok = (
            self.f5_tower(normed['f5'].to(dtype)) * feed_has_leak.to(dtype)
            if (self.f5_tower is not None and normed['f5'] is not None)
            else None
        )
        x2_tok = (
            self.sasha_x2_tower(normed['sasha_x2'].to(dtype)) * feed_has_leak.to(dtype)
            if (self.sasha_x2_tower is not None and normed['sasha_x2'] is not None)
            else None
        )
        ab_tok = (
            self.ab_tower(normed['ab'].to(dtype)) if (self.ab_tower is not None and normed['ab'] is not None) else None
        )
        cls_tok = (
            self.classic_tower(normed['classic'].to(dtype))
            if (self.classic_tower is not None and normed['classic'] is not None)
            else None
        )
        ist_tok = (
            self.ist_tower(normed['ist'].to(dtype))
            if (self.ist_tower is not None and normed['ist'] is not None)
            else None
        )
        df_tok = (
            self.df_tower(normed['df'].to(dtype)) if (self.df_tower is not None and normed['df'] is not None) else None
        )
        scf_tok = (
            self.sasha_cf_tower(normed['sasha_cf'].to(dtype))
            if (self.sasha_cf_tower is not None and normed['sasha_cf'] is not None)
            else None
        )
        spop_tok = (
            self.sasha_pop_tower(normed['sasha_pop'].to(dtype))
            if (self.sasha_pop_tower is not None and normed['sasha_pop'] is not None)
            else None
        )

        tower_sum = core_tok
        for extra_tok in (f5_tok, x2_tok, ab_tok, cls_tok, ist_tok, df_tok, scf_tok, spop_tok):
            if extra_tok is not None:
                tower_sum = tower_sum + extra_tok

        tabr_tok = self.tabr_retrieval(batch['Ec'], batch['Eh'], hist_valid, has_cemb, batch['hx'], sim_ch).to(
            dtype
        ) * cand_mask[..., None].to(dtype)
        base_cand = item_tok + cat_tok + tower_sum + user_tok + (~has_cemb)[..., None].to(dtype) * self.cand_missing_vec
        cand_init = self.cand_in_norm(base_cand)
        cand_tok = cand_init + tabr_tok

        return {
            'batch': batch,
            'ab_raw': dropped['ab'],
            'f5_raw': dropped['f5'],
            'x2_raw': dropped['sasha_x2'],
            'user_tok': user_tok,
            'cand_init': cand_init,
            'cand_tok': cand_tok,
            'sim_ch': sim_ch,
            'cand_cos': cand_cos,
            'has_cemb': has_cemb,
            'sl_mat': sl_mat,
            'scc_mat': scc_mat,
            'f5_norm': normed['f5'],
            'f5_tok': f5_tok,
            'x2_norm': normed['sasha_x2'],
            'x2_tok': x2_tok,
            'feed_has_leak': feed_has_leak,
            'cand_mask': cand_mask,
            'scale_terms': {
                'item_tok': item_tok,
                'user_tok': user_tok.expand_as(item_tok),
                'cat': cat_tok,
                'core_mlp': core_tok,
                'ab_tower': ab_tok,
                'f5_tower': f5_tok,
                'sasha_x2_tower': x2_tok,
                'sasha_cf_tower': scf_tok,
                'sasha_pop_tower': spop_tok,
                'classic_tower': cls_tok,
                'ist_tower': ist_tok,
                'tabr_out_std': tabr_tok,
            },
        }

    def _run_graph_stack(
        self,
        cand_state: Tensor,
        edge_feat: Tensor,
        cand_mask: Tensor,
        mem: Tensor,
        mem_mask: Tensor,
        sim_ch: Tensor,
        sl_mat: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run PairGraphLayers with mid-stack history re-reading and return (h_early, h_mid, h_final)."""
        n_layers = len(self.graph_layers)
        mid_idx = max(0, (n_layers // 2) - 1)
        h_early = cand_state
        h_mid = cand_state
        state = cand_state

        for layer_idx, graph_layer in enumerate(self.graph_layers):
            if self.cfg.grad_ckpt and self.training:
                state = grad_checkpoint(graph_layer, state, edge_feat, cand_mask, use_reentrant=False)
            else:
                state = graph_layer(state, edge_feat, cand_mask)
            if layer_idx == 0:
                h_early = state
            if layer_idx == mid_idx:
                h_mid = state
                if n_layers > 1:
                    state = self.c2h_mid(state, mem, mem_mask, sim_ch, sl_mat)
        return h_early, h_mid, self.out_norm(state)

    def forward(self, batch: dict[str, Tensor], with_aux: bool = False) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Forward pass returning (score, pos_score, incat_score) in float32."""
        ctx = self._build_tokens(batch)
        mem, mem_mask = self._encode_history(ctx['batch'], ctx['user_tok'], ctx['cand_init'], ctx['cand_mask'])
        hist_ctx = self.c2h_early.run_update(ctx['cand_tok'], mem, mem_mask, ctx['sim_ch'], ctx['sl_mat'])
        cand_state = ctx['cand_tok'] + self.c2h_early.drop(self.c2h_early.layer_scale * hist_ctx)

        edge_feat = self.edge_builder(
            ctx['cand_mask'],
            ctx['batch']['cat'],
            ctx['batch']['cf'],
            cand_state,
            hist_ctx,
            ctx['cand_cos'],
            ctx['has_cemb'],
            ctx['scc_mat'],
            ctx['ab_raw'],
            ctx['f5_raw'],
            ctx['x2_raw'],
            ctx['feed_has_leak'],
            self.cfg.use_ab,
        )
        h_early, h_mid, h_final = self._run_graph_stack(
            cand_state, edge_feat, ctx['cand_mask'], mem, mem_mask, ctx['sim_ch'], ctx['sl_mat']
        )

        with torch.autocast('cuda', enabled=False):
            cand_mask = ctx['cand_mask']
            leak_mask = ctx['feed_has_leak'].squeeze(-1).float() * cand_mask.float()
            leak_skip = torch.zeros_like(leak_mask)
            if self.f5_wide is not None and self.f5_tok_skip is not None and ctx['f5_norm'] is not None:
                leak_skip = (
                    self.f5_tok_skip(ctx['f5_tok'].float()).squeeze(-1)
                    + self.f5_wide(ctx['f5_norm'].float()).squeeze(-1)
                ) * leak_mask
            elif self.x2_wide is not None and self.x2_tok_skip is not None and ctx['x2_norm'] is not None:
                leak_skip = (
                    self.x2_tok_skip(ctx['x2_tok'].float()).squeeze(-1)
                    + self.x2_wide(ctx['x2_norm'].float()).squeeze(-1)
                ) * leak_mask
            h_final_f = h_final.float()
            score = (
                self.head(
                    ctx['cand_init'].float(),
                    h_early.float(),
                    h_mid.float(),
                    h_final_f,
                    ctx['user_tok'].float(),
                    cand_mask,
                )
                .squeeze(-1)
                .float()
                + leak_skip
            )
            pos_sc = self.position_head(h_final_f).squeeze(-1).float() if with_aux else None
            incat_sc = self.incat_pos_head(h_final_f).squeeze(-1).float() if with_aux else None
        return score, pos_sc, incat_sc

    @torch.no_grad()
    def inspect_init_scales(self, batch: dict[str, Tensor]) -> dict[str, float]:
        """Measure cand_tok summands, TabrSinkRetrieval key_diff std, and 2D edge_feat std for INIT SCALE CHECK."""
        was_train = self.training
        self.eval()
        self.tabr_retrieval.track_stats = True
        try:
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=batch['Ec'].is_cuda):
                ctx = self._build_tokens(batch)
                mem, mem_mask = self._encode_history(ctx['batch'], ctx['user_tok'], ctx['cand_init'], ctx['cand_mask'])
                hist_ctx = self.c2h_early.run_update(ctx['cand_tok'], mem, mem_mask, ctx['sim_ch'], ctx['sl_mat'])
                cand_state = ctx['cand_tok'] + self.c2h_early.layer_scale * hist_ctx
                edge_feat = self.edge_builder(
                    ctx['cand_mask'],
                    ctx['batch']['cat'],
                    ctx['batch']['cf'],
                    cand_state,
                    hist_ctx,
                    ctx['cand_cos'],
                    ctx['has_cemb'],
                    ctx['scc_mat'],
                    ctx['ab_raw'],
                    ctx['f5_raw'],
                    ctx['x2_raw'],
                    ctx['feed_has_leak'],
                    self.cfg.use_ab,
                )
        finally:
            self.tabr_retrieval.track_stats = False

        mask = ctx['cand_mask']
        mask_2d = mask[:, :, None] & mask[:, None, :]
        out: dict[str, float] = {}
        for name, tensor in ctx['scale_terms'].items():
            if tensor is None:
                continue
            out[name] = float(tensor.float()[mask].std().item())
        out['tabr_key_diff_std'] = self.tabr_retrieval.last_key_diff_std
        out['edge_feat_std'] = float(edge_feat.float()[mask_2d].std().item())
        if was_train:
            self.train()
        return out
