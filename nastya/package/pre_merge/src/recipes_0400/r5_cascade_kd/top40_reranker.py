from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from recipes_0400.common.constants import (
    AGE_PROX_TOL,
    EMB_DIM,
    MAX_HIST,
    N_CATS,
    N_MASS,
    N_SRC,
    N_TYP,
    NEAR_DUP_COS_THR,
)
from recipes_0400.r1_unified_fusion.model_fusion import (
    NEG,
    TransformerLayer,
    compute_mass_flags,
    numeric_harmonics,
    unit_vec,
)

N_PAIR_EDGE = 11


class TopKCascadeReranker(nn.Module):
    """Deep Stage-2 Cross-Encoder (d=384, 4 joint layers) with 40x40 antisymmetric pairwise tournament."""

    def __init__(
        self,
        *,
        d: int = 384,
        heads: int = 8,
        layers: int = 4,
        dropout: float = 0.05,
        n_s1_models: int = 3,
        extra_dim: int = 0,
    ):
        super().__init__()
        self.d = d
        self.heads = heads
        self.layers = layers
        self.n_s1_models = n_s1_models

        self.u_proj = nn.Linear(EMB_DIM, d)
        self.h_emb_proj = nn.Linear(EMB_DIM, d)
        self.c_emb_proj = nn.Linear(EMB_DIM, d)
        self.c_cat = nn.Embedding(N_CATS, d)
        self.h_cat = nn.Embedding(N_CATS, d)
        self.h_typ = nn.Embedding(N_TYP, d)
        self.h_src = nn.Embedding(N_SRC, d)
        self.h_rec = nn.Embedding(MAX_HIST, d)
        self.role = nn.Parameter(torch.randn(3, d) * 0.02)

        tab_in = 40 + N_MASS + n_s1_models + 5 + extra_dim
        self.tab_proj = nn.Sequential(nn.Linear(tab_in, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))

        self.pair_bias_mlp = nn.Sequential(nn.Linear(N_PAIR_EDGE, 64), nn.GELU(), nn.Linear(64, layers * heads))
        nn.init.zeros_(self.pair_bias_mlp[-1].weight)
        nn.init.zeros_(self.pair_bias_mlp[-1].bias)

        self.cross_cos_w = nn.Parameter(torch.full((layers, heads), 1.5))

        self.in_norm = nn.LayerNorm(d)
        self.blocks = nn.ModuleList([TransformerLayer(d, heads, dropout) for _ in range(layers)])
        self.out_norm = nn.LayerNorm(d)

        self.node_delta = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        nn.init.zeros_(self.node_delta[-1].weight)
        nn.init.zeros_(self.node_delta[-1].bias)

        self.pair_proj_i = nn.Linear(d, 32)
        self.pair_proj_j = nn.Linear(d, 32)
        self.pair_duel = nn.Sequential(nn.Linear(64 + N_PAIR_EDGE, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.pair_duel[-1].weight)
        nn.init.zeros_(self.pair_duel[-1].bias)

    def _build_pair_edges(self, b: dict, ce: torch.Tensor) -> torch.Tensor:
        """Build [B, K, K, 11] antisymmetric pairwise edge tensor across top-K candidates."""
        cm = b['cm']
        f = b['f'].float()
        s1_mean = b['s1_mean'].float()
        s1_rank = b['s1_rank'].float()
        s1_spread = b['s1_spread'].float()
        cf_sig = b['cf_sig'].float()

        cos_cc = torch.bmm(ce, ce.transpose(1, 2))
        same_cat = (b['c_cat'].unsqueeze(2) == b['c_cat'].unsqueeze(1)).float()
        f4 = f[..., 3]
        near_dup = ((cos_cc > NEAR_DUP_COS_THR) & ((f4.unsqueeze(2) - f4.unsqueeze(1)).abs() <= AGE_PROX_TOL)).float()

        df1 = f[..., 0].unsqueeze(2) - f[..., 0].unsqueeze(1)
        df2 = f[..., 1].unsqueeze(2) - f[..., 1].unsqueeze(1)
        df4 = f4.unsqueeze(2) - f4.unsqueeze(1)
        df5 = f[..., 4].unsqueeze(2) - f[..., 4].unsqueeze(1)
        ds1 = s1_mean.unsqueeze(2) - s1_mean.unsqueeze(1)
        drk = s1_rank.unsqueeze(2) - s1_rank.unsqueeze(1)
        dsp = s1_spread.unsqueeze(2) - s1_spread.unsqueeze(1)
        dcf = cf_sig.unsqueeze(2) - cf_sig.unsqueeze(1)

        E = torch.stack([cos_cc, same_cat, near_dup, df1, df2, df4, df5, ds1, drk, dsp, dcf], dim=-1)
        valid_pair = (cm.unsqueeze(2) & cm.unsqueeze(1)).unsqueeze(-1).float()
        return E * valid_pair

    def forward(self, b: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (s_refined = s1_mean + delta, delta) [B, K] in float32."""
        cm, hm = b['cm'], b['hm']
        B, K = cm.shape
        L = hm.shape[1]
        N = 1 + L + K

        u = unit_vec(b['u_emb'].float())
        ce = unit_vec(b['c_emb'].float()) * b['c_has'].unsqueeze(-1).float()
        he = unit_vec(b['h_emb'].float()) * b['h_has'].unsqueeze(-1).float()

        cos_u = (ce * u.unsqueeze(1)).sum(-1) * cm.float()
        cos_ch = torch.bmm(ce, he.transpose(1, 2))
        h_ok = b['h_has'] & hm
        hmax = cos_ch.masked_fill(~h_ok.unsqueeze(1), -2.0).max(-1).values
        hmax = torch.where(hmax < -1.5, torch.zeros_like(hmax), hmax) * cm.float()

        parts = [
            numeric_harmonics(b['f'], cm),
            compute_mass_flags(b['f'], cm),
            b['s1_mat'].float(),
            torch.stack([b['s1_mean'].float(), b['s1_spread'].float(), b['s1_rank'].float(), cos_u, hmax], dim=-1),
        ]
        if b.get('extra') is not None:
            parts.append(b['extra'].float())
        tab = torch.cat(parts, dim=-1) * cm.unsqueeze(-1).float()

        tu = self.u_proj(u) + self.role[0]
        rec_idx = torch.arange(L, device=cm.device).clamp_max(MAX_HIST - 1)
        th = (
            self.h_emb_proj(he)
            + self.h_cat(b['h_cat'].clamp(0, N_CATS - 1))
            + self.h_typ(b['h_typ'].clamp(0, N_TYP - 1))
            + self.h_src(b['h_src'].clamp(0, N_SRC - 1))
            + self.h_rec(rec_idx)[None]
            + self.role[1]
        ) * hm.unsqueeze(-1).float()
        tc = (
            self.c_emb_proj(ce) + self.c_cat(b['c_cat'].clamp(0, N_CATS - 1)) + self.tab_proj(tab) + self.role[2]
        ) * cm.unsqueeze(-1).float()

        E_cc = self._build_pair_edges(b, ce)
        cc_bias = self.pair_bias_mlp(E_cc).view(B, K, K, self.layers, self.heads).permute(3, 0, 4, 1, 2)

        keys = torch.cat([cm.new_ones(B, 1), hm, cm], dim=1)
        joint_bias = torch.zeros((self.layers, B, self.heads, N, N), device=cm.device, dtype=tc.dtype)

        ch_b = cos_ch[:, None, :, :] * self.cross_cos_w[:, None, :, None, None]
        joint_bias[:, :, :, 1 + L :, 1 : 1 + L] = ch_b.to(tc.dtype)
        joint_bias[:, :, :, 1 : 1 + L, 1 + L :] = ch_b.transpose(-1, -2).to(tc.dtype)

        joint_bias[:, :, :, 1 + L :, 1 + L :] = cc_bias.to(tc.dtype)
        joint_bias = joint_bias.masked_fill(~keys[None, :, None, None, :], NEG)

        z = self.in_norm(torch.cat([tu.unsqueeze(1), th, tc], dim=1))
        for i, blk in enumerate(self.blocks):
            z = blk(z, None, joint_bias[i])
        y = self.out_norm(z[:, 1 + L :])

        d_node = self.node_delta(y).squeeze(-1)
        pi = self.pair_proj_i(y)
        pj = self.pair_proj_j(y)
        pair_in = torch.cat(
            [
                pi.unsqueeze(2).expand(B, K, K, 32),
                pj.unsqueeze(1).expand(B, K, K, 32),
                E_cc,
            ],
            dim=-1,
        )
        g_ij = self.pair_duel(pair_in).squeeze(-1)

        anti = g_ij - g_ij.transpose(1, 2)
        eye = torch.eye(K, dtype=torch.bool, device=cm.device)[None]
        candidate_pair_mask = cm.unsqueeze(2) & cm.unsqueeze(1) & ~eye
        d_pair = (anti * candidate_pair_mask.float()).sum(dim=-1) / candidate_pair_mask.float().sum(dim=-1).clamp_min(
            1.0
        )

        delta = (d_node + d_pair).float() * cm.float()
        s_out = (b['s1_mean'].float() + delta).masked_fill(~cm, NEG)
        return s_out, delta


def merge_top_k_with_tail(
    stage1_full: np.ndarray,
    c_off: np.ndarray,
    topk_indices: list[np.ndarray],
    topk_scores: list[np.ndarray],
    margin: float = 0.25,
) -> np.ndarray:
    """Boundary-safe merge: embeds refined top-K scores strictly above tail [K+1..M] with zero boundary inversions!"""
    out = np.asarray(stage1_full, dtype=np.float64).copy()
    for fi, (idx_local, sc_k) in enumerate(zip(topk_indices, topk_scores)):
        lo, hi = int(c_off[fi]), int(c_off[fi + 1])
        m = hi - lo
        if m == 0 or len(idx_local) == 0:
            continue
        if len(idx_local) >= m:
            out[lo + idx_local] = sc_k
            continue

        in_top = np.zeros(m, dtype=np.bool_)
        in_top[idx_local] = True
        tail_max = float(out[lo:hi][~in_top].max())
        shift = (tail_max + margin) - float(sc_k.min())
        out[lo + idx_local] = sc_k + max(shift, 0.0)
    return out
