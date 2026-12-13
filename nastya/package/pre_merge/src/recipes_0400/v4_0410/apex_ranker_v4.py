from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from recipes_0400.common.constants import (
    EMB_DIM,
    AGE_PROX_TOL,
    MAX_HIST,
    N_CATS,
    N_MASS,
    N_SRC,
    N_TYP,
    NEAR_DUP_COS_THR,
)
from recipes_0400.r1_unified_fusion.model_fusion import (
    NEG,
    compute_mass_flags,
    numeric_harmonics,
    unit_vec,
    within_cat_z,
)
from recipes_0400.v2_0406.module_b_hstu_rankformer import (
    N_MODA_FEATURES,
    future_targets,
    N_UEMB_PERP_FEATURES,
    N_X2_EXT_FEATURES,
    compute_uemb_perp_features,
)

LAMBDA_FLOOR = 1e-3


def safe_asinh_norm(x: torch.Tensor, scale: float = 1.0, clamp_val: float = 6.0) -> torch.Tensor:
    """Smoothly compresses heavy-tailed tabular features (like Δf5/Δf4 in [-50, 50]) into [-6, 6]."""
    xf = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
    return torch.asinh(xf / max(scale, 1e-3)).clamp(-clamp_val, clamp_val)


class GatedBiasedAttention(nn.Module):
    """Multi-head attention with arbitrary per-head additive prior AND per-head input-dependent sigmoid gate."""

    def __init__(self, d: int, heads: int, dropout: float = 0.05):
        super().__init__()
        assert d % heads == 0
        self.d = d
        self.heads = heads
        self.hd = d // heads
        self.dropout = dropout
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, heads)
        self.o = nn.Linear(d, d)

    def forward(self, x: torch.Tensor, kv: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        B, N, D = x.shape
        S = kv.shape[1]
        q = self.q(x).view(B, N, self.heads, self.hd).transpose(1, 2)
        k = self.k(kv).view(B, S, self.heads, self.hd).transpose(1, 2)
        v = self.v(kv).view(B, S, self.heads, self.hd).transpose(1, 2)
        mask = bias.to(q.dtype) if bias is not None else None
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        g = torch.sigmoid(self.gate(x)).transpose(1, 2).unsqueeze(-1).to(y.dtype)
        y = y * g
        return self.o(y.transpose(1, 2).contiguous().view(B, N, D))


class GatedBlock(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float = 0.05, ffn_mult: int = 3):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.att = GatedBiasedAttention(d, heads, dropout)
        self.n2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * ffn_mult, d),
        )
        self.dp = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, kv: torch.Tensor | None = None, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        y = self.n1(x)
        x = x + self.dp(self.att(y, y if kv is None else kv, bias))
        return x + self.dp(self.ffn(self.n2(x)))


class ApexRankerV4(nn.Module):
    """High-capacity V4 Set-Retrieval-Gated Transformer Ranker (supports d=384 or d=512)."""

    def __init__(
        self,
        d: int = 384,
        heads: int = 8,
        n_hist_layers: int = 2,
        n_main_layers: int = 4,
        retr_k: int = 16,
        n_metrics: int = 4,
        metric_dim: int = 32,
        dropout: float = 0.05,
        pop_dim: int = 10,
        cf_dim: int = 18,
        x2_dim: int = N_X2_EXT_FEATURES,
        moda_dim: int = N_MODA_FEATURES,
        v3_dim: int = 0,
        pal_pos_bias: bool = False,
        sfr: bool = False,
        diff_head: bool = False,
    ):
        super().__init__()
        self.d = d
        self.heads = heads
        self.n_main = n_main_layers
        self.retr_k = retr_k
        self.n_metrics = n_metrics
        self.v3_dim = int(v3_dim)
        self.pal_pos_bias = bool(pal_pos_bias)
        self.sfr = bool(sfr)
        self.diff_head = bool(diff_head)

        self.u_proj = nn.Linear(EMB_DIM, d)
        self.h_proj = nn.Linear(EMB_DIM, d)

        self.c_proj = nn.Linear(3 * EMB_DIM, d)

        self.cat_emb = nn.Embedding(N_CATS, d)
        self.typ_emb = nn.Embedding(N_TYP, d)
        self.src_emb = nn.Embedding(N_SRC, d)
        self.rec_emb = nn.Embedding(MAX_HIST, d)
        self.dom_emb = nn.Embedding(2, d)
        self.h_miss = nn.Parameter(torch.zeros(d))
        self.c_miss = nn.Parameter(torch.zeros(d))

        self.n_core_dense = 40 + N_MASS + 7 + N_UEMB_PERP_FEATURES + 5
        self.dense_norm = nn.LayerNorm(self.n_core_dense)
        self.dense_net = nn.Sequential(nn.Linear(self.n_core_dense, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.dense_skip = nn.Linear(self.n_core_dense, 1)

        self.n_wide = pop_dim + cf_dim + x2_dim + moda_dim + self.v3_dim
        self.wide_norm = nn.LayerNorm(self.n_wide)
        self.wide_net = nn.Sequential(
            nn.Linear(self.n_wide, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
        )
        self.wide_skip = nn.Linear(self.n_wide, 1)
        nn.init.zeros_(self.wide_net[-1].weight)
        nn.init.zeros_(self.wide_net[-1].bias)
        nn.init.zeros_(self.wide_skip.weight)
        nn.init.zeros_(self.wide_skip.bias)
        nn.init.zeros_(self.dense_skip.weight)
        nn.init.zeros_(self.dense_skip.bias)

        self.hn = nn.LayerNorm(d)
        self.mn = nn.LayerNorm(d)
        self.cn = nn.LayerNorm(d)
        self.hist_blocks = nn.ModuleList([GatedBlock(d, heads, dropout) for _ in range(n_hist_layers)])

        self.rkey = nn.Linear(EMB_DIM, 64, bias=False)
        self.rdiff = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, d))
        self.rval = nn.Linear(d, d)
        self.rn = nn.LayerNorm(d)
        self.rout = nn.Linear(d, d)
        self.r_rec = nn.Embedding(9, d)
        self.r_cos = nn.Parameter(torch.tensor(4.0))
        self.r_cat = nn.Parameter(torch.tensor(0.5))
        self.r_sink = nn.Parameter(torch.tensor(0.0))
        self.r_typ = nn.Parameter(torch.zeros(N_TYP))
        nn.init.zeros_(self.rout.weight)
        nn.init.zeros_(self.rout.bias)

        self.cross_blocks = nn.ModuleList([GatedBlock(d, heads, dropout) for _ in range(n_main_layers)])
        self.set_blocks = nn.ModuleList([GatedBlock(d, heads, dropout) for _ in range(n_main_layers)])

        self.ch_cos_w = nn.Parameter(torch.linspace(0.0, 6.0, heads).repeat(n_main_layers, 1))
        self.ch_cat_w = nn.Parameter(torch.zeros(n_main_layers, heads))
        self.ch_typ_w = nn.Parameter(torch.zeros(n_main_layers, heads, N_TYP))

        self.metric_proj = nn.Linear(EMB_DIM, n_metrics * metric_dim, bias=False)
        self.metric_dim = metric_dim
        self.cc_prior_w = nn.Parameter(torch.zeros(n_main_layers, heads, 3 + n_metrics))

        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.cat_res_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.ohead = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.ssl_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, EMB_DIM))
        self.future_x2_head = nn.Linear(d, 2)
        nn.init.zeros_(self.cat_res_head[-1].weight)
        nn.init.zeros_(self.cat_res_head[-1].bias)

        if self.pal_pos_bias:
            self.pal_pos_emb = nn.Embedding(257, 16)
            self.pal_exam_head = nn.Sequential(nn.Linear(18, 32), nn.SiLU(), nn.Linear(32, 1))
            nn.init.zeros_(self.pal_exam_head[-1].weight)
            nn.init.zeros_(self.pal_exam_head[-1].bias)

        self._last_c: torch.Tensor | None = None
        self._last_u_tok: torch.Tensor | None = None
        if self.diff_head:
            self.diff_t_proj = nn.Sequential(nn.Linear(64, 512), nn.SiLU(), nn.Linear(512, 512))
            self.diff_u_proj = nn.Linear(d, 512)
            self.diff_x_proj = nn.Linear(EMB_DIM, 512)
            self.diff_null_u = nn.Parameter(torch.zeros(1, 512))
            self.diff_mlp = nn.Sequential(
                nn.LayerNorm(512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, EMB_DIM)
            )
        for emb in (self.cat_emb, self.typ_emb, self.src_emb, self.rec_emb, self.dom_emb, self.r_rec):
            nn.init.normal_(emb.weight, std=0.02)

    def _assemble_wide(self, b: dict) -> torch.Tensor:
        B, M = b['cm'].shape
        dev = b['cm'].device
        if self.sfr:
            return torch.zeros((B, M, self.n_wide), device=dev, dtype=torch.float32)
        cm_f = b['cm'].unsqueeze(-1).float()

        def _get(k: str, dim: int, scale: float) -> torch.Tensor:
            t = b.get(k)
            if t is None:
                return torch.zeros((B, M, dim), device=dev, dtype=torch.float32)
            return safe_asinh_norm(t, scale=scale) * cm_f

        parts = [
            _get('pop', 10, 1.0),
            _get('cf', 18, 1.0),
            _get('x2', N_X2_EXT_FEATURES, 1.0),
            _get('moda', N_MODA_FEATURES, 1.0),
        ]
        if self.v3_dim > 0:
            parts.append(_get('v3', self.v3_dim, 2.0))
        return torch.cat(parts, dim=-1)

    def pal_exam_bias(self, b: dict) -> torch.Tensor:
        """Train-only PAL examination bias; strictly bypassed during val/test inference."""
        B, M = b['cm'].shape
        if not self.pal_pos_bias:
            return b['c_emb'].new_zeros((B, M))
        pos = b['pos']
        valid_pos = b['cm'] & (pos >= 0)
        pos_idx = torch.where(valid_pos, pos.clamp(0, 255).long(), torch.full_like(pos, 256, dtype=torch.long))
        p_e = self.pal_pos_emb(pos_idx)
        dom_e = b['dom'].float().view(B, 1, 1).expand(B, M, 1)
        log_m = torch.log1p(b['cm'].sum(dim=-1, keepdim=True).float()).unsqueeze(-1).expand(B, M, 1) / 5.0
        bias = self.pal_exam_head(torch.cat([p_e, dom_e, log_m], dim=-1)).squeeze(-1).clamp(-3.0, 3.0)
        return bias * valid_pos.to(bias.dtype)

    def forward(self, b: dict, return_aux: bool = False):
        cm, hm = b['cm'], b['hm']
        B, M = cm.shape
        K = hm.shape[1]
        dev = cm.device

        u = unit_vec(b['u_emb'].float())
        ce = unit_vec(b['c_emb'].float()) * b['c_has'].unsqueeze(-1).float()
        he = unit_vec(b['h_emb'].float()) * b['h_has'].unsqueeze(-1).float()
        c_cat = b['c_cat'].clamp(0, N_CATS - 1)
        h_cat = b['h_cat'].clamp(0, N_CATS - 1)
        h_typ = b['h_typ'].clamp(0, N_TYP - 1)
        h_src = b['h_src'].clamp(0, N_SRC - 1)
        f_raw = b['f'].float()

        u_perp = compute_uemb_perp_features(b['u_emb'], b['h_emb'], b['h_has'], b['c_emb'], b['c_has'])
        cos_cu = (ce * u.unsqueeze(1)).sum(dim=-1, keepdim=True) * b['c_has'].unsqueeze(-1).float()
        log_m = torch.log1p(cm.sum(dim=-1, keepdim=True).float()).unsqueeze(-1).expand(B, M, 1) / 5.0
        log_h = torch.log1p(hm.sum(dim=-1, keepdim=True).float()).unsqueeze(-1).expand(B, M, 1) / 5.0
        is_u0 = b['is_user0'].float().view(B, 1, 1).expand(B, M, 1)
        guest_h = is_u0 * log_h

        core_x = torch.cat(
            [
                numeric_harmonics(f_raw, cm),
                compute_mass_flags(f_raw, cm),
                within_cat_z(f_raw, c_cat, cm),
                u_perp,
                cos_cu,
                is_u0,
                guest_h,
                log_m,
                log_h,
            ],
            dim=-1,
        )
        core_x = torch.nan_to_num(core_x, nan=0.0, posinf=0.0, neginf=0.0) * cm.unsqueeze(-1).float()
        core_xn = self.dense_norm(core_x)

        wide_x = self._assemble_wide(b)
        wide_xn = self.wide_norm(wide_x)

        ar_h = torch.arange(K, device=dev).clamp_max(MAX_HIST - 1)
        hs = (
            self.h_proj(he)
            + self.cat_emb(h_cat)
            + self.typ_emb(h_typ)
            + self.src_emb(h_src)
            + self.rec_emb(ar_h)[None]
            + self.h_miss * (~b['h_has']).unsqueeze(-1).to(he.dtype)
        )
        seq = torch.cat([self.u_proj(u).unsqueeze(1), self.hn(hs)], dim=1)
        kmask = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=dev), hm], dim=1)
        kbias = torch.zeros((B, 1, 1, 1 + K), device=dev, dtype=seq.dtype).masked_fill(~kmask[:, None, None, :], NEG)
        for blk in self.hist_blocks:
            seq = blk(seq, None, kbias)
        mem = self.mn(seq)
        self._last_u_tok = mem[:, 0] if (self.diff_head and self.training) else None

        dom_p = b['dom'].float().clamp(0.0, 1.0)
        D = ((1.0 - dom_p)[:, None] * self.dom_emb.weight[0] + dom_p[:, None] * self.dom_emb.weight[1]).unsqueeze(1)
        u_exp = u.unsqueeze(1).expand(B, M, EMB_DIM)
        c_in = (
            self.c_proj(torch.cat([ce, ce * u_exp, ce - u_exp], dim=-1))
            + self.cat_emb(c_cat)
            + self.dense_net(core_xn)
            + self.wide_net(wide_xn)
            + self.c_miss * (~b['c_has']).unsqueeze(-1).to(ce.dtype)
        )
        c = self.cn(c_in) + D

        cos_ch = torch.bmm(ce, he.transpose(1, 2))
        same_cat_ch = (c_cat.unsqueeze(2) == h_cat.unsqueeze(1)).float()
        if K > 0:
            R = min(self.retr_k, K)
            h_ok = hm & b['h_has']
            sel_sc = cos_ch.masked_fill(~h_ok[:, None, :], -2.0)
            r_val, r_idx = sel_sc.topk(R, dim=-1)
            r_ok = r_val > -1.5
            flat = (torch.arange(B, device=dev)[:, None, None] * K + r_idx).reshape(-1)
            kc = self.rkey(ce)
            kh_all = self.rkey(he).reshape(B * K, 64)
            diff = kc.unsqueeze(2) - kh_all[flat].view(B, M, R, 64)
            r_typ_sel = h_typ.reshape(-1)[flat].view(B, M, R)
            r_cat_sel = same_cat_ch.gather(-1, r_idx)
            r_logit = (
                -(diff.float().pow(2)).sum(dim=-1)
                + self.r_cos * r_val.float()
                + self.r_cat * r_cat_sel.float()
                + self.r_typ[r_typ_sel]
            )
            r_logit = torch.cat([r_logit.masked_fill(~r_ok, NEG), self.r_sink.expand(B, M, 1)], dim=-1)
            r_w = torch.softmax(r_logit, dim=-1)[..., :R]
            rec_b = torch.log2(1.0 + r_idx.float()).floor().long().clamp_max(8)
            mem_h = mem[:, 1:].reshape(B * K, self.d)[flat].view(B, M, R, self.d)
            r_out = self.rn(self.rval(mem_h) + self.rdiff(diff) + self.r_rec(rec_b))
            c = c + self.rout((r_w.unsqueeze(-1).to(r_out.dtype) * r_out).sum(dim=2))

        prior_ch_cos = torch.cat([cos_cu, cos_ch], dim=-1).unsqueeze(1)
        prior_ch_cat = F.pad(same_cat_ch, (1, 0)).unsqueeze(1)

        cos_cc = torch.bmm(ce, ce.transpose(1, 2))
        same_cat_cc = (c_cat.unsqueeze(2) == c_cat.unsqueeze(1)).float()
        df4_cc = (f_raw[..., 3].unsqueeze(2) - f_raw[..., 3].unsqueeze(1)).abs()
        dup_pair = ((cos_cc > NEAR_DUP_COS_THR) & (df4_cc <= AGE_PROX_TOL) & (same_cat_cc > 0.5)).float()
        mp = self.metric_proj(ce).view(B, M, self.n_metrics, self.metric_dim)
        mp = unit_vec(mp)
        m_cos = torch.einsum('bmnd,bknd->bnmk', mp, mp)
        cc_feats = torch.cat([cos_cc.unsqueeze(1), same_cat_cc.unsqueeze(1), dup_pair.unsqueeze(1), m_cos], dim=1)
        cbias_base = torch.zeros((B, 1, 1, M), device=dev, dtype=c.dtype).masked_fill(~cm[:, None, None, :], NEG)

        for i in range(self.n_main):
            ch_b = (
                kbias
                + self.ch_cos_w[i].view(1, -1, 1, 1) * prior_ch_cos
                + self.ch_cat_w[i].view(1, -1, 1, 1) * prior_ch_cat
            )
            if K > 0:
                t_bias = self.ch_typ_w[i][:, h_typ].permute(1, 0, 2).unsqueeze(2)
                ch_b = ch_b + F.pad(t_bias, (1, 0))
            c = self.cross_blocks[i](c, mem, ch_b)

            cc_b = cbias_base + torch.einsum('bcij,hc->bhij', cc_feats, self.cc_prior_w[i])
            c = self.set_blocks[i](c, None, cc_b)

        self._last_c = c
        c_out = (c + D).float()

        score = self.head(c_out).squeeze(-1)
        cat_r = self.cat_res_head(c_out).squeeze(-1) * cm.float()

        idx_c = c_cat
        sums = cat_r.new_zeros(B, N_CATS).scatter_add(1, idx_c, cat_r)
        cnts = cat_r.new_zeros(B, N_CATS).scatter_add(1, idx_c, cm.float()).clamp_min(1.0)
        cat_r = cat_r - (sums / cnts).gather(1, idx_c)
        score = (
            score + cat_r + self.dense_skip(core_xn.float()).squeeze(-1) + self.wide_skip(wide_xn.float()).squeeze(-1)
        )

        if not return_aux:
            return score
        order = self.ohead(c_out).squeeze(-1)
        return score, order

    def diff_aux_loss(
        self, b: dict, gen: torch.Generator | None = None, mse_w: float = 0.02, ce_w: float = 0.10
    ) -> torch.Tensor:
        """I515 training-only DreamRec diffusion head on history-encoder user token (mem[:, 0]).

        Flows gradients ONLY into the history encoder (never into candidate decoder); zero inference overhead!
        """
        if not self.diff_head or self._last_u_tok is None:
            return b['c_emb'].new_zeros(())
        u_tok = self._last_u_tok.float()
        cm = b['cm']
        pos_m = cm & b['c_has'] & (b['tgt'] > 0.5)
        has_pos = pos_m.any(dim=1)
        if not has_pos.any():
            return b['c_emb'].new_zeros(())

        dev = u_tok.device

        rand_u = torch.rand(pos_m.shape, device=dev, generator=gen)
        sel_idx = rand_u.masked_fill(~pos_m, -1.0).argmax(dim=1)
        ce = unit_vec(b['c_emb'].float())
        B = u_tok.shape[0]
        x0 = ce[torch.arange(B, device=dev), sel_idx]

        act = has_pos
        u_act = u_tok[act]
        x0_act = x0[act]
        ce_act = ce[act]
        cm_act = cm[act] & b['c_has'][act]
        sel_act = sel_idx[act]
        Na = u_act.shape[0]

        t = torch.rand((Na,), device=dev, generator=gen) * (0.5 * math.pi)
        eps = torch.randn(x0_act.shape, device=dev, generator=gen)
        x_t = torch.cos(t)[:, None] * x0_act + torch.sin(t)[:, None] * eps

        half = 32
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=dev, dtype=torch.float32) / float(half - 1))
        t_ang = t[:, None] * freqs[None, :]
        t_emb = torch.cat([torch.sin(t_ang), torch.cos(t_ang)], dim=-1)

        u_h = self.diff_u_proj(u_act)
        drop_u = torch.rand((Na, 1), device=dev, generator=gen) < 0.10
        u_h = torch.where(drop_u, self.diff_null_u.expand_as(u_h), u_h)
        h = self.diff_x_proj(x_t) + self.diff_t_proj(t_emb) + u_h
        x0_hat = F.normalize(self.diff_mlp(h), dim=-1, eps=1e-6)

        loss_mse = F.mse_loss(x0_hat, x0_act)

        logits = torch.bmm(ce_act, x0_hat.unsqueeze(-1)).squeeze(-1) / 0.10
        logits = logits.masked_fill(~cm_act, -1e9)
        loss_ce = F.cross_entropy(logits, sel_act)
        return mse_w * loss_mse + ce_w * loss_ce

    def ssl_loss(
        self, b: dict, gen: torch.Generator | None = None, rate: float = 0.15, temp: float = 0.1, max_n: int = 2048
    ) -> torch.Tensor:
        """Masked history embedding InfoNCE SSL (adapts history encoder on unlabeled val+test feeds!)."""
        hm = b['hm'] & b['h_has']
        B, K = hm.shape
        dev = hm.device
        if K == 0 or not hm.any():
            return b['c_emb'].new_zeros(())
        drop = (torch.rand((B, K), device=dev, generator=gen) < rate) & hm
        if not drop.any():
            return b['c_emb'].new_zeros(())
        u = unit_vec(b['u_emb'].float())
        he = unit_vec(b['h_emb'].float()) * b['h_has'].unsqueeze(-1).float()
        he_m = he.masked_fill(drop.unsqueeze(-1), 0.0)
        ar_h = torch.arange(K, device=dev).clamp_max(MAX_HIST - 1)
        hs = (
            self.h_proj(he_m)
            + self.cat_emb(b['h_cat'].clamp(0, N_CATS - 1))
            + self.typ_emb(b['h_typ'].clamp(0, N_TYP - 1))
            + self.src_emb(b['h_src'].clamp(0, N_SRC - 1))
            + self.rec_emb(ar_h)[None]
            + self.h_miss * ((~b['h_has']) | drop).unsqueeze(-1).to(he.dtype)
        )
        seq = torch.cat([self.u_proj(u).unsqueeze(1), self.hn(hs)], dim=1)
        kmask = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=dev), b['hm']], dim=1)
        kbias = torch.zeros((B, 1, 1, 1 + K), device=dev, dtype=seq.dtype).masked_fill(~kmask[:, None, None, :], NEG)
        for blk in self.hist_blocks:
            seq = blk(seq, None, kbias)
        pred = unit_vec(self.ssl_head(seq[:, 1:][drop]).float())
        tgt = he[drop].float()
        if pred.shape[0] > max_n:
            pred = pred[:max_n]
            tgt = tgt[:max_n]
        logits = (pred @ tgt.T) / temp
        return F.cross_entropy(logits, torch.arange(pred.shape[0], device=dev))

    def future_x2_loss(self, b: dict) -> torch.Tensor:
        """Unsupervised test-domain future-demand auxiliary loss."""
        x2 = b.get('x2')
        if x2 is None or not b['cm'].any():
            return b['c_emb'].new_zeros(())
        moda = b.get('moda')
        tgt = future_targets(x2, moda)

        bm = dict(b)
        x2_m = x2.clone()
        x2_m[..., 6:] = 0.0
        bm['x2'] = x2_m
        if moda is not None and moda.shape[-1] >= 22:
            moda_m = moda.clone()
            moda_m[..., 10:22] = 0.0
            bm['moda'] = moda_m
        v3 = b.get('v3')
        if v3 is not None and v3.shape[-1] >= 28:
            v3_m = v3.clone()
            v3_m[..., 8:28] = 0.0
            bm['v3'] = v3_m

        self.forward(bm, return_aux=False)
        if self._last_c is None:
            return b['c_emb'].new_zeros(())
        logits = self.future_x2_head(self._last_c)
        cm = b['cm']
        return F.binary_cross_entropy_with_logits(logits[cm].float(), tgt[cm].float())


def gain_list_loss(scores, targets, valid):
    """Softmax over logged candidates with target mass y/IDCG, averaged over feeds."""
    y = ((targets > 0.5) & valid).float()
    discounts = 1 / torch.log2(torch.arange(scores.size(1), device=scores.device).float() + 2)
    count = y.sum(-1).long()
    idcg = discounts.cumsum(0)[(count - 1).clamp_min(0)]
    lp = scores.float().masked_fill(~valid, -1e9).log_softmax(-1)
    return (-(y * lp).sum(-1) / idcg).sum() / (count > 0).sum().clamp_min(1)


def exact_lambdarank_loss(
    score: torch.Tensor,
    tgt: torch.Tensor,
    cm: torch.Tensor,
    max_pos: int = 6,
    feed_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact |ΔNDCG|-weighted LambdaRank pairwise logistic loss (ported from ln/model.py)."""
    s = score.float().masked_fill(~cm, -1e4)
    B, M = s.shape
    max_c = int(tgt.sum(-1).max().item()) if cm.any() else 0
    if max_c <= 0:
        return score.new_zeros(())
    P = min(max_pos, max_c)
    pv, pi = (tgt * cm.float()).topk(P, dim=-1)
    pv = pv > 0.5
    sp = s.gather(1, pi)
    with torch.no_grad():
        sd = s.detach()
        place = ((sd[:, None, :] > sd[:, :, None]) & cm[:, None, :]).sum(-1).float()
        disc = 1.0 / torch.log2(2.0 + place)
        npos = (tgt * cm.float()).sum(-1)
        k = torch.arange(M, device=s.device).float()
        idcg = ((1.0 / torch.log2(2.0 + k))[None] * (k[None] < npos[:, None]).float()).sum(-1).clamp_min(1e-6)
        wgt = ((disc.gather(1, pi)[:, :, None] - disc[:, None, :]).abs() + LAMBDA_FLOOR) / idcg[:, None, None]
        wgt = wgt * (pv[:, :, None] & cm[:, None, :] & (tgt[:, None, :] <= 0.5)).float()
    loss_f = (wgt * F.softplus(-(sp[:, :, None] - s[:, None, :]))).sum((1, 2)) / wgt.sum((1, 2)).clamp_min(1e-9)
    has = (wgt.sum((1, 2)) > 0).float()
    if feed_weight is not None:
        has = has * feed_weight.float()
    return (loss_f * has).sum() / has.sum().clamp_min(1.0)


def ncl_correlation_penalty(
    score: torch.Tensor,
    ref_score: torch.Tensor,
    cm: torch.Tensor,
    corr_floor: float = 0.82,
) -> torch.Tensor:
    """Negative Correlation Learning penalty: penalizes within-feed Pearson corr(score, ref) > corr_floor."""
    mf = cm.float()
    n = mf.sum(-1, keepdim=True).clamp_min(1.0)

    def _zm(x):
        xf = x.float() * mf
        d = (xf - xf.sum(-1, keepdim=True) / n) * mf
        return d, (d * d).sum(-1)

    a, va = _zm(score)
    b, vb = _zm(ref_score)
    valid = (va > 1e-8) & (vb > 1e-8)
    corr = (a * b).sum(-1) / (va * vb).clamp_min(1e-12).sqrt()
    pen = F.relu(corr - corr_floor).pow(2) * valid.float()
    return pen.sum() / valid.float().sum().clamp_min(1.0)
