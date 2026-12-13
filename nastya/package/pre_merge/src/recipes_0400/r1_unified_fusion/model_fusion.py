from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from recipes_0400.common.constants import (
    CEIL_TOL,
    EMB_DIM,
    AGE_PROX_TOL,
    FLOOR_TOL,
    MASS_Q,
    MASS_ZERO_IDX,
    MAX_HIST,
    N_CATS,
    N_MASS,
    N_SRC,
    N_TYP,
    NEAR_DUP_COS_THR,
)


NEG = -1e4


def unit_vec(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return (xf / (xf.pow(2).sum(dim=-1, keepdim=True) + 1e-6).sqrt()).to(x.dtype)


def compute_mass_flags(f: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """f [B, M, 5] -> [B, M, 12] mass-point flags (floor 1/Q, ceil 1-1/Q, exact 0 for f2/f5)."""
    f = f[..., :5].float()
    q = f.new_tensor(MASS_Q)
    fl = ((f - 1.0 / q).abs() < FLOOR_TOL).float()
    cl = (f > 1.0 - 1.0 / q - CEIL_TOL).float()
    zr = (f[..., list(MASS_ZERO_IDX)].abs() < 1e-6).float()
    return torch.cat([fl, cl, zr], dim=-1) * valid.unsqueeze(-1).float()


def numeric_harmonics(f: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Raw f1..f5 + within-feed z-scores + sin/cos harmonics (k=1,2,4) -> [B, M, 40]."""
    f = f[..., :5].float()
    m = valid.unsqueeze(-1).float()
    cnt = m.sum(1, keepdim=True).clamp_min(1.0)
    mu = (f * m).sum(1, keepdim=True) / cnt
    sd = (((f - mu) ** 2 * m).sum(1, keepdim=True) / cnt).sqrt().clamp_min(1e-2)
    fz = ((f - mu) / sd).clamp(-6.0, 6.0) * m
    parts = [f * m, fz]
    for freq in (1.0, 2.0, 4.0):
        ang = 2.0 * math.pi * freq * f
        parts.append(torch.sin(ang) * m)
        parts.append(torch.cos(ang) * m)
    return torch.cat(parts, dim=-1)


def within_cat_z(f: torch.Tensor, cat: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Within-(feed, category) z-score of f1..f5 + log group size & share -> [B, M, 7]."""
    B, M, C = f.shape
    w = valid.unsqueeze(-1).float()
    idx = cat.clamp(0, N_CATS - 1).unsqueeze(-1).expand(B, M, C)
    sums = f.new_zeros(B, N_CATS, C).scatter_add(1, idx, f * w)
    cnts = f.new_zeros(B, N_CATS, 1).scatter_add(1, cat.clamp(0, N_CATS - 1).unsqueeze(-1), w)
    g_cnt = cnts.gather(1, cat.clamp(0, N_CATS - 1).unsqueeze(-1)).clamp_min(1.0)
    g_mu = sums.gather(1, idx) / g_cnt
    sq = f.new_zeros(B, N_CATS, C).scatter_add(1, idx, ((f - g_mu) ** 2) * w)
    g_sd = (sq.gather(1, idx) / g_cnt).sqrt().clamp_min(1e-2)
    z = ((f - g_mu) / g_sd).clamp(-6.0, 6.0) * w
    feed_m = w.sum(1, keepdim=True).clamp_min(1.0)
    g_log = torch.log1p(g_cnt) / 4.0 * w
    g_share = (g_cnt / feed_m) * w
    return torch.cat([z, g_log, g_share], dim=-1)


class WideZeroTower(nn.Module):
    """Full-width d input tower with zero-initialized output layer (fixes width-64 bottleneck)."""

    def __init__(self, in_dim: int, d: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        nn.init.zeros_(self.net[3].weight)
        nn.init.zeros_(self.net[3].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BiasedAttention(nn.Module):
    """Multi-head attention supporting arbitrary per-head additive relational bias."""

    def __init__(self, d: int, heads: int, dropout: float = 0.0):
        super().__init__()
        assert d % heads == 0
        self.d = d
        self.heads = heads
        self.hd = d // heads
        self.dropout = dropout
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d)

    def forward(self, x: torch.Tensor, kv: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        B, N, D = x.shape
        S = kv.shape[1]
        q = self.q(x).view(B, N, self.heads, self.hd).transpose(1, 2)
        k = self.k(kv).view(B, S, self.heads, self.hd).transpose(1, 2)
        v = self.v(kv).view(B, S, self.heads, self.hd).transpose(1, 2)
        mask = attn_bias.to(q.dtype) if attn_bias is not None else None
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        return self.o(y.transpose(1, 2).contiguous().view(B, N, D))


class TransformerLayer(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float = 0.0, ffn_mult: int = 3):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.att = BiasedAttention(d, heads, dropout)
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
        k = y if kv is None else kv
        x = x + self.dp(self.att(y, k, bias))
        return x + self.dp(self.ffn(self.n2(x)))


class _UnifiedBase(nn.Module):
    """Shared embeddings, wide towers (POP, X2, CF), learned low-rank metrics, SSL head & scoring heads."""

    def __init__(
        self,
        *,
        d: int = 320,
        heads: int = 8,
        dropout: float = 0.0,
        n_metrics: int = 4,
        metric_dim: int = 32,
        pop_dim: int = 10,
        x2_dim: int = 47,
        cf_dim: int = 18,
    ):
        super().__init__()
        self.d = d
        self.heads = heads
        self.n_metrics = n_metrics
        self.metric_dim = metric_dim
        self.pop_dim = pop_dim
        self.x2_dim = x2_dim
        self.cf_dim = cf_dim

        self.u_proj = nn.Linear(EMB_DIM, d)
        self.c_emb_proj = nn.Linear(EMB_DIM, d)
        self.h_emb_proj = nn.Linear(EMB_DIM, d)
        self.c_cat = nn.Embedding(N_CATS, d)
        self.h_cat = nn.Embedding(N_CATS, d)
        self.h_typ = nn.Embedding(N_TYP, d)
        self.h_src = nn.Embedding(N_SRC, d)
        self.h_rec = nn.Embedding(MAX_HIST, d)
        self.role = nn.Parameter(torch.randn(3, d) * 0.02)
        self.no_emb_h = nn.Parameter(torch.zeros(d))
        self.no_emb_c = nn.Parameter(torch.zeros(d))
        self.dom_u = nn.Parameter(torch.zeros(d))
        self.dom_c = nn.Parameter(torch.zeros(d))

        self.guest_u = nn.Linear(3, d)

        self.base_tab_dim = 40 + N_MASS + 7 + (10 + 2 * n_metrics) + 4
        self.tab_tower = nn.Sequential(nn.Linear(self.base_tab_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))

        self.pop_tower = WideZeroTower(pop_dim, d) if pop_dim > 0 else None
        self.x2_tower = WideZeroTower(x2_dim, d) if x2_dim > 0 else None
        self.cf_tower = WideZeroTower(cf_dim, d) if cf_dim > 0 else None

        self.metric_W = nn.Parameter(torch.randn(n_metrics, EMB_DIM, metric_dim) / math.sqrt(EMB_DIM))

        self.head_norm = nn.LayerNorm(3 * d)
        self.click_mlp = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.cat_res_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.order_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.ssl_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, EMB_DIM))

    def _project_metric(self, emb: torch.Tensor, k: int) -> torch.Tensor:
        return unit_vec(torch.matmul(emb, self.metric_W[k]))

    def _build_base_tensors(self, b: dict):
        cm = b['cm']
        hm = b['hm']
        B, M = cm.shape
        L = hm.shape[1]

        u = unit_vec(b['u_emb'].float())
        ce = unit_vec(b['c_emb'].float()) * b['c_has'].unsqueeze(-1).float()
        he = unit_vec(b['h_emb'].float()) * b['h_has'].unsqueeze(-1).float()

        cos_cu = (ce * u.unsqueeze(1)).sum(-1) * cm.float()
        cos_ch = torch.bmm(ce, he.transpose(1, 2))
        h_has_m = b['h_has'] & hm
        neg_mask = ~h_has_m.unsqueeze(1)
        hmax = cos_ch.masked_fill(neg_mask, -2.0).max(-1).values
        hmax = torch.where(hmax < -1.5, torch.zeros_like(hmax), hmax) * cm.float()
        hmean = (cos_ch * h_has_m.unsqueeze(1).float()).sum(-1) / h_has_m.float().sum(1, keepdim=True).clamp_min(1.0)

        ar = torch.arange(L, device=cm.device)[None]
        h_rec8 = h_has_m & (ar < 8)
        hmax8 = cos_ch.masked_fill(~h_rec8.unsqueeze(1), -2.0).max(-1).values
        hmax8 = torch.where(hmax8 < -1.5, torch.zeros_like(hmax8), hmax8) * cm.float()

        same_ch = (b['c_cat'].unsqueeze(2) == b['h_cat'].unsqueeze(1)) & h_has_m.unsqueeze(1)
        hmax_sc = cos_ch.masked_fill(~same_ch, -2.0).max(-1).values
        hmax_sc = torch.where(hmax_sc < -1.5, torch.zeros_like(hmax_sc), hmax_sc) * cm.float()
        in_hist_cat = same_ch.any(-1).float() * cm.float()
        hist_cat_cnt = torch.log1p(same_ch.float().sum(-1)) / 4.0 * cm.float()

        cos_cc = torch.bmm(ce, ce.transpose(1, 2))
        eye = torch.eye(M, dtype=torch.bool, device=cm.device)[None]
        candidate_pair_ok = cm.unsqueeze(2) & cm.unsqueeze(1) & ~eye
        c_dupmax = cos_cc.masked_fill(~candidate_pair_ok, -2.0).max(-1).values
        c_dupmax = torch.where(c_dupmax < -1.5, torch.zeros_like(c_dupmax), c_dupmax) * cm.float()
        c_mean_sim = (cos_cc * candidate_pair_ok.float()).sum(-1) / candidate_pair_ok.float().sum(-1).clamp_min(1.0)
        f4 = b['f'][..., 3].float()
        near_dup_pair = (
            candidate_pair_ok
            & (cos_cc > NEAR_DUP_COS_THR)
            & ((f4.unsqueeze(2) - f4.unsqueeze(1)).abs() <= AGE_PROX_TOL)
        )
        dup_log_deg = torch.log1p(near_dup_pair.float().sum(-1)) / 3.0 * cm.float()

        sim_list = [cos_cu, hmax, hmean, hmax8, hmax_sc, in_hist_cat, hist_cat_cnt, c_dupmax, c_mean_sim, dup_log_deg]
        metric_ch, metric_cc = [], []
        for k in range(self.n_metrics):
            pc = self._project_metric(ce, k)
            ph = self._project_metric(he, k)
            mch = torch.bmm(pc, ph.transpose(1, 2))
            mcc = torch.bmm(pc, pc.transpose(1, 2))
            metric_ch.append(mch)
            metric_cc.append(mcc)
            mx = mch.masked_fill(neg_mask, -2.0).max(-1).values
            mx = torch.where(mx < -1.5, torch.zeros_like(mx), mx) * cm.float()
            mn = (mch * h_has_m.unsqueeze(1).float()).sum(-1) / h_has_m.float().sum(1, keepdim=True).clamp_min(1.0)
            sim_list.extend([mx, mn])
        sim_feat = torch.stack(sim_list, dim=-1)

        is_u0 = b['is_user0'].float()
        h_len = hm.float().sum(1)
        log_h = torch.log1p(h_len) / 6.0
        guest_vec = torch.stack([is_u0, log_h, is_u0 * log_h], dim=-1)
        log_m = torch.log1p(cm.float().sum(1, keepdim=True)) / 5.0
        feed_ctx = (
            torch.stack(
                [
                    log_m.expand(B, M),
                    (~b['c_has']).float(),
                    is_u0[:, None].expand(B, M),
                    (is_u0 * log_h)[:, None].expand(B, M),
                ],
                dim=-1,
            )
            * cm.unsqueeze(-1).float()
        )

        tab = torch.cat(
            [
                numeric_harmonics(b['f'], cm),
                compute_mass_flags(b['f'], cm),
                within_cat_z(b['f'], b['c_cat'], cm),
                sim_feat,
                feed_ctx,
            ],
            dim=-1,
        )

        xf = self.tab_tower(tab)
        if self.pop_tower is not None and 'pop' in b and b['pop'] is not None:
            xf = xf + self.pop_tower(b['pop'].float()) * cm.unsqueeze(-1).float()
        if self.x2_tower is not None and 'x2' in b and b['x2'] is not None:
            xf = xf + self.x2_tower(b['x2'].float()) * cm.unsqueeze(-1).float()
        if self.cf_tower is not None and 'cf' in b and b['cf'] is not None:
            xf = xf + self.cf_tower(b['cf'].float()) * cm.unsqueeze(-1).float()

        dom = b['dom'].float().clamp(0.0, 1.0)
        xf = xf + dom[:, None, None] * self.dom_c * cm.unsqueeze(-1).float()

        tu = self.u_proj(u) + self.guest_u(guest_vec) + dom[:, None] * self.dom_u + self.role[0]
        rec_idx = torch.arange(L, device=cm.device).clamp_max(MAX_HIST - 1)
        th = (
            self.h_emb_proj(he)
            + self.no_emb_h * (~b['h_has']).unsqueeze(-1).float()
            + self.h_cat(b['h_cat'].clamp(0, N_CATS - 1))
            + self.h_typ(b['h_typ'].clamp(0, N_TYP - 1))
            + self.h_src(b['h_src'].clamp(0, N_SRC - 1))
            + self.h_rec(rec_idx)[None]
            + self.role[1]
        ) * hm.unsqueeze(-1).float()

        tc = (
            self.c_emb_proj(ce)
            + self.no_emb_c * (~b['c_has']).unsqueeze(-1).float()
            + self.c_cat(b['c_cat'].clamp(0, N_CATS - 1))
            + xf
            + self.role[2]
        ) * cm.unsqueeze(-1).float()

        return {
            'u': u,
            'ce': ce,
            'he': he,
            'tu': tu,
            'th': th,
            'tc': tc,
            'xf': xf,
            'cos_ch': cos_ch,
            'cos_cc': cos_cc,
            'near_dup_pair': near_dup_pair.float(),
            'metric_ch': metric_ch,
            'metric_cc': metric_cc,
            'guest_vec': guest_vec,
            'dom': dom,
        }

    def _score_from_cand(self, y: torch.Tensor, xf: torch.Tensor, b: dict, return_aux: bool = False):
        cm = b['cm']
        w = cm.unsqueeze(-1).float()
        y_m = y.float() * w
        feed_mu = y_m.sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1.0)
        h_in = self.head_norm(torch.cat([y_m, y_m - feed_mu, xf.float() * w], dim=-1))
        score = self.click_mlp(h_in).squeeze(-1)

        cat = b['c_cat'].clamp(0, N_CATS - 1)
        idx = cat.unsqueeze(-1).expand_as(y_m)
        cat_sums = y_m.new_zeros(y_m.shape[0], N_CATS, self.d).scatter_add(1, idx, y_m)
        cat_cnts = y_m.new_zeros(y_m.shape[0], N_CATS, 1).scatter_add(1, cat.unsqueeze(-1), w)
        cat_res = y_m - cat_sums.gather(1, idx) / cat_cnts.gather(1, cat.unsqueeze(-1)).clamp_min(1.0)
        score = score + self.cat_res_head(cat_res).squeeze(-1)
        score = score.masked_fill(~cm, NEG)

        if return_aux:
            order = self.order_head(y_m).squeeze(-1).masked_fill(~cm, NEG)
            return score, order
        return score


class FusionXDec(_UnifiedBase):
    """Carrier A: Unified Cross-Decoder Transformer (d=320/384, enc=2..3, dec=4, cbias=2)."""

    def __init__(
        self,
        *,
        d: int = 320,
        heads: int = 8,
        enc_layers: int = 2,
        dec_layers: int = 4,
        dropout: float = 0.0,
        n_metrics: int = 4,
        metric_dim: int = 32,
        pop_dim: int = 10,
        x2_dim: int = 47,
        cf_dim: int = 18,
    ):
        super().__init__(
            d=d,
            heads=heads,
            dropout=dropout,
            n_metrics=n_metrics,
            metric_dim=metric_dim,
            pop_dim=pop_dim,
            x2_dim=x2_dim,
            cf_dim=cf_dim,
        )
        self.enc_norm_in = nn.LayerNorm(d)
        self.cand_norm_in = nn.LayerNorm(d)
        self.enc_blocks = nn.ModuleList([TransformerLayer(d, heads, dropout) for _ in range(enc_layers)])
        self.enc_norm_out = nn.LayerNorm(d)

        self.cross_blocks = nn.ModuleList([TransformerLayer(d, heads, dropout) for _ in range(dec_layers)])
        self.candidate_interaction_blocks = nn.ModuleList(
            [TransformerLayer(d, heads, dropout) for _ in range(dec_layers)]
        )
        self.out_norm = nn.LayerNorm(d)

        self.cross_rel_proj = nn.Linear(2 + n_metrics, dec_layers * heads)
        self.candidate_relation_proj = nn.Linear(3 + n_metrics, dec_layers * heads)

    def encode_history(self, tu: torch.Tensor, th: torch.Tensor, hm: torch.Tensor) -> torch.Tensor:
        mem = self.enc_norm_in(torch.cat([tu.unsqueeze(1), th], dim=1))
        valid_mem = F.pad(hm, (1, 0), value=True)
        bias = torch.zeros((mem.shape[0], 1, 1, mem.shape[1]), device=mem.device, dtype=mem.dtype)
        bias = bias.masked_fill(~valid_mem[:, None, None, :], NEG)
        for blk in self.enc_blocks:
            mem = blk(mem, None, bias)
        return self.enc_norm_out(mem)

    def forward(self, b: dict, return_aux: bool = False):
        cm, hm = b['cm'], b['hm']
        B, M = cm.shape
        L = hm.shape[1]
        base = self._build_base_tensors(b)
        mem = self.encode_history(base['tu'], base['th'], hm)
        x = self.cand_norm_in(base['tc'])

        same_ch = (b['c_cat'].unsqueeze(2) == b['h_cat'].unsqueeze(1)).float() * hm.unsqueeze(1).float()
        ch_rel = torch.stack([base['cos_ch'], same_ch] + base['metric_ch'], dim=-1)
        ch_b = self.cross_rel_proj(ch_rel).view(B, M, L, len(self.cross_blocks), self.heads)
        ch_b = ch_b.permute(3, 0, 4, 1, 2)
        u_zero = torch.zeros((len(self.cross_blocks), B, self.heads, M, 1), device=x.device, dtype=ch_b.dtype)
        cross_bias_all = torch.cat([u_zero, ch_b], dim=-1)
        valid_mem = F.pad(hm, (1, 0), value=True)
        cross_bias_all = cross_bias_all.masked_fill(~valid_mem[None, :, None, None, :], NEG)

        same_cc = (b['c_cat'].unsqueeze(2) == b['c_cat'].unsqueeze(1)).float() * cm.unsqueeze(1).float()
        cc_rel = torch.stack([base['cos_cc'], same_cc, base['near_dup_pair']] + base['metric_cc'], dim=-1)
        candidate_relation_biasias_all = self.candidate_relation_proj(cc_rel).view(
            B, M, M, len(self.candidate_interaction_blocks), self.heads
        )
        candidate_relation_biasias_all = candidate_relation_biasias_all.permute(3, 0, 4, 1, 2)
        candidate_relation_biasias_all = candidate_relation_biasias_all.masked_fill(~cm[None, :, None, None, :], NEG)

        for i in range(len(self.cross_blocks)):
            x = self.cross_blocks[i](x, mem, cross_bias_all[i])
            x = self.candidate_interaction_blocks[i](x, None, candidate_relation_biasias_all[i])

        y = self.out_norm(x)
        return self._score_from_cand(y, base['xf'], b, return_aux=return_aux)

    def ssl_loss(
        self, b: dict, gen: torch.Generator | None = None, rate: float = 0.15, temp: float = 0.1, max_n: int = 2048
    ):
        """Masked-history InfoNCE SSL (works identically on train AND unlabeled val/test histories!)."""
        hv = b['h_has'] & b['hm']
        draw = torch.rand(hv.shape, device=hv.device, generator=gen)
        mask = (draw < rate) & hv
        n = int(mask.sum())
        if n < 2:
            return None
        emb = unit_vec(b['h_emb'].float())
        target = emb[mask]
        hv_keep = b['h_has'] & ~mask
        he = emb * hv_keep.unsqueeze(-1).float()

        u = unit_vec(b['u_emb'].float())
        is_u0 = b['is_user0'].float()
        log_h = torch.log1p(b['hm'].float().sum(1)) / 6.0
        guest_vec = torch.stack([is_u0, log_h, is_u0 * log_h], dim=-1)
        dom = b['dom'].float().clamp(0.0, 1.0)
        tu = self.u_proj(u) + self.guest_u(guest_vec) + dom[:, None] * self.dom_u + self.role[0]

        L = b['hm'].shape[1]
        rec_idx = torch.arange(L, device=hv.device).clamp_max(MAX_HIST - 1)
        th = (
            self.h_emb_proj(he)
            + self.no_emb_h * (~hv_keep).unsqueeze(-1).float()
            + self.h_cat(b['h_cat'].clamp(0, N_CATS - 1))
            + self.h_typ(b['h_typ'].clamp(0, N_TYP - 1))
            + self.h_src(b['h_src'].clamp(0, N_SRC - 1))
            + self.h_rec(rec_idx)[None]
            + self.role[1]
        ) * b['hm'].unsqueeze(-1).float()

        mem = self.encode_history(tu, th, b['hm'])
        h_out = mem[:, 1:][mask]
        if n > max_n:
            keep = torch.argsort(draw[mask])[:max_n]
            h_out, target = h_out[keep], target[keep]
        pred = unit_vec(self.ssl_head(h_out).float())
        logits = (pred @ target.T) / float(temp)
        return F.cross_entropy(logits, torch.arange(len(pred), device=pred.device))


class FusionJoint(_UnifiedBase):
    """Carrier B: Unified Joint Transformer ([user | history | candidates]) UNBLOCKED for POP+X2+CF."""

    def __init__(
        self,
        *,
        d: int = 256,
        heads: int = 8,
        layers: int = 6,
        dropout: float = 0.0,
        n_metrics: int = 4,
        metric_dim: int = 32,
        pop_dim: int = 10,
        x2_dim: int = 47,
        cf_dim: int = 18,
    ):
        super().__init__(
            d=d,
            heads=heads,
            dropout=dropout,
            n_metrics=n_metrics,
            metric_dim=metric_dim,
            pop_dim=pop_dim,
            x2_dim=x2_dim,
            cf_dim=cf_dim,
        )
        self.in_norm = nn.LayerNorm(d)
        self.blocks = nn.ModuleList([TransformerLayer(d, heads, dropout) for _ in range(layers)])
        self.out_norm = nn.LayerNorm(d)

        self.type_pair_w = nn.Parameter(torch.zeros(layers, 9, heads, 3 + n_metrics))
        self.type_pair_w.data[..., 0] = 2.0
        self.type_pair_b = nn.Parameter(torch.zeros(layers, 9, heads))

    def _joint_bias(self, b: dict, u: torch.Tensor, he: torch.Tensor, ce: torch.Tensor) -> torch.Tensor:
        cm, hm = b['cm'], b['hm']
        B, L = hm.shape
        M = cm.shape[1]
        N = 1 + L + M
        all_emb = torch.cat([u.unsqueeze(1), he, ce], dim=1)
        cos_all = torch.bmm(all_emb, all_emb.transpose(1, 2))
        no_cat = torch.full((B, 1), -1, dtype=torch.long, device=cm.device)
        cats = torch.cat(
            [
                no_cat,
                b['h_cat'].long().masked_fill(~hm, -1),
                b['c_cat'].long().masked_fill(~cm, -1),
            ],
            dim=1,
        )
        same = ((cats.unsqueeze(2) == cats.unsqueeze(1)) & (cats.unsqueeze(2) >= 0)).float()
        chans = [cos_all, same, cos_all * same]
        for k in range(self.n_metrics):
            p = self._project_metric(all_emb, k)
            chans.append(torch.bmm(p, p.transpose(1, 2)))
        rel = torch.stack(chans, dim=-1)

        tt = torch.cat(
            [
                torch.zeros(1, dtype=torch.long, device=cm.device),
                torch.ones(L, dtype=torch.long, device=cm.device),
                torch.full((M,), 2, dtype=torch.long, device=cm.device),
            ]
        )
        pair_id = tt[:, None] * 3 + tt[None, :]

        bounds = [0, 1, 1 + L, N]
        n_layers = len(self.blocks)
        w_flat = self.type_pair_w.transpose(0, 1).reshape(9, n_layers * self.heads, 3 + self.n_metrics).to(rel.dtype)
        b_flat = self.type_pair_b.transpose(0, 1).reshape(9, n_layers * self.heads).to(rel.dtype)
        rows = []
        for a in range(3):
            r0, r1 = bounds[a], bounds[a + 1]
            cols = []
            for c in range(3):
                c0, c1 = bounds[c], bounds[c + 1]
                cols.append(F.linear(rel[:, r0:r1, c0:c1], w_flat[a * 3 + c], b_flat[a * 3 + c]))
            rows.append(torch.cat(cols, dim=2))
        biases = torch.cat(rows, dim=1)
        keys = torch.cat([cm.new_ones(B, 1), hm, cm], dim=1)
        biases = biases.view(B, N, N, n_layers, self.heads).permute(3, 0, 4, 1, 2)
        return biases.masked_fill(~keys[None, :, None, None, :], NEG)

    def forward(self, b: dict, return_aux: bool = False):
        cm, hm = b['cm'], b['hm']
        L = hm.shape[1]
        base = self._build_base_tensors(b)
        z = self.in_norm(torch.cat([base['tu'].unsqueeze(1), base['th'], base['tc']], dim=1))
        biases = self._joint_bias(b, base['u'], base['he'], base['ce'])
        for i, blk in enumerate(self.blocks):
            z = blk(z, None, biases[i])
        y = self.out_norm(z[:, 1 + L :])
        return self._score_from_cand(y, base['xf'], b, return_aux=return_aux)

    def ssl_loss(
        self, b: dict, gen: torch.Generator | None = None, rate: float = 0.15, temp: float = 0.1, max_n: int = 2048
    ):
        """Masked-history InfoNCE SSL through the first 2 joint layers (history + user only)."""
        hv = b['h_has'] & b['hm']
        draw = torch.rand(hv.shape, device=hv.device, generator=gen)
        mask = (draw < rate) & hv
        n = int(mask.sum())
        if n < 2:
            return None
        emb = unit_vec(b['h_emb'].float())
        target = emb[mask]
        hv_keep = b['h_has'] & ~mask
        he = emb * hv_keep.unsqueeze(-1).float()
        u = unit_vec(b['u_emb'].float())
        is_u0 = b['is_user0'].float()
        log_h = torch.log1p(b['hm'].float().sum(1)) / 6.0
        guest_vec = torch.stack([is_u0, log_h, is_u0 * log_h], dim=-1)
        dom = b['dom'].float().clamp(0.0, 1.0)
        tu = self.u_proj(u) + self.guest_u(guest_vec) + dom[:, None] * self.dom_u + self.role[0]
        L = b['hm'].shape[1]
        rec_idx = torch.arange(L, device=hv.device).clamp_max(MAX_HIST - 1)
        th = (
            self.h_emb_proj(he)
            + self.no_emb_h * (~hv_keep).unsqueeze(-1).float()
            + self.h_cat(b['h_cat'].clamp(0, N_CATS - 1))
            + self.h_typ(b['h_typ'].clamp(0, N_TYP - 1))
            + self.h_src(b['h_src'].clamp(0, N_SRC - 1))
            + self.h_rec(rec_idx)[None]
            + self.role[1]
        ) * b['hm'].unsqueeze(-1).float()
        mem = self.in_norm(torch.cat([tu.unsqueeze(1), th], dim=1))
        valid_mem = F.pad(b['hm'], (1, 0), value=True)
        bias = torch.zeros((mem.shape[0], 1, 1, mem.shape[1]), device=mem.device, dtype=mem.dtype)
        bias = bias.masked_fill(~valid_mem[:, None, None, :], NEG)
        for blk in self.blocks[:2]:
            mem = blk(mem, None, bias)
        mem = self.out_norm(mem)
        h_out = mem[:, 1:][mask]
        if n > max_n:
            keep = torch.argsort(draw[mask])[:max_n]
            h_out, target = h_out[keep], target[keep]
        pred = unit_vec(self.ssl_head(h_out).float())
        logits = (pred @ target.T) / float(temp)
        return F.cross_entropy(logits, torch.arange(len(pred), device=pred.device))
