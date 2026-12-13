from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from avito_ranker_v2.model import N_LEN, len_bucket, sim_features, unit

NEG = -1e4
N_SIM = 16
N_SIM_S = 11
N_FZ = 5
DEFAULTS = {
    'd': 256,
    'heads': 8,
    'layers': 4,
    'dropout': 0.1,
    'lmax': 128,
    'metrics': 0,
    'nearest': 0,
    'cos_bias': True,
    'metric_bias': False,
    'aux': True,
}


REC_COL = 10
TIE_EPS = 1e-4


def stable_recency(S: torch.Tensor, hv: torch.Tensor) -> torch.Tensor:
    """recency of the best match, log1p(index) / log 257, where index = the NEWEST event whose cosine is within TIE_EPS of the best.
    Replaces the argmax column of v2's sim_features: a third of history events repeat an item (I220), their cosines are equal up to
    float noise, and that noise depends on the batch shape (torch 2.6 CPU: the argmax jumped between repeats, a feed scored alone
    and inside a batch differed by up to 0.002). S [B,M,L], hv [B,1,L]."""
    Sm = torch.where(hv, S, torch.full_like(S, -1.0))
    mx = Sm.amax(-1, keepdim=True)
    L = S.shape[-1]
    idx = torch.arange(L, device=S.device).view(1, 1, L).expand_as(Sm)
    am = torch.where(Sm >= mx - TIE_EPS, idx, torch.full_like(idx, L)).amin(-1)
    return torch.log1p(am.float()) / math.log(257.0)


def sim_block(S: torch.Tensor, hv: torch.Tensor, same: torch.Tensor, typ1: torch.Tensor, n: int = 16) -> torch.Tensor:
    """the first n columns of v2's sim_features with the recency column made tie-stable (stable_recency)"""
    sf = sim_features(S, hv, same, typ1)
    return torch.cat([sf[..., :REC_COL], stable_recency(S, hv).unsqueeze(-1), sf[..., REC_COL + 1 : n]], -1)


def masked_z(v: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """within-feed z-score of v [B,M,C] over the valid slots [B,M]; 0 on padding and for a constant column"""
    w = valid.unsqueeze(-1).to(v.dtype)
    n = w.sum(1, keepdim=True).clamp_min(1)
    mu = (v * w).sum(1, keepdim=True) / n
    sd = (((v - mu) ** 2) * w).sum(1, keepdim=True).div(n).sqrt()
    return torch.where(sd > 1e-6, (v - mu) / sd.clamp_min(1e-6), torch.zeros_like(v)) * w


def context_z(values, valid, floor):
    """Candidate-relative features with a variance floor before sqrt for stable gradients."""
    mask = valid.unsqueeze(-1)
    size = mask.sum(1, keepdim=True).clamp_min(1)
    offset = values - values.masked_fill(~mask, 0.0).sum(1, keepdim=True) / size
    offset = offset.masked_fill(~mask, 0.0)
    scale = (offset.square().sum(1, keepdim=True) / size).clamp_min(floor**2).sqrt()
    return (offset / scale).clamp(-8, 8)


def projected_context(sim, cand, user, history, visible):
    """Geometry of the user's history and the competing items in one learned metric."""
    length = history.sum(-1).clamp_min(1)
    recency = torch.arange(sim.shape[-1], device=sim.device, dtype=sim.dtype)
    weights = (-recency / 12).exp() * history
    history_mean = (sim * history).sum(-1) / length
    recent_mean = (sim * weights).sum(-1) / weights.sum(-1).clamp_min(1e-6)
    support = ((4 * (sim - 0.5)).sigmoid() * history).sum(-1).log1p() / 4
    user_affinity = (cand * user[:, None]).sum(-1)
    peers = visible[:, None, :] & ~torch.eye(cand.shape[1], dtype=torch.bool, device=cand.device)
    affinity = cand.bmm(cand.transpose(1, 2))
    candidate_affinity_mean = affinity.masked_fill(~peers, 0.0).sum(-1) / peers.sum(-1).clamp_min(1)
    candidate_affinity_peak = torch.where(peers.any(-1), affinity.masked_fill(~peers, -2.0).amax(-1), 0.0)
    result = torch.stack(
        [history_mean, recent_mean, support, user_affinity, candidate_affinity_mean, candidate_affinity_peak], dim=-1
    )
    return result.masked_fill(~visible.unsqueeze(-1), 0.0)


class Block(nn.Module):
    """pre-norm transformer block: LayerNorm -> multi-head self-attention (additive logit bias, key padding) -> LayerNorm -> FFN 4d GELU"""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.h, self.p = heads, dropout
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, ff_gain: torch.Tensor | None = None) -> torch.Tensor:
        """x [B,N,d]; mask [B,H,N,N] additive (padding keys already at NEG); ff_gain [B,1,4d] multiplies the FFN hidden layer
        (S9 hyper_blocks, I530; None = the plain block, bit for bit)"""
        B, N, d = x.shape
        dh = d // self.h
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.h, dh).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask.to(q.dtype), dropout_p=self.p if self.training else 0.0
        )
        x = x + self.drop(self.o(y.transpose(1, 2).reshape(B, N, d)))
        if ff_gain is None:
            return x + self.drop(self.ff(self.n2(x)))
        hid = self.ff[1](self.ff[0](self.n2(x)))
        return x + self.drop(self.ff[2](hid * ff_gain.to(hid.dtype)))


class Nearest(nn.Module):
    """attention of every candidate over its k nearest history events (by a cosine S [B,M,L]); logits = q.k / sqrt(dh) + scale_h x cos"""

    def __init__(self, d: int, k: int, heads: int = 4):
        super().__init__()
        self.k, self.h = k, heads
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.scale = nn.Parameter(torch.full((heads,), 4.0))
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)

    def forward(self, xc: torch.Tensor, ht: torch.Tensor, S: torch.Tensor, hv: torch.Tensor) -> torch.Tensor:
        """xc [B,M,d] candidate tokens, ht [B,L,d] history tokens, S [B,M,L] cosine, hv [B,L] events with a content vector"""
        B, M, d = xc.shape
        L = ht.shape[1]
        dh = d // self.h
        if L == 0:
            return torch.zeros_like(xc)
        k = min(self.k, L)
        Sm = S.float().masked_fill(~hv.unsqueeze(1), -2.0)

        rank_key = torch.round(Sm / TIE_EPS) - torch.arange(L, device=S.device).float() / (2 * L)
        idx = rank_key.topk(k, dim=-1).indices
        top = Sm.gather(-1, idx)
        ok = top > -1.5

        g = ht[torch.arange(B, device=ht.device)[:, None, None], idx]
        q = self.q(xc).view(B, M, self.h, dh)
        kk, vv = self.kv(g).view(B, M, k, 2, self.h, dh).unbind(3)
        logit = torch.einsum('bmhd,bmkhd->bmhk', q, kk) / math.sqrt(dh) + self.scale.view(1, 1, -1, 1) * top.unsqueeze(
            2
        ).to(q.dtype)
        logit = logit.masked_fill(~ok.unsqueeze(2), NEG)
        p = torch.softmax(logit.float(), -1).to(vv.dtype) * ok.unsqueeze(2).any(-1, keepdim=True)
        y = torch.einsum('bmhk,bmkhd->bmhd', p, vv).reshape(B, M, d)
        return self.o(y)


class SFR(nn.Module):
    def __init__(
        self,
        n_x: int,
        d: int = 256,
        heads: int = 8,
        layers: int = 4,
        dropout: float = 0.1,
        lmax: int = 128,
        metrics: int = 0,
        nearest: int = 0,
        cos_bias: bool = True,
        metric_bias: bool = False,
        aux: bool = True,
    ):
        super().__init__()
        if metric_bias and metrics < 1:
            raise ValueError('metric_bias needs at least one learned metric (metrics >= 1)')
        self.cfg = {
            'n_x': n_x,
            'd': d,
            'heads': heads,
            'layers': layers,
            'dropout': dropout,
            'lmax': lmax,
            'metrics': metrics,
            'nearest': nearest,
            'cos_bias': cos_bias,
            'metric_bias': metric_bias,
            'aux': aux,
        }
        self.d, self.heads, self.n_layers = d, heads, layers
        self.cat = nn.Embedding(64, d)
        self.typ = nn.Embedding(16, d)
        self.src = nn.Embedding(32, d)
        self.rec = nn.Embedding(lmax, d)
        self.e_in = nn.Linear(128, d)
        self.u_in = nn.Linear(128, d)
        self.len_tok = nn.Embedding(N_LEN, d)
        self.no_emb = nn.Parameter(torch.zeros(d))
        self.role = nn.Parameter(torch.randn(3, d) * 0.02)
        for e in (self.cat, self.typ, self.src, self.rec, self.len_tok):
            nn.init.normal_(e.weight, std=0.02)
        self.metric = nn.Parameter(torch.eye(128).repeat(metrics, 1, 1)) if metrics else None
        self.n_feat = n_x + N_FZ + 2 + N_SIM + N_SIM_S * metrics

        self.f_mlp = nn.Sequential(nn.Linear(self.n_feat, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.near = Nearest(d, nearest) if nearest else None
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(layers)])
        self.out_norm = nn.LayerNorm(d)
        cs = torch.zeros(layers, heads)
        if cos_bias:
            cs[:, : heads // 2] = 8.0
        self.cos_scale = nn.Parameter(cs, requires_grad=cos_bias)
        self.met_scale = nn.Parameter(torch.zeros(layers, heads), requires_grad=metric_bias)
        din = 3 * d
        self.h_norm = nn.LayerNorm(din)
        self.mlp = nn.Sequential(nn.Linear(din, 512), nn.GELU(), nn.Dropout(dropout), nn.Linear(512, 256), nn.GELU())
        self.score = nn.Linear(256, 1)
        self.aux_out = nn.Linear(256, 1) if aux else None
        self.pos = nn.Embedding(300, 1)
        nn.init.zeros_(self.pos.weight)
        for blk in self.blocks:
            nn.init.normal_(blk.o.weight, std=0.02 / math.sqrt(2 * layers))
            nn.init.zeros_(blk.o.bias)
            nn.init.normal_(blk.ff[2].weight, std=0.02 / math.sqrt(2 * layers))
            nn.init.zeros_(blk.ff[2].bias)

    @classmethod
    def from_cfg(cls, cfg: dict) -> 'SFR':
        return cls(
            **{
                k: cfg[k]
                for k in (
                    'n_x',
                    'd',
                    'heads',
                    'layers',
                    'dropout',
                    'lmax',
                    'metrics',
                    'nearest',
                    'cos_bias',
                    'metric_bias',
                    'aux',
                )
                if k in cfg
            }
        )

    def project(self, e: torch.Tensor, k: int) -> torch.Tensor:
        """unit vectors of e [...,128] in learned metric k (zero vectors stay zero)"""
        return unit(e @ self.metric[k]) * (e.abs().sum(-1, keepdim=True) > 0)

    def features(self, b: dict, *, cross_relations: bool = False, calibrated: bool = False):
        """-> (candidate feature vector [B,M,n_feat] float32, ce, he, S_near [B,M,L] for the nearest attention, hv)"""
        cv, hv = b['c_valid'], b['h_valid']
        ce = unit(b['c_emb'].float()) * b['c_has'].unsqueeze(-1)
        he = unit(b['h_emb'].float()) * hv.unsqueeze(-1)
        S = torch.einsum('bmd,bld->bml', ce, he)
        same = b['c_cat'].unsqueeze(-1) == b['h_cat'].unsqueeze(1)
        typ1 = (b['h_typ'] == 1).unsqueeze(1)
        hv1 = hv.unsqueeze(1)
        xc = b['xc'].float()
        if calibrated:
            scaled = torch.cat([2 * xc[..., :N_FZ] - 1, xc[..., N_FZ:] / 3], dim=-1)
            parts = [scaled, context_z(scaled[..., :N_FZ], cv, 0.10), context_z(scaled[..., N_FZ:], cv, 0.04)]
        else:
            parts = [xc, masked_z(xc[..., :N_FZ], cv)]
        u = unit(b['u'].float())
        parts.append((ce * u.unsqueeze(1)).sum(-1, keepdim=True))
        nh = b.get('h_any', hv).sum(-1).float()
        parts.append((torch.log1p(nh) / math.log(257.0)).view(-1, 1, 1).expand(cv.shape[0], cv.shape[1], 1))
        parts.append(sim_block(S, hv1, same, typ1))
        S_near = S
        relations = [S] if cross_relations else None
        if self.metric is not None:
            for k in range(self.metric.shape[0]):
                cand = self.project(ce, k)
                Sk = torch.einsum('bmd,bld->bml', cand, self.project(he, k))
                parts.append(sim_block(Sk, hv1, same, typ1, N_SIM_S))
                if calibrated:
                    ctx = projected_context(Sk, cand, self.project(u, k), hv1, cv & b['c_has'])
                    parts.extend([ctx, context_z(ctx, cv & b['c_has'], 0.04)])
                if k == 0:
                    S_near = Sk
                elif relations is not None:
                    relations.append(Sk)
        x = torch.cat(parts, -1) * cv.unsqueeze(-1)
        if relations is not None:
            same = (same & b.get('h_any', hv).unsqueeze(1)).float()
            relation = torch.stack([same, S * same, *relations], dim=-1)

            return x, ce, he, S_near, hv, F.pad(relation, (0, 0, 1, 0))
        return x, ce, he, S_near, hv

    def tokens(self, b, fx, ce, he, u, S_near, xf_add=None, user_add=None, rec=None):
        """E11 hooks (domain.DataCond; None = the old arithmetic): xf_add [B,M,d] joins the candidates' feature token, user_add
        [B,d] the user token, rec [B,L,d] replaces the recency table of the history slots (recovered events)"""
        cv, hv = b['c_valid'], b['h_valid']
        ha = b.get('h_any', hv)
        L = hv.shape[1]
        xf = self.f_mlp(fx)
        if xf_add is not None:
            xf = xf + xf_add.to(xf.dtype)
        tu = self.u_in(u) + self.len_tok(len_bucket(ha.sum(-1))) + self.role[0]
        if user_add is not None:
            tu = tu + user_add.to(tu.dtype)
        th = (
            self.e_in(he)
            + self.no_emb * (~hv).unsqueeze(-1)
            + self.cat(b['h_cat'])
            + self.typ(b['h_typ'])
            + self.src(b['h_src'])
            + (self.rec.weight[:L].unsqueeze(0) if rec is None else rec)
            + self.role[1]
        )
        tc = self.e_in(ce) + self.no_emb * (~b['c_has']).unsqueeze(-1) + self.cat(b['c_cat']) + xf + self.role[2]
        if self.near is not None:
            tc = tc + self.near(tc, th, S_near, hv)
        return torch.cat([tu.unsqueeze(1), th], 1), tc, xf

    def rank_heads(self, b, hid, use_pos, return_aux, aux_hid=None):
        cv = b['c_valid']
        s = self.score(hid).squeeze(-1)
        if use_pos:
            s = s + self.pos(b['pos']).squeeze(-1)
        s = s.masked_fill(~cv, NEG)
        if return_aux:
            a = (
                self.aux_out(hid if aux_hid is None else aux_hid).squeeze(-1).masked_fill(~cv, NEG)
                if self.aux_out is not None
                else None
            )
            return s, a
        return s

    def forward(self, b: dict, use_pos: bool = False, return_aux: bool = False):
        """[B,M] scores (padding -1e4); return_aux -> (score, production-order score)"""
        cv, hv = b['c_valid'], b['h_valid']
        ha = b.get('h_any', hv)
        B, L = cv.shape[0], hv.shape[1]
        with torch.autocast(device_type=cv.device.type, enabled=False):
            fx, ce, he, S_near, _ = self.features(b)
            u = unit(b['u'].float())
            E = torch.cat([u.unsqueeze(1), he, ce], 1)
            G = [torch.einsum('bid,bjd->bij', E, E)] if self.cfg['cos_bias'] else []
            if self.cfg['metric_bias']:
                P = self.project(E, 0)
                G.append(torch.einsum('bid,bjd->bij', P, P))
        mem, tc, xf = self.tokens(b, fx, ce, he, u, S_near)
        x = torch.cat([mem, tc], 1)
        valid = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=cv.device), ha, cv], 1)
        keymask = torch.zeros(valid.shape, device=cv.device).masked_fill(~valid, NEG).view(B, 1, 1, -1)
        Gs = torch.stack(G) if G else None
        for i, blk in enumerate(self.blocks):
            if Gs is not None:
                sc = [self.cos_scale[i]] if self.cfg['cos_bias'] else []
                if self.cfg['metric_bias']:
                    sc.append(self.met_scale[i])
                bias = torch.einsum('gh,gbij->bhij', torch.stack(sc), Gs)
                mask = bias.masked_fill(~valid.view(B, 1, 1, -1), NEG)
            else:
                mask = keymask.expand(B, self.heads, x.shape[1], x.shape[1])
            x = blk(x, mask)
        y = self.out_norm(x[:, 1 + L :])
        mean = (y * cv.unsqueeze(-1)).sum(1, keepdim=True) / cv.sum(1, keepdim=True).clamp_min(1).unsqueeze(-1)
        hid = self.mlp(self.h_norm(torch.cat([y, y - mean, xf.to(y.dtype)], -1)))
        return self.rank_heads(b, hid, use_pos, return_aux)
