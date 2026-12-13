from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from avito_ranker_v2.model import N_LEN, N_SIM, CrossLayer, len_bucket, similarity, unit

NEG = -1e4
DEFAULTS = {'d': 256, 'heads': 8, 'enc': 4, 'dec': 4, 'dropout': 0.1, 'aux': True, 'lmax': 256}


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.g


class SwiGLU(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        h = int(round(d * 8 / 3 / 8)) * 8
        self.w12 = nn.Linear(d, 2 * h, bias=False)
        self.w3 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, -1)
        return self.w3(F.silu(a) * b)


class Attention(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.h, self.p = heads, dropout
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, mem, key_valid, bias=None):
        B, Q, d = x.shape
        K = mem.shape[1]
        dh = d // self.h
        q = self.q(x).view(B, Q, self.h, dh).transpose(1, 2)
        k, v = self.kv(mem).view(B, K, 2, self.h, dh).permute(2, 0, 3, 1, 4)
        kv = key_valid.view(B, 1, 1, K)
        mask = kv if bias is None else bias.to(q.dtype).masked_fill(~kv, NEG)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.p if self.training else 0.0)
        return self.o(y.transpose(1, 2).reshape(B, Q, d))


class Block(nn.Module):
    """pre-norm block: [cross-attention to a memory] -> self-attention -> SwiGLU"""

    def __init__(self, d: int, heads: int, dropout: float, cross: bool = False):
        super().__init__()
        self.ca, self.n0 = (Attention(d, heads, dropout), RMSNorm(d)) if cross else (None, None)
        self.sa, self.n1 = Attention(d, heads, dropout), RMSNorm(d)
        self.ff, self.n2 = SwiGLU(d), RMSNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, valid, mem=None, mem_valid=None, bias=None):
        if self.ca is not None:
            x = x + self.drop(self.ca(self.n0(x), mem, mem_valid, bias))
        h = self.n1(x)
        x = x + self.drop(self.sa(h, h, valid))
        return x + self.drop(self.ff(self.n2(x)))


def make_mask(
    h_any: torch.Tensor,
    he: torch.Tensor,
    p_feed: float,
    rate: float,
    span_p: float,
    span_max: int,
    gen: torch.Generator | None = None,
) -> torch.Tensor:
    B, L = h_any.shape
    dev = h_any.device
    r = lambda *s: torch.rand(*s, device=dev, generator=gen)
    m = r(B, L) < rate
    n = torch.randint(1, span_max + 1, (B,), device=dev, generator=gen)
    m |= (r(B) < span_p).unsqueeze(1) & (torch.arange(L, device=dev).unsqueeze(0) < n.unsqueeze(1))
    m &= (r(B) < p_feed).unsqueeze(1) & h_any
    with torch.autocast(device_type=dev.type, enabled=False):
        same = torch.einsum('bld,bkd->blk', he.float(), he.float()) > 0.9999
    return (m | (same & m.unsqueeze(1)).any(-1)) & h_any


class HCR(nn.Module):
    def __init__(
        self,
        n_x: int,
        d: int = 256,
        heads: int = 8,
        enc: int = 4,
        dec: int = 4,
        dropout: float = 0.1,
        aux: bool = True,
        lmax: int = 256,
    ):
        super().__init__()
        self.cfg = {
            'n_x': n_x,
            'd': d,
            'heads': heads,
            'enc': enc,
            'dec': dec,
            'dropout': dropout,
            'aux': aux,
            'lmax': lmax,
        }
        self.d, self.heads = d, heads
        self.cat = nn.Embedding(64, d)
        self.typ = nn.Embedding(16, d)
        self.src = nn.Embedding(32, d)
        self.rec = nn.Embedding(lmax, d)
        self.e_in = nn.Linear(128, d)
        self.no_emb = nn.Parameter(torch.zeros(d))
        self.mask_tok = nn.Parameter(torch.randn(d) * 0.02)
        self.u_in = nn.Linear(128, d)
        self.len_tok = nn.Embedding(N_LEN, d)
        self.x_mlp = nn.Sequential(nn.Linear(n_x, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.s_in = nn.Linear(N_SIM + 1, d)
        self.c_role = nn.Parameter(torch.randn(d) * 0.02)
        for e in (self.cat, self.typ, self.src, self.rec, self.len_tok):
            nn.init.normal_(e.weight, std=0.02)
        self.enc = nn.ModuleList([Block(d, heads, dropout) for _ in range(enc)])
        self.dec = nn.ModuleList([Block(d, heads, dropout, cross=True) for _ in range(dec)])
        self.enc_norm, self.dec_norm = RMSNorm(d), RMSNorm(d)
        cs = torch.zeros(dec, heads)
        cs[:, : heads // 2] = 8.0
        self.cos_scale = nn.Parameter(cs)
        self.cat_scale = nn.Parameter(torch.zeros(dec, heads))
        din = 4 * d + N_SIM + 1
        self.norm = nn.LayerNorm(din)
        self.cross = nn.ModuleList([CrossLayer(din) for _ in range(2)])
        self.mlp = nn.Sequential(
            nn.Linear(din, 512), nn.GELU(), nn.Dropout(dropout), nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 1)
        )
        self.pos = nn.Embedding(300, 1)
        nn.init.zeros_(self.pos.weight)
        self.aux_out = nn.Linear(256, 1) if aux else None

        self.ssl_q = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 128))
        self.ssl_cat, self.ssl_typ = nn.Linear(d, 64), nn.Linear(d, 16)
        self.ssl_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        for blk in list(self.enc) + list(self.dec):
            for a in (blk.sa, blk.ca):
                if a is not None:
                    nn.init.normal_(a.o.weight, std=0.02 / math.sqrt(2 * (enc + dec)))
            nn.init.normal_(blk.ff.w3.weight, std=0.02 / math.sqrt(2 * (enc + dec)))

    @classmethod
    def from_cfg(cls, cfg: dict) -> 'HCR':
        return cls(**{k: cfg[k] for k in ('n_x', 'd', 'heads', 'enc', 'dec', 'dropout', 'aux', 'lmax') if k in cfg})

    def encode(self, b: dict, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hv, ha = b['h_valid'], b.get('h_any', b['h_valid'])
        B, L = ha.shape
        he = unit(b['h_emb']) * hv.unsqueeze(-1)
        tok = (
            self.e_in(he)
            + self.no_emb * (~hv).unsqueeze(-1)
            + self.cat(b['h_cat'])
            + self.typ(b['h_typ'])
            + self.src(b['h_src'])
        )
        if mask is not None:
            tok = torch.where(mask.unsqueeze(-1), self.mask_tok.to(tok.dtype), tok)
        tok = tok + self.rec.weight[:L].unsqueeze(0)
        u = self.u_in(unit(b['u'])) + self.len_tok(len_bucket(ha.sum(-1)))
        x = torch.cat([u.unsqueeze(1), tok], 1)
        valid = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=ha.device), ha], 1)
        for blk in self.enc:
            x = blk(x, valid)
        return self.enc_norm(x), valid, he

    def forward(
        self,
        b: dict,
        use_pos: bool = False,
        return_aux: bool = False,
        mask: torch.Tensor | None = None,
        return_enc: bool = False,
    ):
        cv = b['c_valid']
        if mask is not None:
            b = {**b, 'h_valid': b['h_valid'] & ~mask}
        H, mv, _ = self.encode(b, mask)
        with torch.autocast(device_type=cv.device.type, enabled=False):
            ce, he, S, sf = similarity(b)
            cos_u = (ce * unit(b['u']).unsqueeze(1)).sum(-1, keepdim=True)
        B, M, _ = ce.shape
        xf = self.x_mlp(b['xc'])
        sfu = torch.cat([sf, cos_u], -1)
        x = (
            self.e_in(ce)
            + self.no_emb * (~b['c_has']).unsqueeze(-1)
            + self.cat(b['c_cat'])
            + xf
            + self.s_in(sfu)
            + self.c_role
        )
        same = (b['c_cat'].unsqueeze(-1) == b['h_cat'].unsqueeze(1)) & b['h_valid'].unsqueeze(1)
        geo = torch.stack([S, same.to(S.dtype)], 1)
        for i, blk in enumerate(self.dec):
            w = torch.stack([self.cos_scale[i], self.cat_scale[i]], -1)
            bias = F.pad(torch.einsum('hg,bgml->bhml', w.to(geo.dtype), geo), (1, 0))
            x = blk(x, cv, H, mv, bias)
        x = self.dec_norm(x)
        mean = (x * cv.unsqueeze(-1)).sum(1, keepdim=True) / cv.sum(1, keepdim=True).unsqueeze(-1).clamp_min(1)
        z = self.norm(torch.cat([x, xf, sfu, x - mean, H[:, :1].expand(B, M, -1)], -1).float())
        z0 = z
        for layer in self.cross:
            z = layer(z0, z)
        hidden = self.mlp[:-1](z)
        s = self.mlp[-1](hidden).squeeze(-1)
        if use_pos:
            s = s + self.pos(b['pos']).squeeze(-1)
        out = [s.masked_fill(~cv, NEG)]
        if return_aux:
            out.append(self.aux_out(hidden).squeeze(-1).masked_fill(~cv, NEG) if self.aux_out is not None else None)
        if return_enc:
            out.append(H)
        return out[0] if len(out) == 1 else tuple(out)


def ssl_terms(
    model: HCR,
    H: torch.Tensor,
    b: dict,
    mask: torch.Tensor,
    max_q: int = 4096,
    max_neg: int = 4096,
    gen: torch.Generator | None = None,
) -> dict:
    hs = H[:, 1:][mask]
    out = {'nce': H.sum() * 0.0, 'cat': H.sum() * 0.0, 'typ': H.sum() * 0.0, 'n': int(mask.sum())}
    if hs.shape[0] == 0:
        return out
    out['cat'] = F.cross_entropy(model.ssl_cat(hs).float(), b['h_cat'][mask])
    out['typ'] = F.cross_entropy(model.ssl_typ(hs).float(), b['h_typ'][mask])
    has = b['h_valid'][mask]
    if int(has.sum()) < 2:
        return out
    q, tgt = hs[has], unit(b['h_emb'][mask][has].float())
    if q.shape[0] > max_q:
        keep = torch.randperm(q.shape[0], device=q.device, generator=gen)[:max_q]
        q, tgt = q[keep], tgt[keep]
    keys = tgt
    if 'c_emb' in b and max_neg > 0:
        ck = unit(b['c_emb'][b['c_valid'] & b['c_has']].float())
        if ck.shape[0] > max_neg:
            ck = ck[torch.randperm(ck.shape[0], device=ck.device, generator=gen)[:max_neg]]
        keys = torch.cat([tgt, ck], 0)
    z = unit(model.ssl_q(q).float())
    logits = model.ssl_scale.clamp(max=math.log(50.0)).exp() * (z @ keys.T)
    dup = (tgt @ keys.T) > 0.9999
    dup[torch.arange(len(tgt), device=tgt.device), torch.arange(len(tgt), device=tgt.device)] = False
    out['nce'] = F.cross_entropy(logits.masked_fill(dup, NEG), torch.arange(len(tgt), device=tgt.device))
    return out
