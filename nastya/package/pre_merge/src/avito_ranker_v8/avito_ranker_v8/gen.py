from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from avito_ranker_v2.model import unit

EMB = 128
SCALE = EMB**0.5
MODES = ('diff', 'nce')


class Denoiser(nn.Module):
    """x0 prediction: (noisy scaled content vector, step, condition) -> clean scaled content vector (denoiser)"""

    def __init__(self, cond: int, hidden: int = 512, time: int = 64):
        super().__init__()
        self.time = time
        self.t_mlp = nn.Sequential(nn.Linear(time, time), nn.SiLU(), nn.Linear(time, time))
        self.inp = nn.Linear(EMB + cond + time, hidden)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
                for _ in range(2)
            ]
        )
        self.out = nn.Linear(hidden, EMB)

    def forward(self, x, t, c):
        half = self.time // 2
        freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / half)
        ang = t.float().unsqueeze(-1) * freq
        h = self.inp(torch.cat([x, c, self.t_mlp(torch.cat([ang.sin(), ang.cos()], -1)).to(x.dtype)], -1))
        for blk in self.blocks:
            h = h + blk(h)
        return self.out(F.silu(h))


def cosine_alphas(T: int) -> torch.Tensor:
    """cumulative products of the cosine schedule: index 0 = no noise ... T = (almost) pure noise"""
    s = 0.008
    t = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    return (f / f[0]).clamp(1e-5, 1.0).float()


def pick_clicks(b, gen):
    """(rows, pick): feeds with a clicked candidate that has a content vector, and one such click per feed (uniform)"""
    w = (b['tgt'] > 0) & b['c_has'] & b['c_valid']
    rows = w.any(-1).nonzero(as_tuple=False).squeeze(-1)
    if rows.numel() == 0:
        return rows, rows
    pick = torch.multinomial(w[rows].float(), 1, generator=gen).squeeze(-1)
    return rows, pick


def gen_rows_den(b) -> torch.Tensor:
    """E10-GEN exact --accum (I614): the denominator of the head's terms = feeds with a clicked candidate that has a content vector
    (the rows of pick_clicks; both terms are means over these rows)"""
    return ((b['tgt'] > 0) & b['c_has'] & b['c_valid']).any(-1).sum().float()


class GenHead(nn.Module):
    def __init__(self, d: int, mode: str, T: int = 1000, cfg_drop: float = 0.1):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f'generative head mode must be one of {MODES}')
        self.mode, self.T, self.cfg_drop = mode, T, cfg_drop
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(130003 + 31 * MODES.index(mode))
            self.scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
            if mode == 'diff':
                self.cond = nn.Linear(d, d)
                self.null = nn.Parameter(torch.zeros(d))
                self.den = Denoiser(d)
            else:
                self.q = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, EMB))
                self.z = nn.Linear(EMB, EMB)
        self.register_buffer('alpha', cosine_alphas(T), persistent=False)

    def temperature(self):
        return self.scale.float().clamp(max=math.log(100.0)).exp()

    def forward(self, state, ce, b, gen):
        """state [B, d] user token after the encoder, ce [B, M, 128] unit content vectors (0 without content) -> {term: loss}"""
        rows, pick = pick_clicks(b, gen)
        zero = state.float().sum() * 0.0
        if rows.numel() < 2:
            return {'gen': zero, 'disc': zero}
        state = state[rows].float()
        e = ce[rows, pick].float()
        n, dev = e.shape[0], e.device
        if self.mode == 'nce':
            q = unit(self.q(state))
            z = unit(self.z(e))
            logits = self.temperature() * (q @ z.t())
            same = (e @ e.t()) > 0.999
            same.fill_diagonal_(False)
            logits = logits.masked_fill(same, -1e4)
            return {'gen': zero, 'disc': F.cross_entropy(logits, torch.arange(n, device=dev))}
        cond = self.cond(state)
        t = torch.randint(1, self.T + 1, (n,), generator=gen, device=dev)
        noise = torch.randn(n, EMB, generator=gen, device=dev)
        drop = torch.rand(n, generator=gen, device=dev) < self.cfg_drop
        a = self.alpha.to(dev)[t].unsqueeze(-1)
        x = e * SCALE
        c = torch.where(drop.unsqueeze(-1), self.null.float().expand_as(cond), cond)
        pred = self.den(a.sqrt() * x + (1 - a).sqrt() * noise, t, c).float()
        p = unit(pred)
        cand = ce[rows].float()
        ok = (b['c_valid'] & b['c_has'])[rows]
        s = (self.temperature() * torch.einsum('nd,nmd->nm', p, cand)).masked_fill(~ok, -1e4)
        return {'gen': F.mse_loss(pred, x), 'disc': F.cross_entropy(s, pick)}
