from __future__ import annotations

import torch
from torch import nn

from .model import Block, NEG


class TopRefiner(nn.Module):
    def __init__(self, d: int, k: int = 32, layers: int = 2, heads: int = 8, d_in: int | None = None, n_extra: int = 0):
        super().__init__()
        if not 4 <= int(k) <= 128 or not 1 <= int(layers) <= 4 or d % heads:
            raise ValueError('refine: k in [4, 128], layers in [1, 4], d divisible by heads')
        self.k, self.heads, self.n_extra = int(k), int(heads), int(n_extra)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7919 * 3 + int(k) * 31 + int(layers))
            self.inp = nn.Linear((d if d_in is None else int(d_in)) + 3 + int(n_extra), d)
            self.blocks = nn.ModuleList([Block(d, heads, 0.0) for _ in range(int(layers))])
            self.norm = nn.LayerNorm(d)
            self.out = nn.Linear(d, 1)
        self.same_category = nn.Parameter(torch.zeros(heads))
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def select(self, score, valid):
        """indices [B, k] of the k best visible candidates (k = min(K, M)), their validity [B, k]"""
        k = min(self.k, score.shape[1])
        idx = score.detach().float().masked_fill(~valid, -torch.inf).topk(k, dim=1).indices
        return idx, valid.gather(1, idx)

    def forward(self, score, y, cat, valid, extra=None):
        idx, vk = self.select(score, valid)
        k = idx.shape[1]
        yk = y.gather(1, idx.unsqueeze(-1).expand(-1, -1, y.shape[-1]))
        with torch.no_grad():
            sk = score.detach().float().gather(1, idx)
            n = vk.sum(1, keepdim=True).clamp_min(1).float()
            mean = (sk * vk).sum(1, keepdim=True) / n
            sd = (((sk - mean) ** 2) * vk).sum(1, keepdim=True).div(n).sqrt().clamp_min(1e-3)
            z = ((sk - mean) / sd).masked_fill(~vk, 0.0)
            rank = torch.arange(k, device=score.device, dtype=torch.float32).expand_as(sk) / self.k
            gap = (sk - sk[:, :1]).masked_fill(~vk, 0.0) / sd
        feats = torch.stack([z, rank, gap], dim=-1)
        if self.n_extra:
            ek = (
                extra.detach()
                .float()
                .gather(1, idx.unsqueeze(-1).expand(-1, -1, extra.shape[-1]))
                .masked_fill(~vk.unsqueeze(-1), 0.0)
            )
            feats = torch.cat([feats, ek], dim=-1)
        feats = feats.to(yk.dtype)
        x = self.inp(torch.cat([yk, feats], dim=-1))
        ck = cat.gather(1, idx)
        same = (ck[:, :, None] == ck[:, None, :]).to(x.dtype)
        bias = same[:, None] * self.same_category.to(x.dtype)[None, :, None, None]
        bias = bias.masked_fill(~vk[:, None, None, :], -torch.inf)
        for block in self.blocks:
            x = block(x, bias)
        delta = self.out(self.norm(x)).squeeze(-1).float().masked_fill(~vk, 0.0)
        return score.float().scatter_add(1, idx, delta).to(score.dtype)


class MaskedHeads(nn.Module):
    def __init__(self, n: int, h1: int, h2: int, keep: float = 0.75):
        super().__init__()
        if not 2 <= int(n) <= 8 or not 0.3 <= float(keep) < 1:
            raise ValueError('ensemble: 2..8 members, keep in [0.3, 1)')
        self.n, self.keep = int(n), float(keep)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(130363 * 7 + int(n) * 101 + int(round(keep * 100)))
            m1, m2 = (torch.rand(self.n, h) < self.keep for h in (h1, h2))
        for m in (m1, m2):
            lost = ~m.any(0)
            m[torch.arange(int(lost.sum())) % self.n, lost.nonzero().squeeze(-1)] = True
        self.register_buffer('m1', m1.float() / self.keep, persistent=True)
        self.register_buffer('m2', m2.float() / self.keep, persistent=True)

    def members(self, mlp, h, g1=None, g2=None):
        x1 = mlp[1](mlp[0](h))
        if g1 is not None:
            x1 = x1 * g1.to(x1.dtype)
        x1 = mlp[2](x1)
        out = [mlp[4](mlp[3](x1 * self.m1[i].to(x1.dtype))) * self.m2[i].to(x1.dtype) for i in range(self.n)]
        return out if g2 is None else [o * g2.to(o.dtype) for o in out]


def member_scores(score_fn, hids, valid):
    """[n] member scores [B, M] (padding at NEG) and their mean"""
    scores = [score_fn(h).masked_fill(~valid, NEG) for h in hids]
    mean = torch.stack([s.float() for s in scores]).mean(0).to(scores[0].dtype).masked_fill(~valid, NEG)
    return scores, mean
