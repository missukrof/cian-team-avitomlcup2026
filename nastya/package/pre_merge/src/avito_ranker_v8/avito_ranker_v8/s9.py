from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

N_CAT = 64
SIB_EXTRA = 3


def n_sibling(n_x: int) -> int:
    return n_x + SIB_EXTRA


def _group_sum(values, cat, n_cat=N_CAT):
    """values [B, M, C] -> per (feed, category) sums [B, n_cat, C]"""
    idx = cat.unsqueeze(-1).expand(-1, -1, values.shape[-1])
    return values.new_zeros(values.shape[0], n_cat, values.shape[-1]).scatter_add(1, idx, values)


def sibling_features(xc, cat, ce, has_emb, valid):
    xc = xc.float()
    scaled = torch.cat([2 * xc[..., :5] - 1, xc[..., 5:] / 3], dim=-1)
    w = valid.unsqueeze(-1).float()
    cnt = _group_sum(w, cat)
    s1 = _group_sum(scaled * w, cat)
    s2 = _group_sum(scaled.square() * w, cat)
    n = cnt.gather(1, cat.unsqueeze(-1))
    mean = s1.gather(1, cat.unsqueeze(-1).expand(-1, -1, scaled.shape[-1])) / n.clamp_min(1)
    sq = s2.gather(1, cat.unsqueeze(-1).expand(-1, -1, scaled.shape[-1])) / n.clamp_min(1)
    floor = torch.full((scaled.shape[-1],), 0.04, device=xc.device)
    floor[:5] = 0.10
    sd = (sq - mean.square()).clamp_min(0).clamp_min(floor**2).sqrt()
    z = ((scaled - mean) / sd).clamp(-8, 8) * (n > 1).float()
    feed_n = valid.sum(1, keepdim=True).clamp_min(1).float().unsqueeze(-1)
    size = torch.log1p(n) / 4
    share = n / feed_n
    e = ce.float() * (valid & has_emb).unsqueeze(-1).float()
    ecnt = _group_sum((valid & has_emb).unsqueeze(-1).float(), cat).gather(1, cat.unsqueeze(-1))
    centroid = _group_sum(e, cat).gather(1, cat.unsqueeze(-1).expand(-1, -1, e.shape[-1])) - e
    cos = (
        F.cosine_similarity(e, centroid, dim=-1, eps=1e-6).unsqueeze(-1) * ((ecnt > 1) & has_emb.unsqueeze(-1)).float()
    )
    out = torch.cat([z, size, share, cos], dim=-1)
    return out * w


def feature_groups(n_x: int, metrics: int, numeric_encoding: bool, pop_age: bool, sibling: bool) -> dict:
    rel_end = 2 * n_x + 18 + 23 * metrics
    pos = rel_end
    content = list(range(0, 5)) + list(range(n_x, n_x + 5))
    if numeric_encoding:
        content += list(range(pos, pos + 30))
        pos += 30
    content += [pos, pos + 1]
    pos += 2
    stats = list(range(5, n_x)) + list(range(n_x + 5, 2 * n_x))
    if pop_age:
        stats += [pos, pos + 1]
        pos += 2
    groups = {'content': content, 'stats': stats, 'relations': list(range(2 * n_x, rel_end))}
    if sibling:
        groups['siblings'] = list(range(pos, pos + n_sibling(n_x)))
        pos += n_sibling(n_x)
    groups = {k: v for k, v in groups.items() if v}
    groups['_total'] = pos
    return groups


class GroupTokenTower(nn.Module):
    def __init__(self, groups: dict, d: int, dt: int = 96, layers: int = 2, seed: int = 0):
        super().__init__()
        names = [k for k in groups if not k.startswith('_')]
        self.T = len(names)
        if self.T < 2 or dt % self.T:
            raise ValueError('group tokens: >= 2 groups and dt divisible by their count')
        self.dt, self.n_in = dt, int(groups['_total'])
        cols = [c for k in names for c in groups[k]]
        if sorted(cols) != list(range(self.n_in)):
            raise ValueError('feature groups must cover every input column exactly once')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(611953 + 97 * self.T + seed)
            for i, k in enumerate(names):
                self.register_buffer(f'idx{i}', torch.tensor(groups[k], dtype=torch.long), persistent=False)
            self.inp = nn.ModuleList([nn.Linear(len(groups[k]), dt) for k in names])
            self.norm1 = nn.ModuleList([nn.LayerNorm(dt) for _ in range(layers)])
            self.norm2 = nn.ModuleList([nn.LayerNorm(dt) for _ in range(layers)])
            self.w1 = nn.ParameterList([nn.Parameter(torch.randn(self.T, dt, 4 * dt) / dt**0.5) for _ in range(layers)])
            self.b1 = nn.ParameterList([nn.Parameter(torch.zeros(self.T, 4 * dt)) for _ in range(layers)])
            self.w2 = nn.ParameterList(
                [nn.Parameter(torch.randn(self.T, 4 * dt, dt) * 0.02 / (2 * layers) ** 0.5) for _ in range(layers)]
            )
            self.b2 = nn.ParameterList([nn.Parameter(torch.zeros(self.T, dt)) for _ in range(layers)])
            self.out = nn.Sequential(nn.LayerNorm(self.T * dt), nn.Linear(self.T * dt, d))

    def mix(self, h):
        lead = h.shape[:-2]
        h = h.reshape(*lead, self.T, self.T, self.dt // self.T).transpose(-3, -2)
        return h.reshape(*lead, self.T, self.dt)

    def forward(self, x):
        if x.shape[-1] != self.n_in:
            raise ValueError(f'group tokens expect {self.n_in} input columns, got {x.shape[-1]}')
        h = torch.stack(
            [lin(x.index_select(-1, getattr(self, f'idx{i}')).to(lin.weight.dtype)) for i, lin in enumerate(self.inp)],
            dim=-2,
        )
        for n1, n2, w1, b1, w2, b2 in zip(self.norm1, self.norm2, self.w1, self.b1, self.w2, self.b2):
            h = h + self.mix(n1(h))
            u = F.gelu(torch.einsum('...td,tdh->...th', n2(h), w1.to(h.dtype)) + b1.to(h.dtype))
            h = h + torch.einsum('...th,thd->...td', u, w2.to(h.dtype)) + b2.to(h.dtype)
        return self.out(h.flatten(-2))


def category_tokens(x, cat, valid, n_cat=N_CAT):
    w = valid.unsqueeze(-1).to(x.dtype)
    cnt = _group_sum(w.float(), cat, n_cat)
    tok = _group_sum((x * w).float(), cat, n_cat) / cnt.clamp_min(1)
    present = cnt.squeeze(-1) > 0
    present = present | (~present.any(1, keepdim=True) & (torch.arange(n_cat, device=x.device) == 0))
    return tok.to(x.dtype), present


class HierSlate(nn.Module):
    def __init__(self, d: int, heads: int, seed: int):
        super().__init__()
        if d % heads:
            raise ValueError('hier slate: d divisible by heads')
        self.h = heads
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(524287 + seed)
            self.n1 = nn.LayerNorm(d)
            self.qkv = nn.Linear(d, 3 * d)
            self.o_in = nn.Linear(d, d)
            self.n2 = nn.LayerNorm(d)
            self.q2 = nn.Linear(d, d)
            self.kv2 = nn.Linear(d, 2 * d)
            self.o_x = nn.Linear(d, d)
        for layer in (self.o_in, self.o_x):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, cat, valid):
        B, M, d = x.shape
        h, dh = self.h, d // self.h
        eye = torch.eye(M, dtype=torch.bool, device=x.device)
        allowed = ((cat[:, :, None] == cat[:, None, :]) & valid[:, None, :]) | eye
        q, k, v = self.qkv(self.n1(x)).view(B, M, 3, h, dh).permute(2, 0, 3, 1, 4)
        mask = torch.zeros(allowed.shape, dtype=q.dtype, device=x.device).masked_fill(~allowed, -torch.inf)[:, None]
        intra = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x2 = self.n2(x)
        tok, present = category_tokens(x2, cat, valid)
        q2 = self.q2(x2).view(B, M, h, dh).transpose(1, 2)
        k2, v2 = self.kv2(tok).view(B, tok.shape[1], 2, h, dh).permute(2, 0, 3, 1, 4)
        mask2 = torch.zeros(present.shape, dtype=q2.dtype, device=x.device).masked_fill(~present, -torch.inf)[
            :, None, None, :
        ]
        cross = F.scaled_dot_product_attention(q2, k2, v2, attn_mask=mask2)
        return x + self.o_in(intra.transpose(1, 2).reshape(B, M, d)) + self.o_x(cross.transpose(1, 2).reshape(B, M, d))


class BlockGains(nn.Module):
    def __init__(self, d: int, rank: int, n_blocks: int, width: int):
        super().__init__()
        if not 1 <= int(rank) <= 64:
            raise ValueError('hyper_blocks rank must be in [1, 64]')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1299709 + int(rank))
            self.inp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, int(rank)), nn.Tanh())
            self.g = nn.ModuleList([nn.Linear(int(rank), width) for _ in range(n_blocks)])
        for layer in self.g:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, user):
        a = self.inp(user)
        return [(1 + g(a)).unsqueeze(1) for g in self.g]


class CategoryHead(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(15485863)
            self.norm = nn.LayerNorm(d)
            self.mlp = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, y, user, cat, valid):
        tok, _ = category_tokens(self.norm(y), cat, valid)
        logit = self.mlp(
            torch.cat([tok, user.unsqueeze(1).expand(-1, tok.shape[1], -1).to(tok.dtype)], dim=-1)
        ).squeeze(-1)
        return logit.float().gather(1, cat) * valid.float()
