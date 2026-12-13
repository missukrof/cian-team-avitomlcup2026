from __future__ import annotations

import torch
from torch import nn

from .model import NEG


def feed_z(s: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """[B, M] within-feed z-score over the valid candidates (0 elsewhere), float32"""
    v = valid.float()
    x = s.float().masked_fill(~valid, 0.0)
    n = v.sum(1, keepdim=True).clamp_min(1)
    mean = x.sum(1, keepdim=True) / n
    var = ((x - mean) ** 2 * v).sum(1, keepdim=True) / n
    return (x - mean) / (var + 1e-6).sqrt() * v


def ncl_divergence(
    s: torch.Tensor, ref: torch.Tensor, valid: torch.Tensor, target: torch.Tensor, topk: int = 0
) -> torch.Tensor:
    ref = ref.detach().float()
    neg = valid & (target <= 0)
    if topk:
        r = ref.masked_fill(~neg, -torch.inf)
        k = min(int(topk), r.shape[1])
        kth = torch.topk(r, k, dim=1).values[:, -1:]
        neg = neg & (r >= kth)
    d = feed_z(s, valid) - feed_z(ref, valid)
    w = neg.float()
    cnt = w.sum(1)
    mean = (d * w).sum(1) / cnt.clamp_min(1)
    var = ((d - mean[:, None]) ** 2 * w).sum(1) / cnt.clamp_min(1)
    use = (cnt >= 2).float()
    return (var * use).sum() / use.sum().clamp_min(1)


def anchor_hard_loss(s: torch.Tensor, ref: torch.Tensor, valid: torch.Tensor, target: torch.Tensor):
    ref = ref.detach().float()
    x = s.float()
    pos = valid & (target > 0)
    neg = valid & (target <= 0)
    has_pos = pos.any(1)
    rbest = ref.masked_fill(~pos, -torch.inf).max(1, keepdim=True).values
    hard = neg & (ref >= rbest) & has_pos[:, None]
    has_hard = hard.any(1)
    low = -1e4
    lp = torch.logsumexp(x.masked_fill(~pos, low), 1)
    la = torch.logsumexp(x.masked_fill(~(pos | hard), low), 1)
    l = torch.where(has_hard, la - lp, torch.zeros_like(lp))
    n = has_pos.float().sum().clamp_min(1)
    return l.sum() / n, has_hard.float().sum() / n


class DuoRanker(nn.Module):
    def __init__(self, tower: dict, seed_b: int):
        super().__init__()
        cls = tower_class(tower)
        self.a = cls.from_cfg(tower)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed_b))
            self.b = cls.from_cfg(tower)
        self.pos = self.a.pos
        self.cfg = {'arch': 'duo', 'tower': dict(tower), 'seed_b': int(seed_b)}

    @classmethod
    def from_cfg(cls, cfg: dict) -> 'DuoRanker':
        return cls(cfg['tower'], cfg['seed_b'])

    @property
    def towers(self):
        return (self.a, self.b)

    def forward(self, b: dict, use_pos: bool = False, return_aux: bool = False):
        valid = b['c_valid']
        s = 0.5 * (feed_z(self.a(b), valid) + feed_z(self.b(b), valid))
        s = s.masked_fill(~valid, NEG)
        return (s, None) if return_aux else s


def tower_class(cfg: dict):
    from .e4 import E4
    from .e5 import FusionRanker

    arch = cfg.get('arch', 'e4')
    if arch not in ('e4', 'e5'):
        raise ValueError('Дуэт: towers are E4 or E5')
    return FusionRanker if arch == 'e5' else E4
