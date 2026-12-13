from __future__ import annotations

import torch
import torch.nn.functional as F


def pairwise_order_loss(a: torch.Tensor, pos: torch.Tensor, cv: torch.Tensor, depth: int = 300) -> torch.Tensor:
    a = a.float()
    pi, pj = pos.unsqueeze(-1), pos.unsqueeze(-2)
    pair = cv.unsqueeze(-1) & cv.unsqueeze(-2) & (pi < pj) & (pi < depth)
    n = pair.sum((-1, -2))
    has = n > 0
    if not bool(has.any()):
        return a.sum() * 0.0
    loss = F.softplus(a.unsqueeze(-2) - a.unsqueeze(-1))
    return ((loss * pair).sum((-1, -2))[has] / n[has]).mean()
