from __future__ import annotations

import math

import torch
import torch.nn as nn

NS_COEF = (3.4445, -4.7750, 2.0315)


def newton_schulz(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """approximately U V^T of the SVD of G (singular values end up near 1)"""
    a, b, c = NS_COEF
    X = G.float()
    tall = X.shape[0] > X.shape[1]
    if tall:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tall else X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 2e-3, momentum: float = 0.95, weight_decay: float = 0.02, ns_steps: int = 5):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g['params']:
                if p.grad is None:
                    continue
                st = self.state[p]
                if 'buf' not in st:
                    st['buf'] = torch.zeros_like(p.grad)
                buf = st['buf'].mul_(g['momentum']).add_(p.grad)
                upd = newton_schulz(p.grad.add(buf, alpha=g['momentum']), g['ns_steps'])
                p.mul_(1.0 - g['lr'] * g['weight_decay'])
                p.add_(upd.to(p.dtype), alpha=-g['lr'] * 0.2 * math.sqrt(max(p.shape)))


def split_params(model: nn.Module):
    """hidden matrices (weights of Linear layers with both sides > 1) -> Muon; the rest -> AdamW with / without weight decay"""
    hidden = {id(m.weight) for m in model.modules() if isinstance(m, nn.Linear) and min(m.weight.shape) > 1}
    mu, decay, plain = [], [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (mu if id(p) in hidden else decay if p.dim() >= 2 else plain).append(p)
    return mu, decay, plain


def make_optimisers(
    model: nn.Module, lr: float, weight_decay: float = 0.02, muon: bool = True, mult: dict | None = None
):
    """mult: {id(parameter): learning-rate multiplier}.  Such parameters form their own groups that carry the key "mult"; the training
    loop sets lr * mult for them.  (Scaling the gradient instead would do nothing: Muon normalises the update, AdamW divides by its
    running scale.)  Without `mult` the groups are exactly those of the earlier versions, so old checkpoints resume."""
    mu, decay, plain = split_params(model)
    if not muon:
        decay, mu = decay + mu, []
    mult = mult or {}

    def groups(ps, **kw):
        out = [dict(params=[p for p in ps if id(p) not in mult], **kw)]
        for m in sorted(set(mult.values())):
            g = [p for p in ps if mult.get(id(p)) == m]
            if g:
                out.append(dict(params=g, mult=float(m), **kw))
        return out

    adam = torch.optim.AdamW(
        groups(decay, weight_decay=weight_decay) + groups(plain, weight_decay=0.0), lr=lr, betas=(0.9, 0.98)
    )
    return ([Muon(groups(mu), lr=lr, weight_decay=weight_decay)] if mu else []) + [adam]
