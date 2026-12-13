from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

FATE_DEFAULTS = {'fate_weight': 0.0, 'huber_beta': 1.0}
INIT_SEED = 104_743


def fresh_linear(n_in: int, n_out: int, seed: int = INIT_SEED) -> nn.Linear:
    state = torch.random.get_rng_state()
    layer = nn.Linear(n_in, n_out)
    torch.random.set_rng_state(state)
    g = torch.Generator().manual_seed(seed)
    bound = 1.0 / math.sqrt(n_in)
    with torch.no_grad():
        layer.weight.copy_(torch.rand(layer.weight.shape, generator=g) * (2 * bound) - bound)
        layer.bias.zero_()
    return layer


def fate_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    losses: tuple[str, ...],
    weights: tuple[float, ...] | None = None,
    huber_beta: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if pred.shape != target.shape or pred.shape[-1] != len(losses):
        raise ValueError(f'fate pred {tuple(pred.shape)} / target {tuple(target.shape)} for {len(losses)} channels')
    if any(k not in ('bce', 'reg') for k in losses):
        raise ValueError(f'fate loss kinds {losses}: each must be bce or reg')
    w = tuple(1.0 for _ in losses) if weights is None else tuple(float(v) for v in weights)
    if len(w) != len(losses) or any(v < 0 for v in w) or sum(w) <= 0:
        raise ValueError(f'fate channel weights {w} for {len(losses)} channels')
    pred, target = pred.float(), target.float()
    m = valid.unsqueeze(-1) & torch.isfinite(target)
    t = torch.where(m, target, torch.zeros_like(target))
    is_bce = torch.tensor([k == 'bce' for k in losses], device=pred.device)
    el = (
        torch.where(
            is_bce,
            F.binary_cross_entropy_with_logits(pred, t, reduction='none'),
            F.smooth_l1_loss(pred, t, reduction='none', beta=huber_beta),
        )
        * m
    )
    n = m.sum(dim=tuple(range(m.dim() - 1)))
    per = el.sum(dim=tuple(range(el.dim() - 1))) / n.clamp(min=1)
    total = (per * torch.tensor(w, device=pred.device)).sum() / sum(w)
    return total, per.detach(), n


def fate_hparams(fate: dict | None) -> dict:
    out = {**FATE_DEFAULTS, **(fate or {})}
    unknown = set(out) - set(FATE_DEFAULTS) - {'channels', 'losses', 'weights'}
    if unknown:
        raise ValueError(f'unknown fate keys: {sorted(unknown)}')
    if out['fate_weight'] < 0 or out['huber_beta'] <= 0:
        raise ValueError(f'need fate_weight >= 0 and huber_beta > 0, got {out}')
    return out


__all__ = ['FATE_DEFAULTS', 'INIT_SEED', 'fate_hparams', 'fate_loss', 'fresh_linear']
