from __future__ import annotations

import torch
import torch.nn.functional as F

NXT_DEFAULTS = {'nxt_weight': 0.0, 'nxt_tau': 0.1}
NXT_SEED = 130_363


def nxt_hparams(nxt: dict | None) -> dict:
    out = {**NXT_DEFAULTS, **(nxt or {})}
    unknown = set(out) - set(NXT_DEFAULTS)
    if unknown:
        raise ValueError(f'unknown next-item keys: {sorted(unknown)}')
    if out['nxt_weight'] < 0 or out['nxt_tau'] <= 0:
        raise ValueError(f'need nxt_weight >= 0 and nxt_tau > 0, got {out}')
    return out


def pooled_history(states: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """[B, d] masked mean of history states [B, Lh, d] over valid [B, Lh] (zeros for an empty history)."""
    w = valid.unsqueeze(-1).to(states.dtype)
    return (states * w).sum(1) / w.sum(1).clamp(min=1.0)


def next_item_loss(pred: torch.Tensor, target: torch.Tensor, tau: float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
    if pred.shape != target.shape:
        raise ValueError(f'next-item pred {tuple(pred.shape)} / target {tuple(target.shape)}')
    has = torch.isfinite(target).all(-1)
    t = F.normalize(
        torch.where(has.unsqueeze(-1), target.float(), torch.zeros_like(target, dtype=torch.float32)), dim=-1
    )
    p = F.normalize(pred.float(), dim=-1)
    logits = (p @ t.T) / tau
    logits = logits.masked_fill(~has.unsqueeze(0), -1e4)
    labels = torch.arange(len(p), device=p.device)
    ce = F.cross_entropy(logits, labels, reduction='none')
    n = has.sum()
    return (ce * has).sum() / n.clamp(min=1), n


__all__ = ['NXT_DEFAULTS', 'NXT_SEED', 'next_item_loss', 'nxt_hparams', 'pooled_history']
