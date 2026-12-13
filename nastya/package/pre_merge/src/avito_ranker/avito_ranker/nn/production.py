from __future__ import annotations

import math

import torch
import torch.nn as nn

POS_MODES = ('input', 'tower', 'none')
POS_DEFAULTS = {'pos_mode': 'input', 'pos_dropout': 0.0, 'aux_weight': 0.0, 'aux_depth': 30, 'pos_end': False}
MAX_POS = 300
_LOG_MAX = math.log1p(MAX_POS)


def absolute_positions(pos_rel: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """[B, L] display positions 0..M-1 from pos_rel = pos / (M - 1) and the feed lengths m [B]. pos_rel is stored as float16:
    its spacing (<= 2^-11 on [0.5, 1)) times M - 1 <= 299 is < 0.5, so rounding recovers the exact integer."""
    return (pos_rel.float() * (m.float() - 1).clamp(min=1).unsqueeze(-1)).round()


class PositionTower(nn.Module):
    """Additive exposure logit of a candidate from its relative position, absolute position and the feed length (M = depth
    of the shown list; CTR falls with the absolute slot and the list was loaded page by page, B9). Only these three inputs:
    the tower must not see the candidate, or it absorbs relevance."""

    def __init__(self, hidden: int = 32, pos_end: bool = False):
        """pos_end (2026-11-16, register I403): a 4th input, the distance to the feed's last listed display slot (log1p(max pos - pos)
        over the batch's valid rows of the feed): a train feed ends on a click (CTR ~18% on the last shown slot), and pos / (M - 1)
        misses it because display slots have holes. Exact when every candidate of the feed is listed (M <= the store's keep), an
        approximation for subsampled long feeds (the clicks are always listed). Off: the original 3-input tower, bit for bit."""
        super().__init__()
        self.pos_end = bool(pos_end)
        self.net = nn.Sequential(
            nn.Linear(4 if self.pos_end else 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, pos_rel: torch.Tensor, m: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        pos = absolute_positions(pos_rel, m)
        length = torch.log1p(m.float()).unsqueeze(-1).expand_as(pos) / _LOG_MAX
        cols = [pos_rel.float(), torch.log1p(pos) / _LOG_MAX, length]
        if self.pos_end:
            v = torch.ones_like(pos, dtype=torch.bool) if valid is None else valid
            last = pos.masked_fill(~v, -1.0).amax(-1, keepdim=True)
            cols.append(torch.log1p((last - pos).clamp(min=0.0)) / _LOG_MAX)
        feats = torch.stack(cols, -1)
        return self.net(feats.to(self.net[0].weight.dtype)).squeeze(-1)


def production_order_loss(
    scores: torch.Tensor, pos_rel: torch.Tensor, m: torch.Tensor, valid: torch.Tensor, depth: int = 30
) -> torch.Tensor:
    """Plackett-Luce NLL of the production order of each feed's listed candidates, truncated to the steps whose candidate
    was shown at absolute position < depth; mean over a feed's steps, then over the feeds that have at least one step.

    scores, pos_rel [B, L], m [B], valid [B, L] (rows in any order). A step at the k-th listed candidate in display order is
    logsumexp(s_k, s_{k+1}, ..., s_n) - s_k; the last listed candidate has no step (nothing below it to beat)."""
    s = scores.float()
    order = pos_rel.float().masked_fill(~valid, float('inf')).argsort(dim=-1)
    v = valid.gather(-1, order)
    s = s.gather(-1, order).masked_fill(~v, -1e4)
    below = torch.logcumsumexp(s.flip(-1), -1).flip(-1)
    pos = absolute_positions(pos_rel, m).gather(-1, order)
    k = torch.arange(s.shape[-1], device=s.device)
    step = v & (pos < depth) & (k < v.sum(-1, keepdim=True) - 1)
    n_step = step.sum(-1)
    has = n_step > 0
    if not bool(has.any()):
        return s.sum() * 0.0
    nll = ((below - s) * step).sum(-1)
    return (nll[has] / n_step[has]).mean()


def pos_hparams(hp: dict) -> dict:
    """Position settings recorded in a checkpoint; checkpoints written before the option use the position input. pos_end (I403)
    appears only when on, so the records of every run without it stay exactly as before."""
    out = {k: hp.get(k, v) for k, v in POS_DEFAULTS.items() if k != 'pos_end'}
    if hp.get('pos_end'):
        out['pos_end'] = True
    return out


__all__ = [
    'MAX_POS',
    'POS_DEFAULTS',
    'POS_MODES',
    'PositionTower',
    'absolute_positions',
    'pos_hparams',
    'production_order_loss',
]
