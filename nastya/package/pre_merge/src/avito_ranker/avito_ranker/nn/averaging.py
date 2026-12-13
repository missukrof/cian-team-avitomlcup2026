from __future__ import annotations

import contextlib
import math

import torch
import torch.nn as nn

AVG_DEFAULTS = {'ema_decays': (), 'swa_starts': (), 'final': 'best'}
BASE_CANDIDATES = ('best', 'last')


def ema_name(decay: float) -> str:
    return f'ema{decay:g}'


def swa_name(start: float) -> str:
    return f'swa{start:g}'


class WeightAverage:
    def __init__(self, model: nn.Module, kind: str, value: float, total_steps: int):
        if kind == 'ema':
            if not 0.0 < value < 1.0:
                raise ValueError(f'EMA decay must be in (0, 1), got {value}')
            self.name, self.start_step = ema_name(value), 0
        elif kind == 'swa':
            if not 0.0 <= value < 1.0:
                raise ValueError(f'SWA start must be in [0, 1), got {value}')

            self.name, self.start_step = (
                swa_name(value),
                min(int(math.floor(value * total_steps)), max(total_steps - 1, 0)),
            )
        else:
            raise ValueError(f'kind must be ema or swa, got {kind!r}')
        self.kind, self.value, self.n = kind, value, 0
        self.avg = {k: p.detach().float().clone() for k, p in model.named_parameters()}

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        if step <= self.start_step:
            return
        if self.n == 0:
            w = 1.0
        elif self.kind == 'ema':
            w = 1.0 - min(self.value, (1.0 + self.n) / (10.0 + self.n))
        else:
            w = 1.0 / (self.n + 1)
        for k, p in model.named_parameters():
            self.avg[k].lerp_(p.detach().float(), w)
        self.n += 1

    def state_dict(self, model: nn.Module) -> dict[str, torch.Tensor]:
        if self.n == 0:
            raise RuntimeError(f'{self.name}: no update yet (start step {self.start_step})')
        state = model.state_dict()
        return {k: (self.avg[k].to(v.dtype) if k in self.avg else v.detach().clone()) for k, v in state.items()}


def build_averages(model: nn.Module, total_steps: int, ema_decays=(), swa_starts=()) -> list[WeightAverage]:
    avgs = [WeightAverage(model, 'ema', float(d), total_steps) for d in ema_decays]
    avgs += [WeightAverage(model, 'swa', float(s), total_steps) for s in swa_starts]
    names = [a.name for a in avgs]
    if len(set(names)) != len(names):
        raise ValueError(f'duplicate averages: {names}')
    return avgs


def candidate_names(ema_decays=(), swa_starts=()) -> list[str]:
    """Every weight set a run can return: best, last and the averages (in this order)."""
    return [*BASE_CANDIDATES, *(ema_name(float(d)) for d in ema_decays), *(swa_name(float(s)) for s in swa_starts)]


def avg_hparams(settings: dict | None) -> dict:
    settings = settings or {}
    extra = set(settings) - set(AVG_DEFAULTS)
    if extra:
        raise ValueError(f'unknown averaging keys: {sorted(extra)}')
    s = {**AVG_DEFAULTS, **settings}
    s['ema_decays'], s['swa_starts'] = (
        tuple(float(v) for v in s['ema_decays']),
        tuple(float(v) for v in s['swa_starts']),
    )
    for d in s['ema_decays']:
        if not 0.0 < d < 1.0:
            raise ValueError(f'EMA decay must be in (0, 1), got {d}')
    for v in s['swa_starts']:
        if not 0.0 <= v < 1.0:
            raise ValueError(f'SWA start must be in [0, 1), got {v}')
    names = candidate_names(s['ema_decays'], s['swa_starts'])
    if len(set(names)) != len(names):
        raise ValueError(f'duplicate averages: {names}')
    if s['final'] not in names:
        raise ValueError(f'final must be one of {names}, got {s["final"]!r}')
    return s


@contextlib.contextmanager
def swapped_weights(model: nn.Module, state: dict[str, torch.Tensor]):
    keep = {k: v.detach().clone() for k, v in model.state_dict().items()}
    training = model.training
    model.load_state_dict(state)
    try:
        yield model
    finally:
        model.load_state_dict(keep)
        model.train(training)


__all__ = [
    'AVG_DEFAULTS',
    'BASE_CANDIDATES',
    'WeightAverage',
    'avg_hparams',
    'build_averages',
    'candidate_names',
    'ema_name',
    'swa_name',
    'swapped_weights',
]
