from __future__ import annotations

import torch
import torch.nn as nn

SID_DEFAULTS = {'levels': 0, 'k': 256, 'dim': 16, 'items': False, 'prefix_bits': 20}
INIT_SEED = 7_368_787
HASH_MUL, HASH_ADD = 1_000_003, 12_345


def sid_hparams(sid: dict | None) -> dict:
    out = {**SID_DEFAULTS, **(sid or {})}
    unknown = set(out) - set(SID_DEFAULTS) - {'vocab'}
    if unknown:
        raise ValueError(f'unknown sid keys: {sorted(unknown)}')
    if out['levels'] < 0 or not 2 <= out['k'] <= 1024 or out['dim'] < 1 or not 8 <= out['prefix_bits'] <= 24:
        raise ValueError(f'need levels >= 0, 2 <= k <= 1024, dim >= 1, 8 <= prefix_bits <= 24, got {out}')
    return out


def sid_on(sp: dict) -> bool:
    return sp['levels'] > 0 or bool(sp['items'])


class SemanticIdInput(nn.Module):
    def __init__(self, d: int, levels: int, k: int, dim: int, vocab: int, prefix_bits: int = 20, seed: int = INIT_SEED):
        """d: the ranker's item-vector width (the output). vocab: V > 0 adds the item table (V + 1 rows); 0 = codes only.
        levels 0 with vocab > 0 = the item table only."""
        super().__init__()
        if levels < 0 or vocab < 0 or (levels == 0 and vocab == 0):
            raise ValueError(f'SemanticIdInput needs levels > 0 or vocab > 0, got levels {levels}, vocab {vocab}')
        self.levels, self.k, self.dim, self.vocab, self.prefix_bits = levels, k, dim, vocab, prefix_bits
        sizes = [k + 1, k * k + 1] + [2**prefix_bits + 1] * max(levels - 2, 0)
        state = torch.random.get_rng_state()
        self.tables = nn.ModuleList([nn.Embedding(n, dim, padding_idx=0) for n in sizes[:levels]])
        self.items = nn.Embedding(vocab + 1, dim, padding_idx=0) if vocab else None
        n_in = dim * (levels + (1 if vocab else 0))
        self.proj = nn.Linear(n_in, d)
        torch.random.set_rng_state(state)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for t in list(self.tables) + ([self.items] if self.items is not None else []):
                t.weight.copy_(torch.randn(t.weight.shape, generator=g) * 0.02)
                t.weight[0].zero_()
            self.proj.weight.zero_()
            self.proj.bias.zero_()

    def spec(self) -> dict:
        return {
            'levels': self.levels,
            'k': self.k,
            'dim': self.dim,
            'vocab': self.vocab,
            'prefix_bits': self.prefix_bits,
        }

    def table_indices(self, codes: torch.Tensor) -> list[torch.Tensor]:
        """codes [..., L] long, 0 = missing, 1..K = code + 1 -> per level the row of its table (0 where any code of the prefix is missing)."""
        out, prefix, present = [], None, None
        for l in range(self.levels):
            c = codes[..., l]
            ok = c > 0 if present is None else present & (c > 0)
            raw = c - 1
            prefix = raw if prefix is None else prefix * self.k + raw
            if l == 0:
                idx = raw
            elif l == 1:
                idx = prefix
            else:
                idx = (prefix * HASH_MUL + HASH_ADD) % (2**self.prefix_bits)
            out.append(torch.where(ok, idx + 1, torch.zeros_like(idx)))
            present = ok
        return out

    def forward(self, codes: torch.Tensor | None, items: torch.Tensor | None) -> torch.Tensor:
        """codes [B, L, levels] long (0 = missing), items [B, L] long (0 = cold) -> [B, L, d], zero at init."""
        parts = []
        if self.levels:
            if codes is None or codes.shape[-1] != self.levels:
                raise ValueError(
                    f'the batch carries no codes for {self.levels} levels (FeedBatcher(sid=True) on a store with attach_sid)'
                )
            parts += [t(i) for t, i in zip(self.tables, self.table_indices(codes))]
        if self.items is not None:
            if items is None:
                raise ValueError('the batch carries no item indices (FeedBatcher(sid=True) on a store with attach_sid)')
            parts.append(self.items(items.clamp(min=0, max=self.vocab)))
        return self.proj(torch.cat(parts, -1))


__all__ = ['INIT_SEED', 'SID_DEFAULTS', 'SemanticIdInput', 'sid_hparams', 'sid_on']
