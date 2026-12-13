from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import re

NUM_EMB_MODES = ('linear', 'ple', 'plr', 'tokens')
NUM_EMB_DEFAULTS = {
    'num_emb': 'linear',
    'num_bins': 32,
    'num_dim': 16,
    'num_sigma': 1.0,
    'tok_dim': 64,
    'tok_layers': 1,
    'tok_heads': 4,
}


FEATURE_GROUPS = (
    ('position', r'^pos_rel$'),
    ('item', r'^(f\d(_pct|_z)?|item_norm|emb_missing)$'),
    ('user_item', r'^(cos_ui|dot_ui)'),
    ('feed', r'^(M|cos_feed_centroid|feed_cat_cnt|feed_cat_share)$'),
    ('hist_event_types', r'^(hist_cat_et\d+|hist_et1_cnt)$'),
    ('hist_category', r'^(hist_|cat_recency$|cat_longest_run$)'),
    ('hist_similarity_norm', r'^emb_hist.*_(pct|z|gap)$'),
    ('hist_similarity', r'^(emb_hist|sim_recency$)'),
    ('session', r'^(sess|emb_sess)'),
)


def feature_groups(names: list[str]) -> list[tuple[str, list[int]]]:
    groups: dict[str, list[int]] = {g: [] for g, _ in FEATURE_GROUPS}
    groups['other'] = []
    for i, n in enumerate(names):
        g = next((g for g, rx in FEATURE_GROUPS if re.search(rx, n)), 'other')
        groups[g].append(i)
    return [(g, idx) for g, idx in groups.items() if idx]


class PiecewiseLinearEmbedding(nn.Module):
    def __init__(self, n_features: int, n_bins: int = 32, emb_dim: int = 16):
        super().__init__()
        if n_bins < 2:
            raise ValueError('n_bins must be >= 2')
        self.n_features, self.n_bins, self.emb_dim = n_features, n_bins, emb_dim
        bound = 1.0 / math.sqrt(n_bins)
        self.weight = nn.Parameter(torch.empty(n_features, n_bins, emb_dim).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(n_features, emb_dim).uniform_(-bound, bound))

    def bins(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u = x.float().clamp(0.0, 1.0) * self.n_bins
        k = u.floor().clamp(max=self.n_bins - 1)
        return k.long(), u - k

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """The explicit [..., F, T] encoding (reference for tests and inspection; forward() does not build it)."""
        k, w = self.bins(x)
        j = torch.arange(self.n_bins, device=x.device)
        enc = (j < k.unsqueeze(-1)).float()
        return enc.scatter(-1, k.unsqueeze(-1), w.unsqueeze(-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.n_features:
            raise ValueError(f'expected {self.n_features} features, got {x.shape[-1]}')
        k, w = self.bins(x)
        T, n_f = self.n_bins, self.n_features
        row = k + torch.arange(n_f, device=x.device) * T
        prefix = (torch.cumsum(self.weight, dim=1) - self.weight).reshape(n_f * T, -1)

        return (
            F.embedding(row, prefix)
            + w.unsqueeze(-1).to(self.weight.dtype) * F.embedding(row, self.weight.reshape(n_f * T, -1))
            + self.bias
        )


class PeriodicEmbedding(nn.Module):
    def __init__(self, n_features: int, n_freq: int = 16, emb_dim: int = 16, sigma: float = 1.0):
        super().__init__()
        if sigma <= 0:
            raise ValueError('sigma must be > 0')
        self.n_features = n_features
        self.freq = nn.Parameter(torch.randn(n_features, n_freq) * sigma)
        bound = 1.0 / math.sqrt(2 * n_freq)
        self.weight = nn.Parameter(torch.empty(n_features, 2 * n_freq, emb_dim).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(n_features, emb_dim).uniform_(-bound, bound))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.n_features:
            raise ValueError(f'expected {self.n_features} features, got {x.shape[-1]}')
        v = 2 * math.pi * x.float().unsqueeze(-1) * self.freq
        p = torch.cat([torch.sin(v), torch.cos(v)], -1)
        return torch.einsum('...fk,fke->...fe', p.to(self.weight.dtype), self.weight) + self.bias


class EmbeddedNumeric(nn.Module):
    def __init__(self, embed: nn.Module, n_features: int, emb_dim: int, d: int):
        super().__init__()
        self.embed = embed
        self.proj = nn.Linear(n_features * emb_dim, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = F.relu(self.embed(x))
        return F.gelu(self.proj(e.flatten(-2)))


TOKEN_CHUNK = 8192


class FeatureTokens(nn.Module):
    def __init__(
        self,
        names: list[str],
        d: int,
        num_bins: int = 32,
        num_dim: int = 16,
        tok_dim: int = 64,
        tok_layers: int = 1,
        tok_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        if tok_dim % tok_heads:
            raise ValueError(f'tok_dim {tok_dim} must be divisible by tok_heads {tok_heads}')
        if tok_layers < 1:
            raise ValueError('tok_layers must be >= 1')
        groups = feature_groups(names)
        self.n_features, self.group_names = len(names), [g for g, _ in groups]
        self.embed = PiecewiseLinearEmbedding(len(names), num_bins, num_dim)
        self.proj = nn.ModuleList([nn.Linear(len(idx) * num_dim, tok_dim) for _, idx in groups])
        for i, (_, idx) in enumerate(groups):
            self.register_buffer(f'idx_{i}', torch.tensor(idx, dtype=torch.long), persistent=False)
        self.type_emb = nn.Parameter(torch.empty(len(groups), tok_dim).normal_(std=0.02))
        self.norm = nn.LayerNorm(tok_dim)
        layer = nn.TransformerEncoderLayer(tok_dim, tok_heads, 4 * tok_dim, dropout, batch_first=True, norm_first=True)
        self.mixer = nn.TransformerEncoder(layer, tok_layers, enable_nested_tensor=False)
        self.out = nn.Linear(len(groups) * tok_dim, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.n_features:
            raise ValueError(f'expected {self.n_features} features, got {x.shape[-1]}')
        lead = x.shape[:-1]
        e = F.relu(self.embed(x.reshape(-1, self.n_features)))
        toks = torch.stack([p(e[:, getattr(self, f'idx_{i}')].flatten(1)) for i, p in enumerate(self.proj)], 1)
        t = self.norm(toks + self.type_emb)
        n = t.shape[0]

        h = (
            self.mixer(t)
            if n <= TOKEN_CHUNK
            else torch.cat([self.mixer(t[i : i + TOKEN_CHUNK]) for i in range(0, n, TOKEN_CHUNK)])
        )
        return F.gelu(self.out(h.flatten(1))).reshape(*lead, -1)


def numeric_input(
    n_in: int,
    d: int,
    num_emb: str = 'linear',
    num_bins: int = 32,
    num_dim: int = 16,
    num_sigma: float = 1.0,
    names: list[str] | None = None,
    tok_dim: int = 64,
    tok_layers: int = 1,
    tok_heads: int = 4,
    dropout: float = 0.1,
) -> nn.Module:
    if num_emb == 'linear':
        return nn.Sequential(nn.Linear(n_in, d), nn.GELU())
    if num_emb == 'ple':
        return EmbeddedNumeric(PiecewiseLinearEmbedding(n_in, num_bins, num_dim), n_in, num_dim, d)
    if num_emb == 'plr':
        return EmbeddedNumeric(PeriodicEmbedding(n_in, num_bins, num_dim, num_sigma), n_in, num_dim, d)
    if num_emb == 'tokens':
        if names is None or len(names) != n_in:
            raise ValueError(
                f'num_emb tokens needs the {n_in} input feature names (got {None if names is None else len(names)})'
            )
        return FeatureTokens(names, d, num_bins, num_dim, tok_dim, tok_layers, tok_heads, dropout)
    raise ValueError(f'num_emb must be one of {NUM_EMB_MODES}, got {num_emb!r}')


def num_emb_hparams(hp: dict) -> dict:
    """Numeric-input settings recorded in a checkpoint; checkpoints written before the option are linear."""
    return {k: hp.get(k, v) for k, v in NUM_EMB_DEFAULTS.items()}


__all__ = [
    'FEATURE_GROUPS',
    'NUM_EMB_DEFAULTS',
    'NUM_EMB_MODES',
    'TOKEN_CHUNK',
    'EmbeddedNumeric',
    'FeatureTokens',
    'PeriodicEmbedding',
    'PiecewiseLinearEmbedding',
    'feature_groups',
    'num_emb_hparams',
    'numeric_input',
]
