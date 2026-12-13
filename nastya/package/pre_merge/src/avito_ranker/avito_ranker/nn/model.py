from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .histories import N_CATS, N_SOURCES, N_TYPES


class HistoryEncoder(nn.Module):
    def __init__(
        self,
        emb_dim: int = 128,
        d: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        max_len: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d, self.max_len = d, max_len
        self.item_proj = nn.Linear(emb_dim, d)
        self.type_emb = nn.Embedding(N_TYPES, d)
        self.source_emb = nn.Embedding(N_SOURCES, d)
        self.cat_emb = nn.Embedding(N_CATS, d)
        self.pos_emb = nn.Embedding(max_len, d)

        nn.init.xavier_uniform_(self.item_proj.weight)
        for emb in (self.type_emb, self.source_emb, self.cat_emb, self.pos_emb):
            nn.init.normal_(emb.weight, std=0.02)
        self.in_norm = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(
            d, n_heads, dim_feedforward=4 * d, dropout=dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d)
        self.log_tau = nn.Parameter(torch.tensor(-2.3))

    @staticmethod
    def normalise(e: torch.Tensor) -> torch.Tensor:
        return F.normalize(e.float(), dim=-1)

    def item_tower(self, e: torch.Tensor) -> torch.Tensor:
        """Normalised embeddings [..., emb_dim] -> unit vectors [..., d]."""
        return F.normalize(self.item_proj(e), dim=-1)

    def tokens(self, e: torch.Tensor, etype: torch.Tensor, source: torch.Tensor, cat: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(e.shape[1], device=e.device)
        x = (
            self.item_proj(e)
            + self.type_emb(etype)
            + self.source_emb(source)
            + self.cat_emb(cat)
            + self.pos_emb(pos)[None]
        )
        return self.in_norm(x)

    def forward(
        self, e: torch.Tensor, etype: torch.Tensor, source: torch.Tensor, cat: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        B, L, _ = e.shape
        x = self.tokens(e, etype, source, cat)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=e.device), diagonal=1)

        key_pad = ~valid
        key_pad = key_pad & ~(torch.arange(L, device=e.device)[None] == L - 1)
        h = self.encoder(x, mask=causal, src_key_padding_mask=key_pad)
        return F.normalize(self.out_norm(h), dim=-1)

    def user_vectors(self, e, etype, source, cat, valid) -> torch.Tensor:
        """State at the most recent event: [B, d]; zero vector for an empty history."""
        h = self.forward(e, etype, source, cat, valid)[:, -1]
        return h * valid[:, -1:].float()

    def infonce(
        self,
        states: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor,
        n_neg: int,
        target_tok: torch.Tensor,
        gen: torch.Generator | None = None,
    ) -> torch.Tensor:
        N = states.shape[0]
        n_neg = min(n_neg, N)
        pool = torch.randint(0, N, (n_neg,), device=states.device, generator=gen)
        pos_logit = (states * targets).sum(-1, keepdim=True)
        neg_logit = states @ targets[pool].T
        same = target_tok[:, None] == target_tok[pool][None]
        neg_logit = neg_logit.masked_fill(same, -1e4)
        logits = torch.cat([pos_logit, neg_logit], 1) / self.log_tau.exp()
        loss = F.cross_entropy(logits, torch.zeros(N, dtype=torch.long, device=states.device), reduction='none')
        return (loss * weights).sum() / weights.sum()
