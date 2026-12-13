"""Дискретное содержание и обучающие метки соседей кликнутых объявлений."""

import torch
from torch import Tensor, nn
from torch.nn.functional import normalize


class SignTokens(nn.Module):
    """Восемь знаков выбирают токен в отдельном словаре каждой группы координат."""

    offsets: Tensor
    bit_weights: Tensor

    def __init__(self, width: int) -> None:
        super().__init__()
        self.bits = 8
        self.groups = 128 // self.bits
        if width % self.groups:
            raise ValueError("Ширина представления должна делиться на число групп.")
        vocabulary = 2**self.bits
        self.embedding = nn.Embedding(self.groups * vocabulary, width // self.groups)
        self.register_buffer(
            "bit_weights", 2 ** torch.arange(self.bits, dtype=torch.int16)
        )
        self.register_buffer("offsets", torch.arange(self.groups) * vocabulary)

    def forward(self, content: Tensor) -> Tensor:
        blocks = content.reshape(*content.shape[:-1], self.groups, self.bits)
        codes = ((blocks > 0) * self.bit_weights).sum(dim=-1) + self.offsets
        tokens = self.embedding(codes).flatten(start_dim=-2)
        return tokens * content.ne(0).any(dim=-1, keepdim=True)


def semantic_position_target(
    content: Tensor, clicked: Tensor, valid: Tensor, position: Tensor
) -> Tensor:
    """Распределить половину позиционной цели между некликнутыми соседями центроида кликов."""
    position_mass = valid / (1 + position)
    position_target = position_mass / position_mass.sum(dim=1, keepdim=True).clamp_min(
        1e-12
    )
    observed = valid & content.ne(0).any(dim=-1)
    positive = observed & clicked.gt(0)
    neighbors = observed & clicked.eq(0)
    center = (content * positive.unsqueeze(-1)).sum(dim=1)
    similarity = torch.bmm(content, normalize(center, dim=-1).unsqueeze(-1)).squeeze(-1)
    temperature = 0.10
    logits = (similarity / temperature).masked_fill(~neighbors, -1e4)
    neighbor_target = logits.softmax(dim=1) * neighbors
    usable = center.norm(dim=-1, keepdim=True).gt(1e-8) & neighbors.any(
        dim=1, keepdim=True
    )
    return torch.where(
        usable, (position_target + neighbor_target) * 0.5, position_target
    )
