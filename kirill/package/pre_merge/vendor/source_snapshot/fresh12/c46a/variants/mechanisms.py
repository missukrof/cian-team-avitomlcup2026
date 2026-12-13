"""Альтернативные механизмы ранжирования для протокола C."""

import torch
from torch import Tensor, nn


class PairwiseClick(nn.Module):
    """Вероятность победы кандидата над равномерно выбранным другим кандидатом ленты."""

    def __init__(self, width: int, pair_width: int = 16) -> None:
        super().__init__()
        self.left = nn.Linear(width, pair_width, bias=False)
        self.right = nn.Linear(width, pair_width, bias=False)
        self.scale = pair_width**-0.5

    def forward(self, context: Tensor, scores: Tensor, valid: Tensor) -> Tensor:
        dot = torch.bmm(self.left(context), self.right(context).transpose(1, 2)).float()
        comparison = (dot - dot.transpose(1, 2)) * self.scale
        click = scores[..., 0]
        wins = torch.sigmoid(click.unsqueeze(2) - click.unsqueeze(1) + comparison)
        # Собственная пара занимает ровно половину победы у каждого реального кандидата.
        opponents = valid.sum(dim=1, keepdim=True) - 1
        mean_win = ((wins * valid.unsqueeze(1)).sum(dim=2) - 0.5) / opponents.clamp_min(
            1
        )
        score = torch.where(
            valid & (opponents > 0), torch.logit(mean_win, eps=1e-6), click
        )
        return torch.stack([score, scores[..., 1]], dim=-1)


def pool_history_series(
    memory: Tensor, valid: Tensor, categories: Tensor
) -> tuple[Tensor, Tensor]:
    """Среднее событий серии хранится на месте самого свежего события серии."""
    starts = valid.clone()
    starts[:, 1:] &= ~valid[:, :-1] | (categories[:, 1:] != categories[:, :-1])
    series = (starts.long().cumsum(dim=1) - 1).clamp_min(0)
    history = memory[:, 1:]
    indices = series.unsqueeze(-1).expand_as(history)
    totals = torch.zeros_like(history).scatter_add(
        1, indices, history * valid.unsqueeze(-1)
    )
    counts = torch.zeros_like(valid, dtype=history.dtype).scatter_add(
        1, series, valid.to(history.dtype)
    )
    means = totals / counts.clamp_min(1).unsqueeze(-1)
    pooled = torch.cat([memory[:, :1], means.gather(1, indices)], dim=1)
    mask = torch.cat([torch.ones_like(valid[:, :1]), starts], dim=1)
    return pooled, mask
