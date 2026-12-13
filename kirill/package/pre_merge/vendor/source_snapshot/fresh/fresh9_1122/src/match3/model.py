"""Сходство содержания по типам событий и контекстная оценка объявления внутри ленты."""

import torch
from torch import Tensor, nn
from torch.nn import functional

from settings import INPUT_WIDTHS, Recipe


class Attention(nn.Module):
    def __init__(self, dropout: float, width: int, heads: int) -> None:
        super().__init__()
        self.dropout = dropout
        self.heads = heads
        self.query = nn.Linear(width, width, bias=False)
        self.key_value = nn.Linear(width, 2 * width, bias=False)
        self.project = nn.Linear(width, width, bias=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, candidates: Tensor, memory: Tensor, mask: Tensor) -> Tensor:
        query = (
            self.query(self.norm(candidates))
            .unflatten(-1, (self.heads, -1))
            .transpose(1, 2)
        )
        key, value = self.key_value(memory).chunk(2, dim=-1)
        key = key.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        value = value.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        context = functional.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=mask[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        return candidates + self.project(context.transpose(1, 2).flatten(2))


def match_features(batch: dict[str, Tensor], similarity: Tensor) -> Tensor:
    position = torch.arange(similarity.shape[-1], device=similarity.device)
    same_category = batch["c_cat"][:, :, None] == batch["h_cat"][:, None, :]
    observed = batch["h_mask"][:, None, :]
    click = (batch["h_etype"] == 1) & (batch["h_esrc"] == 1)
    evidence: list[Tensor] = []
    for pool in (
        observed,
        observed & click[:, None],
        observed & (position < 24),
        observed & same_category,
    ):
        count = pool.sum(-1)
        largest = similarity.masked_fill(~pool, -1).amax(-1)
        mean = (similarity * pool).sum(-1) / count.clamp_min(1)
        evidence.extend((largest, mean, count.float().log1p().expand_as(largest) / 5))
    return torch.stack(evidence, -1)


def retrieve_content(
    batch: dict[str, Tensor], similarity: Tensor, content: Tensor, history: Tensor
) -> Tensor:
    age = torch.arange(history.shape[1], device=history.device)
    logits = 12 * similarity.float() - 0.5 * torch.log1p(age / 8)
    clicks = (batch["h_etype"] == 1) & (batch["h_esrc"] == 1)
    neighbours: list[Tensor] = []
    for mask in (batch["h_mask"], batch["h_mask"] & clicks):
        weights = (
            logits.masked_fill(~mask[:, None], -10_000).softmax(-1) * mask[:, None]
        )
        neighbours.append(functional.normalize((weights @ history).float(), dim=-1))
    all_events, clicked = neighbours
    return torch.cat(
        (64 * content * all_events, 64 * content * clicked, 8 * (clicked - all_events)),
        dim=-1,
    )


def feed_forward(multiplier: int, width: int) -> nn.Sequential:
    hidden = width * multiplier
    return nn.Sequential(
        nn.LayerNorm(width),
        nn.Linear(width, hidden),
        nn.GELU(),
        nn.Dropout(0.18),
        nn.Linear(hidden, width),
    )


class MatchingRanker(nn.Module):
    def __init__(self, recipe: Recipe) -> None:
        super().__init__()
        width = recipe.width
        self.category = nn.Embedding(128, width)
        self.action = nn.Embedding(4096, width)
        self.recency = nn.Embedding(32, width)
        self.user = nn.Linear(128, width)
        self.history_content = nn.Linear(128, width)
        self.neighbours = nn.Conv1d(
            width, width, kernel_size=5, padding=2, groups=width
        )
        self.history_norm = nn.LayerNorm(width)
        self.candidate = nn.Sequential(
            nn.Linear(128 * 2 + 26, width), nn.LayerNorm(width), nn.SiLU()
        )
        self.cross = Attention(recipe.attention_dropout, width, recipe.heads)
        depth = 3
        self.competition = nn.ModuleList(
            [
                Attention(recipe.attention_dropout, width, recipe.heads)
                for _ in range(depth)
            ]
        )
        self.interaction = nn.ModuleList(
            [feed_forward(recipe.ffn_multiplier, width) for _ in range(depth)]
        )
        self.scores = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 2),
        )

        self.repeated_cross = nn.ModuleList(
            [
                Attention(recipe.attention_dropout, width, recipe.heads)
                for _ in range(depth - 1)
            ]
        )
        self.cross_ffn = nn.ModuleList(
            [feed_forward(recipe.ffn_multiplier, width) for _ in range(depth)]
        )
        self.retrieval = nn.Linear(3 * 128, width, bias=False)
        self.extra_inputs = recipe.extra_inputs
        extra_width = sum(INPUT_WIDTHS[field] for field in recipe.extra_inputs)
        self.extra = (
            nn.Sequential(nn.Linear(extra_width, 96), nn.SiLU(), nn.Linear(96, width))
            if extra_width
            else None
        )

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        content = functional.normalize(batch["c_content"].float(), dim=-1)
        history = functional.normalize(batch["h_content"].float(), dim=-1)
        user = functional.normalize(batch["user"].float(), dim=-1)[:, None]
        mask = batch["c_mask"]
        numbers = torch.nan_to_num(batch["numeric"])
        centered = (
            numbers
            - (numbers * mask[..., None]).sum(1, keepdim=True)
            / mask.sum(1)[:, None, None]
        )
        similarity = content @ history.transpose(1, 2)
        evidence = match_features(batch, similarity)
        scalars = torch.cat(
            (
                numbers,
                centered,
                batch["c_statistics"],
                evidence,
                (content * user).sum(-1, True),
            ),
            -1,
        )
        candidates = self.candidate(
            torch.cat((content * 8, content * user * 64, scalars), -1)
        )
        candidates = (
            candidates
            + self.category(batch["c_cat"].long().clamp_min(0))
            + self.user(user * 8)
        )
        candidates = candidates + self.retrieval(
            retrieve_content(batch, similarity, content, history)
        )
        if self.extra is not None:
            extra = torch.cat(
                [batch["c_" + field] for field in self.extra_inputs], dim=-1
            )
            candidates = candidates + self.extra(extra.float())
        position = torch.arange(history.shape[1], device=history.device)
        bucket = (4 * torch.log2(position + 1.0)).long().clamp_max(31)
        action = batch["h_etype"].long().clamp_min(0) * 64 + batch[
            "h_esrc"
        ].long().clamp_min(0)
        events = self.history_content(history * 8) + self.category(
            batch["h_cat"].long().clamp_min(0)
        )
        events = (events + self.recency(bucket) + self.action(action)) * batch[
            "h_mask"
        ][..., None]
        events = self.history_norm(
            events + self.neighbours(events.transpose(1, 2)).transpose(1, 2)
        )
        memory = torch.cat((self.user(user * 8), events), 1)
        memory_mask = functional.pad(batch["h_mask"], (1, 0), value=True)
        candidates = self.cross(candidates, memory, memory_mask)
        for index, (attention, interaction) in enumerate(
            zip(self.competition, self.interaction)
        ):
            if index:
                candidates = self.repeated_cross[index - 1](
                    candidates, memory, memory_mask
                )
            candidates = candidates + self.cross_ffn[index](candidates)
            candidates = attention(candidates, candidates, mask)
            candidates = candidates + interaction(candidates)
        return self.scores(candidates).float()
