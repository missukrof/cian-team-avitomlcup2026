"""Сходство содержания по типам событий и контекстная оценка объявления внутри ленты."""

import torch
from settings import HEADS, WIDTH
from torch import Tensor, nn
from torch.nn import functional


class Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        self.key_value = nn.Linear(WIDTH, 2 * WIDTH, bias=False)
        self.project = nn.Linear(WIDTH, WIDTH, bias=False)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, candidates: Tensor, memory: Tensor, mask: Tensor) -> Tensor:
        query = (
            self.query(self.norm(candidates)).unflatten(-1, (HEADS, -1)).transpose(1, 2)
        )
        key, value = self.key_value(memory).chunk(2, dim=-1)
        key = key.unflatten(-1, (HEADS, -1)).transpose(1, 2)
        value = value.unflatten(-1, (HEADS, -1)).transpose(1, 2)
        context = functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask[:, None, None, :]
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


def feed_forward() -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(WIDTH),
        nn.Linear(WIDTH, WIDTH * 2),
        nn.GELU(),
        nn.Dropout(0.18),
        nn.Linear(WIDTH * 2, WIDTH),
    )


class MatchingRanker(nn.Module):
    def __init__(
        self,
        deep: bool = False,
        history_attention: bool = False,
        retrieval: bool = False,
        extra_inputs: tuple[str, ...] = (),
    ) -> None:
        super().__init__()
        self.category = nn.Embedding(128, WIDTH)
        self.action = nn.Embedding(4096, WIDTH)
        self.recency = nn.Embedding(32, WIDTH)
        self.user = nn.Linear(128, WIDTH)
        self.history_content = nn.Linear(128, WIDTH)
        self.neighbours = nn.Conv1d(
            WIDTH, WIDTH, kernel_size=5, padding=2, groups=WIDTH
        )
        self.history_norm = nn.LayerNorm(WIDTH)
        self.candidate = nn.Sequential(
            nn.Linear(128 * 2 + 26, WIDTH), nn.LayerNorm(WIDTH), nn.SiLU()
        )
        self.cross = Attention()
        depth = 3 if deep else 2
        self.competition = nn.ModuleList([Attention() for _ in range(depth)])
        self.interaction = nn.ModuleList([feed_forward() for _ in range(depth)])
        self.scores = nn.Sequential(
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, 128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 2),
        )

        self.repeated_cross = nn.ModuleList(
            [Attention() for _ in range(depth - 1)] if deep else []
        )
        self.cross_ffn = nn.ModuleList(
            [feed_forward() for _ in range(depth)] if deep else []
        )
        self.history_attention = Attention() if history_attention else None
        self.history_ffn = feed_forward() if history_attention else None
        self.extra_inputs = extra_inputs
        self.retrieval = nn.Linear(3 * 128, WIDTH, bias=False) if retrieval else None

        self.extra_projection = (
            nn.Sequential(
                nn.Linear(6 * len(extra_inputs), 96), nn.SiLU(), nn.Linear(96, WIDTH)
            )
            if extra_inputs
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
        if self.extra_projection is not None:
            extra = torch.cat(
                [batch["c_" + field] for field in self.extra_inputs], dim=-1
            )
            candidates = candidates + self.extra_projection(extra.float())
        if self.retrieval is not None:
            candidates = candidates + self.retrieval(
                retrieve_content(batch, similarity, content, history)
            )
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
        if self.history_attention is not None and self.history_ffn is not None:
            memory = self.history_attention(memory, memory, memory_mask)
            memory = memory + self.history_ffn(memory)
        candidates = self.cross(candidates, memory, memory_mask)
        for index, (attention, interaction) in enumerate(
            zip(self.competition, self.interaction)
        ):
            if self.cross_ffn:
                if index:
                    candidates = self.repeated_cross[index - 1](
                        candidates, memory, memory_mask
                    )
                candidates = candidates + self.cross_ffn[index](candidates)
            candidates = attention(candidates, candidates, mask)
            candidates = candidates + interaction(candidates)
        return self.scores(candidates).float()
