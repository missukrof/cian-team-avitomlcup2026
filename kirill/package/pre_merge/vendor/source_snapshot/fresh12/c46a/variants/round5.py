"""Цели обучения по частично открытому набору кликов и скрытому профилю."""

import logging
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.functional import cosine_similarity, normalize


if TYPE_CHECKING:
    from nn6 import Ranker, Split


LOGGER = logging.getLogger(__name__)
PROFILE_BATCH = 384


def revealed_clicks(clicked: Tensor, valid: Tensor, seed: int) -> Tensor:
    """Открыть половину позитивов в случайной половине многокликовых лент."""
    generator = torch.Generator(device=clicked.device).manual_seed(seed)
    positive = clicked.gt(0) & valid
    chosen = (
        torch.rand((len(clicked), 1), device=clicked.device, generator=generator) < 0.5
    )
    priority = torch.rand(clicked.shape, device=clicked.device, generator=generator)
    rank = priority.masked_fill(~positive, 2).argsort(dim=1).argsort(dim=1)
    return chosen & positive & (rank < positive.sum(dim=1, keepdim=True) // 2)


def profile_rows(
    profiles: np.ndarray, users: np.ndarray, selected: np.ndarray
) -> np.ndarray:
    """Исключить нулевые профили и векторы, общие у разных пользователей обучающей части."""
    vectors = np.ascontiguousarray(profiles[selected])
    row_type = np.dtype((np.void, vectors.dtype.itemsize * vectors.shape[1]))
    unique, inverse = np.unique(vectors.view(row_type).ravel(), return_inverse=True)
    inverse = inverse.ravel()
    owners = users[selected]
    least = np.full(len(unique), np.iinfo(owners.dtype).max, dtype=owners.dtype)
    greatest = np.full(len(unique), np.iinfo(owners.dtype).min, dtype=owners.dtype)
    np.minimum.at(least, inverse, owners)
    np.maximum.at(greatest, inverse, owners)
    return selected[(least[inverse] == greatest[inverse]) & vectors.any(axis=1)]


def history_batch(split: "Split", rows: np.ndarray) -> tuple[Tensor, Tensor, Tensor]:
    """Прочитать только события до показа и соответствующие им векторы объявлений."""
    device = split.dev
    lengths = np.minimum(split.H[rows], split.hmax)
    columns = np.arange(max(1, int(lengths.max())))
    valid = columns[None, :] < lengths[:, None]
    source = (split.hoff[rows, None] + columns)[valid]
    indices = np.full(valid.shape, -1, dtype=np.int64)
    indices[valid] = split.hemb[source]
    packed = np.zeros(valid.shape, dtype=np.int64)
    packed[valid] = (
        split.hcat[source].astype(np.int64)
        | (split.het[source].astype(np.int64) << 8)
        | (split.hes[source].astype(np.int64) << 16)
    )
    item_rows = torch.as_tensor(indices, device=split.E.device)
    content = normalize(split.E[item_rows.clamp_min(0)].to(device).float(), dim=-1)
    content = content * (item_rows >= 0).to(device).unsqueeze(-1)
    return (
        content,
        torch.as_tensor(packed, device=device),
        torch.as_tensor(valid, device=device),
    )


def pretrain_profile(
    model: "Ranker",
    split: "Split",
    selected: np.ndarray,
    users: np.ndarray,
    seed: int,
    out: Path,
) -> None:
    """Один проход по подходящим историям из той же выборки, без кандидатов и меток клика."""
    rows = profile_rows(split.ue, users, selected)
    rows = rows[split.H[rows] > 0]
    if not len(rows):
        raise ValueError("В обучающей выборке нет историй с индивидуальным профилем.")
    order = np.random.default_rng(seed).permutation(rows)
    decoder = nn.Linear(model.d, split.ue.shape[1]).to(split.dev)
    parameters = list(
        chain.from_iterable(part.parameters() for part in model.history_parts())
    )
    optimizer = torch.optim.AdamW(
        [*parameters, *decoder.parameters()], lr=5e-4, weight_decay=0.02
    )
    LOGGER.info("profile train rows=%d selected=%d", len(rows), len(selected))
    model.train()
    for start in range(0, len(order), PROFILE_BATCH):
        batch = order[start : start + PROFILE_BATCH]
        content, packed, valid = history_batch(split, batch)
        target = torch.as_tensor(split.ue[batch], device=split.dev).float()
        with torch.autocast(
            device_type=content.device.type,
            dtype=torch.bfloat16,
            enabled=content.is_cuda,
        ):
            events = model.history_tokens(content, packed)
            hidden_user = torch.zeros_like(events[:, :1])
            memory = model.hin(torch.cat([hidden_user, events], dim=1))
            mask = torch.cat([torch.ones_like(valid[:, :1]), valid], dim=1)[
                :, None, None, :
            ]
            for layer in model.hl:
                memory = layer(memory, mask)
            prediction = decoder(memory[:, 0]).float()
        loss = 1 - cosine_similarity(prediction, target, dim=1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_([*parameters, *decoder.parameters()], 1.0)
        optimizer.step()
        if start % (PROFILE_BATCH * 200) == 0:
            LOGGER.info(
                "profile rows=%d/%d loss=%.6f",
                start + len(batch),
                len(order),
                loss.item(),
            )
    parts = model.history_parts()
    weights = {
        name: part.state_dict()
        for name, part in model.named_children()
        if part in parts
    }
    torch.save(weights, out / "history_pretrain.pt")
    LOGGER.info("profile pretraining complete, rows=%d", len(order))
