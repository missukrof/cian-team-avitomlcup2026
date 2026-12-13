"""Плоские массивы хранятся на устройстве. Границы лент и порядок строк задаются M и H."""

import json
from itertools import chain

import numpy as np
import torch
from compact import COMPACT, SCREEN_FEEDS
from links import HASH_MULTIPLIER, ITEM_BITS, PAIR_BITS, SLOTS
from settings import FEATURES, FLAT, RAW, SEED, TOKEN_BUDGET


class FeedDataset:
    def __init__(
        self,
        name: str,
        limit: int | None = None,
        multigap: bool = False,
        extra_inputs: tuple[str, ...] = (),
        device: str = "cuda",
    ) -> None:
        self.device = device
        folder = FLAT / name
        self.name = name
        self.length = np.load(folder / "M.npy")[:limit]
        self.history = np.load(folder / "H.npy")[:limit]
        self.offsets = np.r_[0, self.length.cumsum()]
        self.history_offsets = np.r_[0, self.history.cumsum()]
        self.columns: dict[str, torch.Tensor] = {}
        self.starts = torch.as_tensor(self.offsets[:-1], device=self.device)
        self.history_starts = torch.as_tensor(
            self.history_offsets[:-1], device=self.device
        )
        candidates = int(self.offsets[-1])
        events = int(self.history_offsets[-1])
        content_folder = RAW / name / "item_embeddings"
        shape = tuple(json.loads((content_folder / "data.meta").read_text())["shape"])
        vectors = np.memmap(
            content_folder / "data.memmap", mode="r", dtype=np.int8, shape=shape
        )
        candidate_keys = np.load(folder / "c_emb.npy", mmap_mode="r")[:candidates]
        history_keys = np.load(folder / "h_emb.npy", mmap_mode="r")[:events]
        compact = name == "train" and limit == SCREEN_FEEDS
        if compact:
            candidate_keys = np.load(COMPACT / "c_emb.npy", mmap_mode="r")
            history_keys = np.load(COMPACT / "h_emb.npy", mmap_mode="r")
            vectors = np.load(COMPACT / "vectors.npy", mmap_mode="r")
            if len(candidate_keys) != candidates or len(history_keys) != events:
                raise ValueError("Словарь не соответствует выбранным лентам")
        elif limit is not None:
            unique = np.unique(np.concatenate((candidate_keys, history_keys)))
            unique = unique[unique >= 0]
            vectors = vectors[unique]
            candidate_keys = np.where(
                candidate_keys >= 0, unique.searchsorted(candidate_keys), -1
            ).astype("int32")
            history_keys = np.where(
                history_keys >= 0, unique.searchsorted(history_keys), -1
            ).astype("int32")
        self.vectors = torch.as_tensor(
            vectors, device="cpu" if compact else self.device
        )
        self.columns["c_emb"] = torch.as_tensor(candidate_keys, device=self.device)
        self.columns["h_emb"] = torch.as_tensor(history_keys, device=self.device)
        fields = [
            "c_cat",
            "c_f1",
            "c_f2",
            "c_f3",
            "c_f4",
            "c_f5",
            "h_cat",
            "h_etype",
            "h_esrc",
        ]
        fields.extend(["c_pos", "c_target"] if name == "train" else [])
        for field in fields:
            size = events if field.startswith("h_") else candidates
            values = np.load(folder / f"{field}.npy", mmap_mode="r")[:size]
            self.columns[field] = torch.as_tensor(values, device=self.device)
        feature_folder = FEATURES / "multigap" if multigap else FEATURES
        statistics = np.load(feature_folder / f"{name}.npy", mmap_mode="r")[:candidates]
        self.columns["c_statistics"] = torch.as_tensor(statistics, device=self.device)
        self.users = torch.as_tensor(
            np.load(folder / "user_emb.npy", mmap_mode="r")[:limit], device=self.device
        )

        self.extra_inputs = extra_inputs
        self.add_inputs(name, candidates, events, limit)

    def add_inputs(
        self, name: str, candidates: int, events: int, limit: int | None
    ) -> None:
        folder = FLAT / name
        device = "cpu" if limit == SCREEN_FEEDS else self.device
        for field in self.extra_inputs:
            if field == "links":
                for side, size in (("c_item_id", candidates), ("h_item_id", events)):
                    ids = np.load(folder / f"{side}.npy", mmap_mode="r")[:size]
                    self.columns[side] = torch.as_tensor(ids, device=device)
                table = np.load(FEATURES / "links/table.npy", mmap_mode="r")
                self.link_table = torch.as_tensor(table, device=self.device)
                origin = np.load(FEATURES / "links/origin.npy").item()
                self.day = torch.as_tensor(
                    np.load(folder / "ts.npy")[:limit] // 86_400 - origin,
                    device=self.device,
                )
                self.partition = torch.as_tensor(
                    1 - np.load(folder / "user_id.npy")[:limit] % 2, device=self.device
                )
            else:
                values = np.load(FEATURES / field / f"{name}.npy", mmap_mode="r")[
                    :candidates
                ]
                self.columns["c_" + field] = torch.as_tensor(values, device=device)

    def link_features(
        self, batch: dict[str, torch.Tensor], feeds: torch.Tensor
    ) -> torch.Tensor:
        left = batch["c_item_id"][:, :, None].long()
        right = batch["h_item_id"][:, None, :32].long()
        key = (torch.minimum(left, right) << ITEM_BITS) | torch.maximum(left, right)
        mixed = (key ^ (key >> 21)) * HASH_MULTIPLIER
        slot = (mixed >> (64 - 25)) & (SLOTS - 1)
        record = self.link_table[
            slot + self.partition[feeds, None, None].long() * SLOTS
        ]
        age = self.day[feeds, None, None] - (record >> PAIR_BITS)
        hit = (
            ((record & ((1 << PAIR_BITS) - 1)) == key)
            & (age >= 1)
            & batch["h_mask"][:, None, :32]
        )
        recent = torch.arange(right.shape[-1], device=right.device)
        rec_click = (batch["h_etype"][:, None, :32] == 1) & (
            batch["h_esrc"][:, None, :32] == 1
        )
        same = batch["c_cat"][:, :, None] == batch["h_cat"][:, None, :32]
        return torch.stack(
            (
                hit.sum(-1).log1p(),
                (hit & rec_click).sum(-1).log1p(),
                (hit & same).sum(-1).log1p(),
                (hit & (recent < 8)).any(-1),
                (hit / (1 + recent)).sum(-1),
                (hit * age.clamp(0, 32)).amax(-1) / 16,
            ),
            -1,
        )

    def batches(self, epoch: int, token_budget: int = TOKEN_BUDGET) -> list[np.ndarray]:
        random = np.random.default_rng(SEED + epoch)
        candidate_blocks = (self.length + 31) // 32
        history_blocks = (self.history + 31) // 32
        groups = candidate_blocks * 16 + history_blocks
        batches: list[np.ndarray] = []
        for key in np.unique(groups):
            indices = np.flatnonzero(groups == key)
            random.shuffle(indices)
            tokens = max(32, 32 * (int(key) // 16 + int(key) % 16))
            size = max(1, min(512, token_budget // tokens))
            batches.extend(
                indices[start : start + size] for start in range(0, len(indices), size)
            )
        random.shuffle(batches)
        return batches

    def batch(self, indices: np.ndarray) -> dict[str, torch.Tensor]:
        feeds = torch.as_tensor(indices, device=self.device)
        columns: dict[str, torch.Tensor] = {"user": self.users[feeds]}
        for prefix, lengths, offsets in (
            ("c_", self.length[indices], self.starts),
            ("h_", self.history[indices], self.history_starts),
        ):
            width = max(1, int(lengths.max()))
            position = torch.arange(width, device=self.device)[None, :]
            mask = position < torch.as_tensor(lengths, device=self.device)[:, None]
            rows = torch.where(mask, offsets[feeds, None] + position, 0)
            columns[prefix + "mask"] = mask
            compact = self.name == "train" and len(self.length) == SCREEN_FEEDS
            host_rows = rows.cpu() if self.extra_inputs and compact else rows
            for field in self.columns:
                if field.startswith(prefix):
                    column = self.columns[field]
                    columns[field] = column[
                        host_rows if column.device.type == "cpu" else rows
                    ].to(feeds.device)
            keys = columns[prefix + "emb"]
            valid = mask & (keys >= 0)
            lookup = keys.clamp_min(0).long().to(self.vectors.device)
            columns[prefix + "content"] = self.vectors[lookup].to(
                feeds.device
            ) * valid.unsqueeze(-1)
        if "links" in self.extra_inputs:
            columns["c_links"] = self.link_features(columns, feeds)
        columns["numeric"] = torch.stack(
            [columns[field] for field in ("c_f1", "c_f2", "c_f3", "c_f4", "c_f5")], -1
        )
        return columns

    def check_coverage(self, batches: list[np.ndarray]) -> None:
        seen = np.bincount(
            np.fromiter(chain.from_iterable(batches), dtype=np.int64),
            minlength=len(self.length),
        )
        if not np.all(seen == 1):
            raise ValueError("Каждая лента должна встретиться ровно один раз")
