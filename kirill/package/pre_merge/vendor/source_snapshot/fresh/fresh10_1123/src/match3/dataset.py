"""Плоские массивы на GPU, а при малой памяти GPU (L4) — на CPU. Границы лент и порядок строк задаются M и H."""

import json
from itertools import chain

import numpy as np
import torch

from settings import (
    FEATURES,
    FLAT,
    GPU_STORAGE_BYTES,
    OWN_FEATURES,
    RAW,
    ROOT,
    TOKEN_BUDGET,
)


# Таблица пар links (fresh8/src/matching/links.py): ключ пары объявлений, первый день совместного появления.
LINK_SLOTS = 1 << 25
ITEM_BITS = 27
PAIR_BITS = 2 * ITEM_BITS
HASH_MULTIPLIER = 6_364_136_223_846_793_005
LINK_DEPTH = 32


class FeedDataset:
    def __init__(
        self,
        name: str,
        extra_inputs: tuple[str, ...] = (),
        teacher: str = "",
        statistics: str = "",
    ) -> None:
        large_gpu = torch.cuda.get_device_properties(0).total_memory > GPU_STORAGE_BYTES
        self.device = "cuda" if large_gpu else "cpu"
        folder = FLAT / name
        self.length = np.load(folder / "M.npy")
        self.history = np.load(folder / "H.npy")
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
        self.vectors = torch.as_tensor(vectors, device=self.device)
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
        source = ROOT / "data" / statistics if statistics else FEATURES
        values = np.load(source / f"{name}.npy", mmap_mode="r")[:candidates]
        self.columns["c_statistics"] = torch.as_tensor(values, device=self.device)
        self.extra_inputs = extra_inputs
        for field in extra_inputs:
            if field == "links":
                self.add_links(name, candidates, events)
                continue
            source = (
                OWN_FEATURES / field.removeprefix("own_")
                if field.startswith("own_")
                else FEATURES / field
            )
            values = np.load(source / f"{name}.npy", mmap_mode="r")[:candidates]
            self.columns["c_" + field] = torch.as_tensor(values, device=self.device)
        self.users = torch.as_tensor(
            np.load(folder / "user_emb.npy", mmap_mode="r"), device=self.device
        )
        if teacher and name == "train":
            logits = np.load(ROOT / "data" / teacher, mmap_mode="r")[:candidates, 0]
            self.columns["c_teacher"] = torch.as_tensor(
                np.ascontiguousarray(logits), device=self.device
            )

    def add_links(self, name: str, candidates: int, events: int) -> None:
        """Объявления кандидатов и истории, таблица пар другой половины пользователей и день ленты от начала train."""
        folder = FLAT / name
        self.columns["c_item_id"] = torch.as_tensor(
            np.load(folder / "c_item_id.npy", mmap_mode="r")[:candidates],
            device=self.device,
        )
        self.columns["h_item_id"] = torch.as_tensor(
            np.load(folder / "h_item_id.npy", mmap_mode="r")[:events],
            device=self.device,
        )
        self.link_table = torch.as_tensor(
            np.load(FEATURES / "links/table.npy"), device="cuda"
        )
        origin = np.load(FEATURES / "links/origin.npy").item()
        self.day = torch.as_tensor(
            np.load(folder / "ts.npy") // 86_400 - origin, device="cuda"
        )
        self.partition = torch.as_tensor(
            1 - np.load(folder / "user_id.npy") % 2, device="cuda"
        )

    def link_features(
        self, batch: dict[str, torch.Tensor], feeds: torch.Tensor
    ) -> torch.Tensor:
        """Совместные появления кандидата с 32 свежими событиями истории у других пользователей в прошлые дни."""
        left = batch["c_item_id"][:, :, None].long()
        right = batch["h_item_id"][:, None, :LINK_DEPTH].long()
        key = (torch.minimum(left, right) << ITEM_BITS) | torch.maximum(left, right)
        mixed = (key ^ (key >> 21)) * HASH_MULTIPLIER
        slot = (mixed >> (64 - 25)) & (LINK_SLOTS - 1)
        record = self.link_table[
            slot + self.partition[feeds, None, None].long() * LINK_SLOTS
        ]
        age = self.day[feeds, None, None] - (record >> PAIR_BITS)
        history_mask = batch["h_mask"][:, None, :LINK_DEPTH]
        hit = ((record & ((1 << PAIR_BITS) - 1)) == key) & (age >= 1) & history_mask
        recent = torch.arange(right.shape[-1], device=right.device)
        click = (batch["h_etype"][:, None, :LINK_DEPTH] == 1) & (
            batch["h_esrc"][:, None, :LINK_DEPTH] == 1
        )
        same = batch["c_cat"][:, :, None] == batch["h_cat"][:, None, :LINK_DEPTH]
        return torch.stack(
            (
                hit.sum(-1).log1p(),
                (hit & click).sum(-1).log1p(),
                (hit & same).sum(-1).log1p(),
                (hit & (recent < 8)).any(-1),
                (hit / (1 + recent)).sum(-1),
                (hit * age.clamp(0, 32)).amax(-1) / 16,
            ),
            -1,
        )

    def batches(
        self, epoch: int, seed: int, token_budget: int = TOKEN_BUDGET
    ) -> list[np.ndarray]:
        random = np.random.default_rng(seed + epoch)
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
            for field in self.columns:
                if field.startswith(prefix):
                    columns[field] = self.columns[field][rows]
            keys = columns[prefix + "emb"]
            valid = mask & (keys >= 0)
            lookup = keys.clamp_min(0).long().to(self.vectors.device)
            columns[prefix + "content"] = self.vectors[lookup].to(
                feeds.device
            ) * valid.unsqueeze(-1)
        columns["numeric"] = torch.stack(
            [columns[field] for field in ("c_f1", "c_f2", "c_f3", "c_f4", "c_f5")], -1
        )
        result = {
            field: values.to("cuda", non_blocking=True)
            for field, values in columns.items()
        }
        if "links" in self.extra_inputs:
            result["c_links"] = self.link_features(result, feeds.to("cuda"))
        return result

    def check_coverage(self, batches: list[np.ndarray]) -> None:
        seen = np.bincount(
            np.fromiter(chain.from_iterable(batches), dtype=np.int64),
            minlength=len(self.length),
        )
        if not np.all(seen == 1):
            raise ValueError("Каждая лента должна встретиться ровно один раз")
