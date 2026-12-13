"""Packed split: per-feed and per-candidate arrays written by the packing stage."""

import json
from pathlib import Path

import numpy as np


class PackedSplit:
    """Read-only view of <packed>/<name>. Arrays are memory-mapped and loaded on demand.

    Per feed: n_cand, n_hist, user_id, timestamp, feed_id.
    Per candidate (concatenated over feeds): c_item, c_y (val only).
    Per history event: h_item.
    c_off / h_off are the feed boundaries inside the concatenated arrays.
    """

    def __init__(self, packed_root, name):
        self.name = name
        self.dir = Path(packed_root) / name
        self.keys = [
            k for k in json.loads((self.dir / "meta.json").read_text()) if k != "feeds"
        ]
        self._arrays = {}
        self.n_cand = np.asarray(self["n_cand"])
        self.n_hist = np.asarray(self["n_hist"])
        self.c_off = np.concatenate([[0], np.cumsum(self.n_cand, dtype=np.int64)])
        self.h_off = np.concatenate([[0], np.cumsum(self.n_hist, dtype=np.int64)])

    def __getitem__(self, key):
        if key not in self._arrays:
            if key not in self.keys:
                raise KeyError(f"{key} is not in packed split {self.name}")
            self._arrays[key] = np.load(self.dir / f"{key}.npy", mmap_mode="r")
        return self._arrays[key]

    def __len__(self):
        return len(self.n_cand)

    @property
    def rows(self):
        return int(self.c_off[-1])

    def candidate_feed_ids(self):
        return np.repeat(np.asarray(self["feed_id"]), self.n_cand)
