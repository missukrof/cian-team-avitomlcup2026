"""Первый день совместного появления двух объявлений у другого пользователя train."""

import logging

import numpy as np
from settings import FEATURES, FLAT


SLOTS = 1 << 25
ITEM_BITS = 27
PAIR_BITS = 2 * ITEM_BITS
HASH_MULTIPLIER = 6_364_136_223_846_793_005
MISSING = np.iinfo(np.int64).max


def add_pairs(
    table: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    days: np.ndarray,
    fold: np.ndarray,
    valid: np.ndarray,
) -> None:
    left, right = np.broadcast_arrays(first, second)
    valid = valid & (left != right) & (left >= 0) & (right >= 0)
    low = np.minimum(left, right)[valid].astype(np.int64)
    high = np.maximum(left, right)[valid].astype(np.int64)
    key = (low << ITEM_BITS) | high
    mixed = (key ^ (key >> 21)) * HASH_MULTIPLIER
    slot = (mixed >> (64 - 25)) & (SLOTS - 1)
    partitions = np.broadcast_to(fold, left.shape)[valid]
    dates = np.broadcast_to(days, left.shape)[valid]
    encoded = (dates.astype(np.int64) << PAIR_BITS) | key
    np.minimum.at(table, partitions * SLOTS + slot, encoded)


def build_links() -> None:
    folder = FLAT / "train"
    fields = ("M", "H", "h_item_id", "c_item_id", "user_id", "ts", "h_etype", "h_esrc")
    data = {key: np.load(folder / f"{key}.npy", mmap_mode="r") for key in fields}
    starts = np.r_[0, data["M"].cumsum()]
    events = np.r_[0, data["H"].cumsum()]
    days = data["ts"] // 86_400
    origin = days.min()
    table = np.full(2 * SLOTS, MISSING, dtype=np.int64)
    rng = np.random.default_rng(720)
    for start in range(0, len(days), 8192):
        feeds = np.arange(start, min(start + 8192, len(days)))
        feeds = feeds[data["user_id"][feeds] != 0]
        partition = (data["user_id"][feeds] % 2).astype(np.int64)
        date = days[feeds] - origin
        order = np.arange(32)
        valid = order < data["H"][feeds, None]
        rows = np.where(valid, events[feeds, None] + order, 0)
        past = data["h_item_id"][rows]
        for distance in (1, 2, 4):
            add_pairs(
                table,
                past[:, distance:],
                past[:, :-distance],
                date[:, None],
                partition[:, None],
                valid[:, distance:] & valid[:, :-distance],
            )
        columns = (rng.random((len(feeds), 8)) * data["M"][feeds, None]).astype(
            np.int64
        )
        exposed = data["c_item_id"][starts[feeds, None] + columns]
        for column in exposed.T:
            add_pairs(
                table,
                column[:, None],
                past[:, :12],
                date[:, None],
                partition[:, None],
                valid[:, :12] & (data["h_etype"][rows[:, :12]] == 1),
            )
    path = FEATURES / "links"
    path.mkdir(exist_ok=True)
    np.save(path / "table.tmp.npy", table)
    (path / "table.tmp.npy").replace(path / "table.npy")
    np.save(path / "origin.npy", np.asarray(days.min()))
    logging.getLogger(__name__).info(
        "LINKS_DONE occupied=%d", np.count_nonzero(table != MISSING)
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    build_links()
