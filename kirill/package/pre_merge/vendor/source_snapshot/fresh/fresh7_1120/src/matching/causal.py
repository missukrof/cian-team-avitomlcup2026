"""Признаки объявления по показам train не позднее чем за три календарных дня до ленты."""

import logging
import sys
from collections.abc import Iterator

import numpy as np
from settings import FEATURES, FLAT, SEED


logger = logging.getLogger(__name__)


def candidate_rows(feeds: np.ndarray, offsets: np.ndarray) -> Iterator[np.ndarray]:
    for start in range(0, len(feeds), 4096):
        subset = feeds[start : start + 4096]
        lengths = offsets[subset + 1] - offsets[subset]
        starts = offsets[subset] - (lengths.cumsum() - lengths)
        yield starts.repeat(lengths) + np.arange(lengths.sum())


def build_features(multigap: bool = False) -> None:
    splits = ("train", "val", "test")
    days = {name: np.load(FLAT / name / "ts.npy") // 86_400 for name in splits}
    offsets = {
        name: np.r_[0, np.load(FLAT / name / "M.npy").cumsum()] for name in splits
    }
    items = {
        name: np.load(FLAT / name / "c_item_id.npy", mmap_mode="r") for name in splits
    }
    clicks = np.load(FLAT / "train/c_target.npy", mmap_mode="r")
    positions = np.load(FLAT / "train/c_pos.npy", mmap_mode="r")
    size = 1 + max(int(column.max()) for column in items.values())
    counts = np.zeros(size, dtype=np.int32)
    clicked = np.zeros_like(counts)
    exposure = np.zeros(size, dtype=np.float32)
    cutoffs = {name: dates - 3 for name, dates in days.items()}
    folder = FEATURES
    if multigap:
        folder = FEATURES / "multigap"
        gaps = np.random.default_rng(SEED).choice(
            [3, 5, 7, 10], size=len(days["train"])
        )
        cutoffs["train"] = days["train"] - gaps
        for name in ("val", "test"):
            if days[name].min() <= days["train"].max():
                raise ValueError("Период проверки пересекается с обучением")
            cutoffs[name] = np.full_like(days[name], days["train"].max())
    folder.mkdir(exist_ok=True, parents=True)
    output = {
        name: np.lib.format.open_memmap(
            folder / f"{name}.tmp", "w+", np.float16, (len(items[name]), 3)
        )  # type: ignore[no-untyped-call]
        for name in splits
    }
    train_days = iter(np.unique(days["train"]).tolist())
    next_day = next(train_days)
    for day in np.unique(np.concatenate(list(cutoffs.values()))):
        while next_day <= day:
            feeds = np.flatnonzero(days["train"] == next_day)
            for rows in candidate_rows(feeds, offsets["train"]):
                keys = items["train"][rows]
                np.add.at(counts, keys, 1)
                np.add.at(clicked, keys, clicks[rows])
                np.add.at(
                    exposure,
                    keys,
                    1 / np.sqrt(1.0 + positions[rows].astype(np.float32)),
                )
            next_day = next(train_days, np.inf)
        for name in splits:
            for rows in candidate_rows(
                np.flatnonzero(cutoffs[name] == day), offsets[name]
            ):
                keys = items[name][rows]
                views = counts[keys]
                exposed = exposure[keys]
                output[name][rows, 0] = np.log1p(views)
                output[name][rows, 1] = np.log(
                    (clicked[keys] + 0.5) / (exposed + 5)
                ) + np.log(10)
                output[name][rows, 2] = (exposed + 1) / (views + 4)
        logger.info("День %d записан", day)
    for name, array in output.items():
        array.flush()
        (folder / f"{name}.tmp").replace(folder / f"{name}.npy")
    logger.info("CAUSAL_DONE")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    build_features(multigap=sys.argv[1:] == ["multigap"])
