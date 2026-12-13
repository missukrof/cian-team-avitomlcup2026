"""Общий словарь контента первых 1,2 млн лент. Исходные int8-векторы сохраняются точно."""

import json
import logging
from pathlib import Path

import numpy as np
from settings import FLAT, RAW, ROOT


SCREEN_FEEDS = 1_200_000
COMPACT = ROOT / "data" / "matching" / "screen_1200000"
CHUNK = 2_000_000
logger = logging.getLogger(__name__)


def build_dictionary(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    lengths = {"c_emb": "M", "h_emb": "H"}
    columns: dict[str, np.ndarray] = {}
    for name, length in lengths.items():
        end = int(np.load(FLAT / "train" / f"{length}.npy")[:SCREEN_FEEDS].sum())
        columns[name] = np.load(FLAT / "train" / f"{name}.npy", mmap_mode="r")[:end]
    source = RAW / "train/item_embeddings"
    shape = tuple(json.loads((source / "data.meta").read_text())["shape"])
    vectors = np.memmap(source / "data.memmap", mode="r", dtype=np.int8, shape=shape)
    used = np.zeros(shape[0] + 1, dtype=bool)
    for values in columns.values():
        for start in range(0, len(values), CHUNK):
            used[values[start : start + CHUNK]] = True
    unique = np.flatnonzero(used[:-1]).astype(np.int32)
    lookup = np.full(shape[0] + 1, -1, dtype=np.int32)
    lookup[unique] = np.arange(len(unique), dtype=np.int32)
    for name, values in columns.items():
        output = np.lib.format.open_memmap(
            folder / f"{name}.tmp", "w+", np.int32, values.shape
        )  # type: ignore[no-untyped-call]
        for start in range(0, len(values), CHUNK):
            block = slice(start, start + CHUNK)
            output[block] = lookup[values[block]]
        output.flush()
        (folder / f"{name}.tmp").replace(folder / f"{name}.npy")
    output_shape = (len(unique), shape[1])
    content = np.lib.format.open_memmap(
        folder / "vectors.tmp", "w+", np.int8, output_shape
    )  # type: ignore[no-untyped-call]
    for start in range(0, len(unique), CHUNK):
        block = slice(start, start + CHUNK)
        content[block] = vectors[unique[block]]
    content.flush()
    (folder / "vectors.tmp").replace(folder / "vectors.npy")
    logger.info(
        "COMPACT_DONE feeds=%d vectors=%d bytes=%d",
        SCREEN_FEEDS,
        len(unique),
        content.nbytes,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    build_dictionary(COMPACT)
