"""Train display-regime classifier on long train feeds (M >= 80) and replace noisy p_random for M < 50."""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np


LOGGER = logging.getLogger(__name__)
FRESH_ROOT = Path(os.environ.get("AVITO_FRESH_ROOT", "work/fresh_1113/data"))
C46A_FEAT = Path(os.environ.get("AVITO_C46A_ROOT", "work/fresh12_1126/c46a")) / "feat"
OUT_DIR = Path(os.environ.get("AVITO_ZERO_CACHE", "work/fresh12_1126/zero_v3/cache"))

RAW_FEATURES = ("c_f1", "c_f2", "c_f3", "c_f4", "c_f5")
LONG_FEED = 80
SHORT_MAX = 50
PROD_CUT = 0.05
RANDOM_CUT = 0.95
SAMPLE_LONG_FEEDS = 120_000
CHUNK_FEEDS = 200_000
N_THREADS = min(12, os.cpu_count() or 4)
PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.7,
    "bagging_freq": 1,
    "num_threads": N_THREADS,
    "verbose": -1,
    "seed": 0,
}
ROUNDS = 500


def composition(dense: np.ndarray, cat: np.ndarray, feed_idx: np.ndarray) -> np.ndarray:
    """Feed-level composition statistics over contiguous feeds 0..n-1."""
    counts = np.bincount(feed_idx)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    means = np.add.reduceat(dense.astype(np.float64), starts, axis=0) / counts[:, None]
    squares = (
        np.add.reduceat(dense.astype(np.float64) ** 2, starts, axis=0) / counts[:, None]
    )
    stds = np.sqrt(np.maximum(squares - means**2, 0.0))
    pair_ids, pair_counts = np.unique(feed_idx * 64 + cat, return_counts=True)
    distinct = np.bincount(pair_ids // 64, minlength=len(counts))
    shares = pair_counts / counts[pair_ids // 64]
    hhi = np.bincount(pair_ids // 64, weights=shares**2, minlength=len(counts))
    top_share = np.zeros(len(counts), dtype=np.float64)
    np.maximum.at(top_share, pair_ids // 64, shares)
    return np.column_stack([means, stds, distinct / counts, hhi, top_share]).astype(
        np.float32
    )


def positional(
    dense: np.ndarray, rank: np.ndarray, pos: np.ndarray, feed_idx: np.ndarray
) -> np.ndarray:
    """Position-correlation and top-vs-tail contrast features inside each feed."""
    counts = np.bincount(feed_idx)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    frac = rank / np.maximum(counts[feed_idx] - 1, 1)
    top = rank < np.maximum(counts[feed_idx] // 4, 1)
    tail = rank >= counts[feed_idx] - np.maximum(counts[feed_idx] // 4, 1)
    n_top = np.maximum(np.bincount(feed_idx, weights=top, minlength=len(counts)), 1.0)[
        :, None
    ]
    n_tail = np.maximum(
        np.bincount(feed_idx, weights=tail, minlength=len(counts)), 1.0
    )[:, None]
    d64 = dense.astype(np.float64)
    sum_top = np.add.reduceat(d64 * top[:, None], starts, axis=0) / n_top
    sum_tail = np.add.reduceat(d64 * tail[:, None], starts, axis=0) / n_tail
    f_mean = np.add.reduceat(frac, starts) / counts
    f_centered = frac - f_mean[feed_idx]
    f_var = np.maximum(np.add.reduceat(f_centered**2, starts) / counts, 1e-12)
    d_mean = np.add.reduceat(d64, starts, axis=0) / counts[:, None]
    d_centered = d64 - d_mean[feed_idx]
    d_var = np.maximum(
        np.add.reduceat(d_centered**2, starts, axis=0) / counts[:, None], 1e-12
    )
    corr = (
        np.add.reduceat(d_centered * f_centered[:, None], starts, axis=0)
        / counts[:, None]
    ) / np.sqrt(d_var * f_var[:, None])
    pos_max = np.zeros(len(counts), dtype=np.float64)
    np.maximum.at(pos_max, feed_idx, pos)
    pos_ratio = pos_max / np.maximum(counts, 1)
    return np.column_stack([sum_top - sum_tail, corr, pos_ratio]).astype(np.float32)


def _design_for_chunk(
    raw_cols: list[np.ndarray],
    stat_mm: np.ndarray,
    cat_mm: np.ndarray,
    pos_mm: np.ndarray,
    offsets: np.ndarray,
    chunk_sizes: np.ndarray,
    feed_from: int,
    feed_to: int,
) -> np.ndarray:
    row_start, row_end = int(offsets[feed_from]), int(offsets[feed_to])
    feed_idx = np.repeat(np.arange(feed_to - feed_from), chunk_sizes)
    dense = np.concatenate(
        [
            np.stack(
                [
                    np.asarray(col[row_start:row_end], dtype=np.float32)
                    for col in raw_cols
                ],
                axis=1,
            ),
            np.asarray(stat_mm[row_start:row_end], dtype=np.float32),
        ],
        axis=1,
    )
    dense = np.nan_to_num(dense)
    cat = np.asarray(cat_mm[row_start:row_end]).astype(np.int64)
    pos = np.asarray(pos_mm[row_start:row_end]).astype(np.int64)
    order = np.lexsort((pos, feed_idx))
    dense, cat, pos = dense[order], cat[order], pos[order]
    rank = np.arange(len(pos)) - np.repeat(
        np.r_[0, np.cumsum(chunk_sizes)[:-1]], chunk_sizes
    )
    return np.concatenate(
        [composition(dense, cat, feed_idx), positional(dense, rank, pos, feed_idx)],
        axis=1,
    )


def _batch_design(
    raw_cols: list[np.ndarray],
    stat_mm: np.ndarray,
    cat_mm: np.ndarray,
    pos_mm: np.ndarray,
    offsets: np.ndarray,
    sizes: np.ndarray,
    batch_ids: np.ndarray,
) -> np.ndarray:
    b_sizes = sizes[batch_ids]
    b_starts = np.cumsum(b_sizes) - b_sizes
    rows = np.repeat(offsets[batch_ids], b_sizes) + (
        np.arange(int(b_sizes.sum()), dtype=np.int64) - np.repeat(b_starts, b_sizes)
    )
    feed_idx = np.repeat(np.arange(len(batch_ids)), b_sizes)
    raw_mat = np.stack(
        [np.asarray(col[rows], dtype=np.float32) for col in raw_cols], axis=1
    )
    stat_mat = np.asarray(stat_mm[rows], dtype=np.float32)
    dense = np.nan_to_num(np.hstack([raw_mat, stat_mat]))
    cat = np.asarray(cat_mm[rows]).astype(np.int64)
    pos = np.asarray(pos_mm[rows]).astype(np.int64)
    order = np.lexsort((pos, feed_idx))
    dense, cat, pos = dense[order], cat[order], pos[order]
    rank = np.arange(len(pos)) - np.repeat(b_starts, b_sizes)
    return np.hstack(
        [composition(dense, cat, feed_idx), positional(dense, rank, pos, feed_idx)]
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )
    started = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "train_prandom_fixed_full.npy"
    if out_path.exists():
        LOGGER.info("Reusing existing %s", out_path.name)
        return

    train_dir = FRESH_ROOT / "train"
    sizes = np.load(train_dir / "M.npy").astype(np.int64)
    offsets = np.r_[0, np.cumsum(sizes)]
    raw_cols = [
        np.load(train_dir / f"{name}.npy", mmap_mode="r") for name in RAW_FEATURES
    ]
    stat_mm = np.load(C46A_FEAT / "train_stat27.npy", mmap_mode="r")
    cat_mm = np.load(train_dir / "c_cat.npy", mmap_mode="r")
    pos_mm = np.load(train_dir / "c_pos.npy", mmap_mode="r")
    old = (
        np.nan_to_num(np.load(C46A_FEAT / "train_prandom_clean.npy"), nan=0.0)
        .clip(0.0, 1.0)
        .astype(np.float32)
    )

    long_mask = (sizes >= LONG_FEED) & ((old <= PROD_CUT) | (old >= RANDOM_CUT))
    long_ids = np.flatnonzero(long_mask)
    rng = np.random.default_rng(0)
    if len(long_ids) > SAMPLE_LONG_FEEDS:
        long_ids = np.sort(rng.choice(long_ids, size=SAMPLE_LONG_FEEDS, replace=False))
    labels = (old[long_ids] >= RANDOM_CUT).astype(np.float32)

    design_batches = [
        _batch_design(
            raw_cols,
            stat_mm,
            cat_mm,
            pos_mm,
            offsets,
            sizes,
            long_ids[pos0 : pos0 + 20_000],
        )
        for pos0 in range(0, len(long_ids), 20_000)
    ]
    x_fit = np.vstack(design_batches)
    booster = lgb.train(
        PARAMS, lgb.Dataset(x_fit, label=labels), num_boost_round=ROUNDS
    )
    booster.save_model(str(OUT_DIR / "regime_full.lgb"))
    LOGGER.info(
        "Trained regime classifier on %d long feeds in %.1fs",
        len(long_ids),
        time.time() - started,
    )

    predicted = np.zeros(len(sizes), dtype=np.float32)
    for feed_start in range(0, len(sizes), CHUNK_FEEDS):
        feed_end = min(len(sizes), feed_start + CHUNK_FEEDS)
        design = _design_for_chunk(
            raw_cols,
            stat_mm,
            cat_mm,
            pos_mm,
            offsets,
            sizes[feed_start:feed_end],
            feed_start,
            feed_end,
        )
        predicted[feed_start:feed_end] = booster.predict(design, num_threads=N_THREADS)
    fixed = np.where(sizes < SHORT_MAX, predicted, old).astype(np.float32)
    np.save(out_path, fixed)
    LOGGER.info(
        "Saved %s (N=%d, mean old=%.4f -> fixed=%.4f, %.1fs)",
        out_path.name,
        len(fixed),
        float(old.mean()),
        float(fixed.mean()),
        time.time() - started,
    )


if __name__ == "__main__":
    main()
