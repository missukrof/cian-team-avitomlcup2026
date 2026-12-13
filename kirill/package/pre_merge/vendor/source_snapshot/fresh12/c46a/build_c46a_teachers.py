"""Build dual teachers (`teacher_plight_f5wt_f16` and calibrated 1D `teacher_div16_cal_f16`) for CADG V1 and TabR-Conv V2."""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numba as nb
import numpy as np
import polars as pl


LOGGER = logging.getLogger(__name__)
FRESH_ROOT = Path(os.environ.get("AVITO_FRESH_ROOT", "work/fresh_1113/data"))
FRESH4_ROOT = Path(os.environ.get("AVITO_FRESH4_ROOT", "work/fresh4_1118/data"))
RANKER_ARTIFACTS = Path(
    os.environ.get("AVITO_RANKER_ARTIFACTS", "work/fresh12_1126/ranker/artifacts")
)
C46A_ROOT = Path(os.environ.get("AVITO_C46A_ROOT", "work/fresh12_1126/c46a"))
OUT_DIR = C46A_ROOT / "feat"

# Columns of train_f5wt excluding raw n_same_ts (col 9), matching the 01.12 recipe.
F5WT_KEEP_COLS = tuple(idx for idx in range(22) if idx != 9)
SECONDS_PER_DAY = 86_400
FOUR_DAY_BLOCK = 4 * SECONDS_PER_DAY
SAMPLE_ROWS_PER_FOLD = 4_000_000
CHUNK_FEEDS = 150_000


@nb.njit(parallel=True, cache=False)
def _build_fr_to_hv_map(
    fr_off: np.ndarray,
    fr_m: np.ndarray,
    fr_items: np.ndarray,
    hv_off: np.ndarray,
    hv_m: np.ndarray,
    hv_items: np.ndarray,
    hv_of_fr: np.ndarray,
) -> np.ndarray:
    """Map every fresh_1113/train row index to its matching ranker/train row index."""
    row_map = np.empty(len(fr_items), dtype=np.int64)
    for fi in nb.prange(len(fr_m)):
        hv_idx = hv_of_fr[fi]
        m_len = fr_m[fi]
        fr_start, hv_start = fr_off[fi], hv_off[hv_idx]
        for k in range(m_len):
            item = fr_items[fr_start + k]
            if k < hv_m[hv_idx] and hv_items[hv_start + k] == item:
                row_map[fr_start + k] = hv_start + k
            else:
                found = hv_start
                for j in range(hv_m[hv_idx]):
                    if hv_items[hv_start + j] == item:
                        found = hv_start + j
                        break
                row_map[fr_start + k] = found
    return row_map


@nb.njit(parallel=True, cache=False)
def _calibrate_div16_to_plight(
    div16_aligned: np.ndarray,
    plight_col0: np.ndarray,
    fr_off: np.ndarray,
    fr_m: np.ndarray,
    out: np.ndarray,
) -> None:
    """Match per-feed mean and std of aligned teacher_div16 to teacher_plight_f5wt[:, 0]."""
    for fi in nb.prange(len(fr_m)):
        start = fr_off[fi]
        length = fr_m[fi]
        if length <= 1:
            for k in range(length):
                out[start + k] = np.float32(0.0)
            continue
        sum_d = 0.0
        sum_p = 0.0
        for k in range(length):
            sum_d += float(div16_aligned[start + k])
            sum_p += float(plight_col0[start + k])
        mean_d = sum_d / length
        mean_p = sum_p / length
        var_d = 0.0
        var_p = 0.0
        for k in range(length):
            diff_div = float(div16_aligned[start + k]) - mean_d
            diff_plight = float(plight_col0[start + k]) - mean_p
            var_d += diff_div * diff_div
            var_p += diff_plight * diff_plight
        std_d = (var_d / length) ** 0.5
        std_p = (var_p / length) ** 0.5
        scale = std_p / max(std_d, 1e-6) if std_p > 1e-6 else 1.0
        for k in range(length):
            val = (float(div16_aligned[start + k]) - mean_d) * scale + mean_p
            out[start + k] = np.float32(max(-12.0, min(12.0, val)))


def _feed_z_chunk(vals: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    starts = np.r_[0, np.cumsum(sizes[:-1])]
    fidx = np.repeat(np.arange(len(sizes)), sizes)
    arr = np.nan_to_num(vals.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    means = np.add.reduceat(arr, starts) / sizes
    centered = arr - means[fidx]
    stds = np.sqrt(np.add.reduceat(centered * centered, starts) / sizes)
    return (centered / np.maximum(stds[fidx], 1e-6) * 1.5).astype(np.float16)


def _train_plight_f5wt_boosters(
    plight_mm: np.ndarray,
    f5wt_mm: np.ndarray,
    sizes: np.ndarray,
    offsets: np.ndarray,
    block_id: np.ndarray,
    cols: np.ndarray,
    started: float,
) -> list[lgb.Booster]:
    """Train 2-fold 4-day block LightGBM residual boosters over calibrated plight_a."""
    targets_mm = np.load(FRESH_ROOT / "train/c_target.npy", mmap_mode="r")
    pos_mm = np.load(FRESH_ROOT / "train/c_pos.npy", mmap_mode="r")
    rng = np.random.default_rng(42)
    params = {
        "objective": "binary",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "num_threads": min(12, os.cpu_count() or 4),
        "verbose": -1,
        "seed": 42,
    }
    boosters: list[lgb.Booster] = []
    for fold in (0, 1):
        tr_feeds = np.flatnonzero(block_id != fold)
        perm = rng.permutation(tr_feeds)
        n_take = int(np.searchsorted(np.cumsum(sizes[perm]), SAMPLE_ROWS_PER_FOLD)) + 1
        sel_feeds = np.sort(perm[: min(n_take, len(perm))])
        sel_sizes = sizes[sel_feeds]
        sel_starts = np.cumsum(sel_sizes) - sel_sizes
        sel_rows = np.repeat(offsets[sel_feeds], sel_sizes) + (
            np.arange(int(sel_sizes.sum()), dtype=np.int64)
            - np.repeat(sel_starts, sel_sizes)
        )
        x_tr = np.nan_to_num(
            np.asarray(f5wt_mm[sel_rows][:, cols], dtype=np.float32), nan=0.0
        )
        y_tr = np.asarray(targets_mm[sel_rows], dtype=np.float32)
        pl_tr = np.asarray(plight_mm[sel_rows, 0], dtype=np.float32)
        pos_tr = np.asarray(pos_mm[sel_rows], dtype=np.float32)
        init_tr = 0.59 * pl_tr - 0.41 * np.log1p(np.maximum(pos_tr, 0.0)) - 2.67
        dset = lgb.Dataset(x_tr, label=y_tr, init_score=init_tr, free_raw_data=True)
        boosters.append(lgb.train(params, dset, num_boost_round=250))
        LOGGER.info(
            "Trained plight_f5wt fold %d (%d rows, %.1fs)",
            fold,
            len(sel_rows),
            time.time() - started,
        )
    return boosters


def build_plight_f5wt_teacher() -> Path:
    """Build 2-fold OOF f5wt-enriched teacher_plight_f5wt_f16.npy in fresh_1113/train order."""
    out_path = OUT_DIR / "teacher_plight_f5wt_f16.npy"
    if out_path.exists():
        LOGGER.info("Reusing existing %s", out_path.name)
        return out_path

    started = time.time()
    plight_mm = np.load(OUT_DIR / "plight_a_nn7d_f16.npy", mmap_mode="r")
    f5wt_mm = np.load(FRESH4_ROOT / "feat/train_f5wt.npy", mmap_mode="r")
    sizes = np.load(FRESH_ROOT / "train/M.npy").astype(np.int64)
    offsets = np.r_[0, np.cumsum(sizes)]
    feed_ts = np.load(FRESH_ROOT / "train/ts.npy").astype(np.int64)
    block_id = ((feed_ts - int(feed_ts.min())) // FOUR_DAY_BLOCK) % 2
    cols = np.array(F5WT_KEEP_COLS, dtype=np.int64)
    boosters = _train_plight_f5wt_boosters(
        plight_mm, f5wt_mm, sizes, offsets, block_id, cols, started
    )

    n_rows = int(offsets[-1])
    out_mm = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np.float16, shape=(n_rows, 2)
    )
    n_threads = min(12, os.cpu_count() or 4)
    for feed_start in range(0, len(sizes), CHUNK_FEEDS):
        feed_end = min(len(sizes), feed_start + CHUNK_FEEDS)
        row_start, row_end = int(offsets[feed_start]), int(offsets[feed_end])
        c_sizes = sizes[feed_start:feed_end]
        x_ch = np.nan_to_num(
            np.asarray(f5wt_mm[row_start:row_end][:, cols], dtype=np.float32), nan=0.0
        )
        pl_ch = np.asarray(plight_mm[row_start:row_end, 0], dtype=np.float32)
        b_ch = np.repeat(block_id[feed_start:feed_end], c_sizes)
        delta = np.empty(row_end - row_start, dtype=np.float32)
        for fold in (0, 1):
            mask = b_ch == fold
            if mask.any():
                delta[mask] = boosters[fold].predict(
                    x_ch[mask], num_threads=n_threads, raw_score=True
                )
        combined = pl_ch + delta / 0.59
        out_mm[row_start:row_end, 0] = _feed_z_chunk(combined, c_sizes)
        out_mm[row_start:row_end, 1] = np.float16(0.0)
    out_mm.flush()
    LOGGER.info("Saved %s (N=%d, %.1fs)", out_path.name, n_rows, time.time() - started)
    return out_path


def build_div16_calibrated_teacher(plight_f5wt_path: Path) -> Path:
    """Align ranker teacher_div16.npy to fresh_1113/train and match per-feed mean/std to plight_f5wt."""
    out_path = OUT_DIR / "teacher_div16_cal_f16.npy"
    if out_path.exists():
        LOGGER.info("Reusing existing %s", out_path.name)
        return out_path

    started = time.time()
    fr_fid = np.load(FRESH_ROOT / "train/feed_id.npy").astype(np.int64)
    fr_m = np.load(FRESH_ROOT / "train/M.npy").astype(np.int64)
    fr_off = np.r_[0, np.cumsum(fr_m)[:-1]].astype(np.int64)
    fr_items = np.load(FRESH_ROOT / "train/c_item_id.npy")

    hv_df = pl.read_parquet(
        RANKER_ARTIFACTS / "data/flat/train/feeds.parquet",
        columns=["fidx", "feed_id", "M", "cand_off"],
    ).sort("fidx")
    hv_fid = hv_df["feed_id"].to_numpy().astype(np.int64)
    hv_m = hv_df["M"].to_numpy().astype(np.int64)
    hv_off = hv_df["cand_off"].to_numpy().astype(np.int64)
    hv_items = np.load(RANKER_ARTIFACTS / "data/flat/train/cand_item_id.npy")

    hv_ord = np.argsort(hv_fid)
    pos = np.searchsorted(hv_fid[hv_ord], fr_fid)
    if not np.array_equal(hv_fid[hv_ord[pos]], fr_fid):
        raise ValueError("train feed_id mismatch between fresh_1113 and ranker")
    hv_of_fr = hv_ord[pos].astype(np.int64)
    row_map = _build_fr_to_hv_map(
        fr_off, fr_m, fr_items, hv_off, hv_m, hv_items, hv_of_fr
    )

    div16_hv = np.load(RANKER_ARTIFACTS / "teachers/teacher_div16.npy")
    div16_aligned = np.nan_to_num(div16_hv[row_map].astype(np.float32), nan=0.0)
    plight_col0 = np.asarray(
        np.load(plight_f5wt_path, mmap_mode="r")[:, 0], dtype=np.float32
    )

    out_mm = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np.float16, shape=(len(row_map),)
    )
    col0 = np.empty(len(row_map), dtype=np.float32)
    _calibrate_div16_to_plight(div16_aligned, plight_col0, fr_off, fr_m, col0)
    out_mm[:] = col0.astype(np.float16)
    out_mm.flush()
    LOGGER.info(
        "Saved %s (N=%d, %.1fs)", out_path.name, len(row_map), time.time() - started
    )
    return out_path


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plight_f5wt = build_plight_f5wt_teacher()
    build_div16_calibrated_teacher(plight_f5wt)


if __name__ == "__main__":
    main()
