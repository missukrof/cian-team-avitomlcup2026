"""Build honest 4-day val_f5w_4d_fr.npy, clipped test_f5w_4d_fr.npy, and val_f5w_old_fr.npy in fresh_1113 order.

Uses exact world_feats from fresh/src/f5w.py on val union first 2 days of test (0 test clicks) and clips
span_after (col 10) and run_left (col 17) to train_f5wt.npy maxima.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl


LOGGER = logging.getLogger(__name__)
FRESH_DIR = Path(os.environ.get("AVITO_FRESH_ROOT", "work/fresh_1113/data"))
CACHE_DIR = Path(os.environ.get("AVITO_ZERO_CACHE", "work/fresh12_1126/zero_v3/cache"))
F5WT_TRAIN_PATH = Path(
    os.environ.get("AVITO_F5WT_PATH", "work/fresh4_1118/data/feat/train_f5wt.npy")
)
SECONDS_PER_DAY = 86_400


def world_feats(
    item: np.ndarray, timestamps: np.ndarray, f5_vals: np.ndarray
) -> np.ndarray:
    """Compute 22 f5w features identically to fresh/src/f5w.py in float16."""
    frame = pl.DataFrame(
        {"item": item, "ts": timestamps, "f5": f5_vals, "row": np.arange(len(item))}
    ).sort(["item", "ts"])
    grouped = frame.group_by(["item", "ts"], maintain_order=True).agg(
        pl.col("f5").first(), pl.len().alias("k")
    )
    grouped = grouped.with_columns(
        [pl.col(col).shift(-1).over("item").alias(f"n_{col}") for col in ("ts", "f5")]
        + [pl.col(col).shift(1).over("item").alias(f"p_{col}") for col in ("ts", "f5")]
        + [
            pl.col(col).shift(-2).over("item").alias(f"n2_{col}")
            for col in ("ts", "f5")
        ]
        + [
            pl.col("k").cum_sum().over("item").alias("cum_k"),
            pl.col("k").sum().over("item").alias("tot_k"),
            pl.col("f5").reverse().cum_max().reverse().over("item").alias("fmax_from"),
            pl.col("f5").reverse().cum_min().reverse().over("item").alias("fmin_from"),
            pl.col("ts").max().over("item").alias("ts_last"),
        ]
    )
    grouped = grouped.with_columns(
        (pl.col("f5") != pl.col("p_f5"))
        .fill_null(True)
        .cum_sum()
        .over("item")
        .alias("run")
    )
    runs = grouped.group_by(["item", "run"], maintain_order=True).agg(
        pl.col("ts").min().alias("r_ts0"),
        pl.col("ts").max().alias("r_ts1"),
        pl.col("f5").first().alias("r_f5"),
    )
    runs = runs.with_columns(
        pl.col("r_f5").shift(-1).over("item").alias("nr_f5"),
        pl.col("r_ts0").shift(-1).over("item").alias("nr_ts0"),
        pl.col("r_f5").shift(-2).over("item").alias("nr2_f5"),
        pl.col("r_ts0").shift(-2).over("item").alias("nr2_ts0"),
        pl.col("r_f5").shift(1).over("item").alias("pr_f5"),
    )
    grouped = grouped.join(runs, on=["item", "run"], how="left")
    feat = grouped.select(
        [
            "item",
            "ts",
            (pl.col("n_f5") - pl.col("f5")).alias("d_next"),
            (pl.col("n_ts") - pl.col("ts")).alias("dt_next"),
            (pl.col("f5") - pl.col("p_f5")).alias("d_prev"),
            (pl.col("ts") - pl.col("p_ts")).alias("dt_prev"),
            (pl.col("n2_f5") - pl.col("f5")).alias("d_next2"),
            (pl.col("fmax_from") - pl.col("f5")).alias("d_fmax"),
            (pl.col("fmin_from") - pl.col("f5")).alias("d_fmin"),
            (pl.col("tot_k") - pl.col("cum_k")).alias("n_after"),
            (pl.col("cum_k") - pl.col("k")).alias("n_before"),
            pl.col("k").alias("n_same_ts"),
            (pl.col("ts_last") - pl.col("ts")).alias("span_after"),
            (pl.col("nr_f5") - pl.col("f5")).alias("d_nextrun"),
            (pl.col("nr_ts0") - pl.col("ts")).alias("dt_nextrun"),
            (pl.col("nr2_f5") - pl.col("f5")).alias("d_nextrun2"),
            (pl.col("nr2_ts0") - pl.col("ts")).alias("dt_nextrun2"),
            (pl.col("f5") - pl.col("pr_f5")).alias("d_prevrun"),
            (pl.col("ts") - pl.col("r_ts0")).alias("run_age"),
            (pl.col("r_ts1") - pl.col("ts")).alias("run_left"),
            ((pl.col("nr_f5") - pl.col("f5")) / (pl.col("f5") + 0.02)).alias(
                "rel_nextrun"
            ),
        ]
    )
    cols = [col for col in feat.columns if col not in ("item", "ts")]
    mat = (
        frame.select(["item", "ts", "row"])
        .join(feat, on=["item", "ts"], how="left")
        .sort("row")
        .select(cols)
        .to_numpy()
        .astype(np.float64)
    )
    flags = np.stack(
        [~np.isnan(mat[:, 0]), ~np.isnan(mat[:, 2]), ~np.isnan(mat[:, 11])], axis=1
    ).astype(np.float64)
    mat = np.nan_to_num(mat, nan=0.0)
    for col_idx in (0, 2, 4, 5, 6, 11, 13, 15, 18):
        mat[:, col_idx] *= 20.0
    for col_idx in (1, 3, 10, 12, 14, 16, 17):
        mat[:, col_idx] /= 3600.0
    return np.concatenate([np.sign(mat) * np.log1p(np.abs(mat)), flags], axis=1).astype(
        np.float16
    )


def scan_train_f5wt_bounds() -> tuple[float, float]:
    """Scan train_f5wt.npy maxima for col 10 (span_after) and col 17 (run_left)."""
    tr_f5 = np.load(F5WT_TRAIN_PATH, mmap_mode="r")
    tmax10, tmax17 = -1e9, -1e9
    for start in range(0, tr_f5.shape[0], 5_000_000):
        chunk = tr_f5[start : min(tr_f5.shape[0], start + 5_000_000)]
        tmax10 = max(tmax10, float(chunk[:, 10].max()))
        tmax17 = max(tmax17, float(chunk[:, 17].max()))
    return tmax10, tmax17


def _load_split_f5_inputs(
    split_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    split_dir = FRESH_DIR / split_name
    sizes = np.load(split_dir / "M.npy").astype(np.int64)
    feed_ts = np.load(split_dir / "ts.npy").astype(np.int64)
    items = np.load(split_dir / "c_item_id.npy")
    f5_vals = np.load(split_dir / "c_f5.npy")
    return feed_ts, np.repeat(feed_ts, sizes), items, f5_vals


def main() -> None:
    """Build val_f5w_old_fr.npy, val_f5w_4d_fr.npy, and test_f5w_4d_fr.npy from fresh_1113 flat arrays."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )
    started = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    tmax10, tmax17 = scan_train_f5wt_bounds()
    LOGGER.info(
        "train_f5wt bounds: tmax10=%.4f tmax17=%.4f (%.1fs)",
        tmax10,
        tmax17,
        time.time() - started,
    )

    _, val_row_ts, val_ci, val_f5 = _load_split_f5_inputs("val")
    tst_ts, tst_row_ts, tst_ci, tst_f5 = _load_split_f5_inputs("test")

    val_old_fr = np.ascontiguousarray(
        world_feats(val_ci, val_row_ts, val_f5), dtype=np.float16
    )
    test_4d_fr = np.ascontiguousarray(
        world_feats(tst_ci, tst_row_ts, tst_f5), dtype=np.float16
    )

    cutoff = int(tst_ts.min()) + 2 * SECONDS_PER_DAY
    tst_keep = tst_row_ts <= cutoff
    comb_ci = np.concatenate([val_ci, tst_ci[tst_keep]])
    comb_ts = np.concatenate([val_row_ts, tst_row_ts[tst_keep]])
    comb_f5 = np.concatenate([val_f5, tst_f5[tst_keep]])
    val_4d_fr = np.ascontiguousarray(
        world_feats(comb_ci, comb_ts, comb_f5)[: len(val_ci)], dtype=np.float16
    )

    for arr in (val_4d_fr, test_4d_fr):
        arr[:, 10] = np.minimum(arr[:, 10], np.float16(tmax10))
        arr[:, 17] = np.minimum(arr[:, 17], np.float16(tmax17))

    if float((val_old_fr[:, 19] <= val_4d_fr[:, 19]).mean()) < 1.0:
        raise ValueError(
            "Monotonicity check failed: val_f5w_old[:,19] > val_f5w_4d[:,19]"
        )

    np.save(CACHE_DIR / "val_f5w_4d_fr.npy", val_4d_fr)
    np.save(CACHE_DIR / "test_f5w_4d_fr.npy", test_4d_fr)
    np.save(CACHE_DIR / "val_f5w_old_fr.npy", val_old_fr)
    LOGGER.info("DONE build_f5w_4d in %.1fs", time.time() - started)


if __name__ == "__main__":
    main()
