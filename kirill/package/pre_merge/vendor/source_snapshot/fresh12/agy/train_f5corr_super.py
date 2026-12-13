"""Обучение f5corr_super: 36/39 чистых признаков динамики f5+f4 (f5corr ∪ leak4/5) с учителем teacher_div16.

Использует 15 миров train точной плотности test (4 дня, ~7151 лент/день) и init_score = teacher_div16 (0.4017)
без признаков z_base и log_M. Оценивает вклад в c30 на val (мир val∪test), замену leak3/4/5 в якоре и ext-lift.
"""

import gc
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numba as nb
import numpy as np
import polars as pl


warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

FRESH_DATA_DIR = Path("work/fresh_1113/data")
RANKER_ARTIFACTS = Path("work/fresh12_1126/ranker/artifacts")
AGY_DIR = Path("work/fresh12_1126/agy")
CACHE_DIR = AGY_DIR / "cache"
AGY_PRED_DIR = AGY_DIR / "hv_runs/predictions"
FK3_VAL_PATH = Path("work/fresh12_1126/hv_scores/fk3_g13f40_val.parquet")

SECONDS_PER_DAY = 86_400
MOSCOW_SHIFT = 10_800
GAP_30M = 1_800
GAP_6H = 6 * 3_600
N_WORLDS_TAKE = 15
N_DYN_FEATURES = 36
N_TOTAL_FEATURES = 39
PPOOL_MEMBERS = ("p_noenc_s951", "p_noenc_s952", "p4_noenc_s993", "p4_noenc_s994")

FEATURE_NAMES = (
    "d_next",
    "dt_next",
    "d_prev",
    "dt_prev",
    "d_next2",
    "d_fmax",
    "d_fmin",
    "n_after",
    "n_before",
    "n_same_ts",
    "span_after",
    "d_nextrun",
    "dt_nextrun",
    "d_nextrun2",
    "dt_nextrun2",
    "d_prevrun",
    "run_age",
    "run_left",
    "rel_nextrun",
    "log_gap_next_30m",
    "dn30m_f5",
    "dn30m_f4",
    "log_gap_next2_30m",
    "dn2_30m_f5",
    "dl1_f5",
    "dl1_f4",
    "dl2_f5",
    "dl2_f4",
    "dl4_f5",
    "dl4_f4",
    "n_later_6h",
    "n_later_1d",
    "n_later_1_4d",
    "n_earlier_1d",
    "t_to_end_d",
    "rel_dl1_f5",
    "f5",
    "f4",
    "hour",
)


@nb.njit(cache=False)
def _build_f5_runs(
    group_ts: np.ndarray, group_f5: np.ndarray, n_groups: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Строит прогоны постоянного f5 по группам уникального timestamp."""
    n_runs = 1
    for pos in range(1, n_groups):
        if group_f5[pos] != group_f5[pos - 1]:
            n_runs += 1
    run_ts0 = np.empty(n_runs, dtype=np.int64)
    run_ts1 = np.empty(n_runs, dtype=np.int64)
    run_f5 = np.empty(n_runs, dtype=np.float32)
    group_run = np.empty(n_groups, dtype=np.int64)
    run_id = 0
    run_ts0[0] = group_ts[0]
    run_ts1[0] = group_ts[0]
    run_f5[0] = group_f5[0]
    group_run[0] = 0
    for pos in range(1, n_groups):
        if group_f5[pos] != group_f5[pos - 1]:
            run_id += 1
            run_ts0[run_id] = group_ts[pos]
            run_ts1[run_id] = group_ts[pos]
            run_f5[run_id] = group_f5[pos]
        else:
            run_ts1[run_id] = group_ts[pos]
        group_run[pos] = run_id
    return run_ts0, run_ts1, run_f5, group_run, n_runs


@nb.njit(cache=False)
def _group_item_series(
    timestamps: np.ndarray,
    feat_f4: np.ndarray,
    feat_f5: np.ndarray,
    start_idx: int,
    end_idx: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Сжимает один товар в группы уникальных timestamp, прогоны постоянного f5 и префиксы показов."""
    n_groups = 0
    cursor = start_idx
    while cursor < end_idx:
        n_groups += 1
        cur_ts = timestamps[cursor]
        cursor += 1
        while cursor < end_idx and timestamps[cursor] == cur_ts:
            cursor += 1

    group_ts = np.empty(n_groups, dtype=np.int64)
    group_f4 = np.empty(n_groups, dtype=np.float32)
    group_f5 = np.empty(n_groups, dtype=np.float32)
    group_start = np.empty(n_groups, dtype=np.int64)
    group_end = np.empty(n_groups, dtype=np.int64)
    prefix_counts = np.empty(n_groups + 1, dtype=np.int64)
    prefix_counts[0] = 0

    group_idx = 0
    cursor = start_idx
    while cursor < end_idx:
        cur_ts = timestamps[cursor]
        group_start[group_idx] = cursor
        group_ts[group_idx] = cur_ts
        group_f4[group_idx] = feat_f4[cursor]
        group_f5[group_idx] = feat_f5[cursor]
        stop = cursor + 1
        while stop < end_idx and timestamps[stop] == cur_ts:
            stop += 1
        group_end[group_idx] = stop
        prefix_counts[group_idx + 1] = prefix_counts[group_idx] + (stop - cursor)
        group_idx += 1
        cursor = stop

    suffix_max = np.empty(n_groups, dtype=np.float32)
    suffix_min = np.empty(n_groups, dtype=np.float32)
    suffix_max[n_groups - 1] = group_f5[n_groups - 1]
    suffix_min[n_groups - 1] = group_f5[n_groups - 1]
    for pos in range(n_groups - 2, -1, -1):
        val = group_f5[pos]
        suffix_max[pos] = val if val > suffix_max[pos + 1] else suffix_max[pos + 1]
        suffix_min[pos] = val if val < suffix_min[pos + 1] else suffix_min[pos + 1]

    run_ts0, run_ts1, run_f5, group_run, n_runs = _build_f5_runs(
        group_ts, group_f5, n_groups
    )
    return (
        group_ts,
        group_f4,
        group_f5,
        group_start,
        group_end,
        prefix_counts,
        suffix_max,
        suffix_min,
        run_ts0,
        run_ts1,
        run_f5,
        group_run,
        np.array([n_groups, n_runs], dtype=np.int64),
    )


@nb.njit(cache=False)
def _fill_f5corr_features(
    row: np.ndarray,
    pos: int,
    n_groups: int,
    n_runs: int,
    group_ts: np.ndarray,
    group_f5: np.ndarray,
    prefix_counts: np.ndarray,
    suffix_max: np.ndarray,
    suffix_min: np.ndarray,
    run_ts0: np.ndarray,
    run_ts1: np.ndarray,
    run_f5: np.ndarray,
    group_run: np.ndarray,
) -> None:
    """Записывает 19 базовых признаков динамики f5corr в слоты row[0..18]."""
    cur_f5 = group_f5[pos]
    cur_ts = group_ts[pos]
    run_idx = group_run[pos]
    same_count = prefix_counts[pos + 1] - prefix_counts[pos]
    total_count = prefix_counts[n_groups]

    row[0] = (group_f5[pos + 1] - cur_f5) if pos + 1 < n_groups else np.nan
    row[1] = float(group_ts[pos + 1] - cur_ts) if pos + 1 < n_groups else np.nan
    row[2] = (cur_f5 - group_f5[pos - 1]) if pos > 0 else np.nan
    row[3] = float(cur_ts - group_ts[pos - 1]) if pos > 0 else np.nan
    row[4] = (group_f5[pos + 2] - cur_f5) if pos + 2 < n_groups else np.nan
    row[5] = suffix_max[pos] - cur_f5
    row[6] = suffix_min[pos] - cur_f5
    row[7] = float(total_count - prefix_counts[pos + 1])
    row[8] = float(prefix_counts[pos])
    row[9] = float(same_count)
    row[10] = float(group_ts[n_groups - 1] - cur_ts)
    row[11] = (run_f5[run_idx + 1] - cur_f5) if run_idx + 1 < n_runs else np.nan
    row[12] = float(run_ts0[run_idx + 1] - cur_ts) if run_idx + 1 < n_runs else np.nan
    row[13] = (run_f5[run_idx + 2] - cur_f5) if run_idx + 2 < n_runs else np.nan
    row[14] = float(run_ts0[run_idx + 2] - cur_ts) if run_idx + 2 < n_runs else np.nan
    row[15] = (cur_f5 - run_f5[run_idx - 1]) if run_idx > 0 else np.nan
    row[16] = float(cur_ts - run_ts0[run_idx])
    row[17] = float(run_ts1[run_idx] - cur_ts)
    row[18] = (
        ((run_f5[run_idx + 1] - cur_f5) / (cur_f5 + 0.02))
        if run_idx + 1 < n_runs
        else np.nan
    )


@nb.njit(cache=False)
def _fill_leak_features(
    row: np.ndarray,
    pos: int,
    n_groups: int,
    group_ts: np.ndarray,
    group_f4: np.ndarray,
    group_f5: np.ndarray,
    prefix_counts: np.ndarray,
    world_end_ts: int,
) -> None:
    """Записывает 17 оконных признаков leak4/5 (слоты 19..35) и 3 контекстных f5/f4/hour (слоты 36..38)."""
    cur_ts = group_ts[pos]
    cur_f4 = group_f4[pos]
    cur_f5 = group_f5[pos]

    next_idx = np.searchsorted(group_ts, cur_ts + GAP_30M, side="left")
    if next_idx < n_groups:
        row[19] = np.log1p(float(group_ts[next_idx] - cur_ts))
        row[20] = group_f5[next_idx] - cur_f5
        row[21] = group_f4[next_idx] - cur_f4
        next2_idx = np.searchsorted(group_ts, group_ts[next_idx] + GAP_30M, side="left")
        row[22] = (
            np.log1p(float(group_ts[next2_idx] - cur_ts))
            if next2_idx < n_groups
            else np.nan
        )
        row[23] = (group_f5[next2_idx] - cur_f5) if next2_idx < n_groups else np.nan
    else:
        row[19:24] = np.nan

    last_1d = np.searchsorted(group_ts, cur_ts + SECONDS_PER_DAY, side="right") - 1
    row[24] = (group_f5[last_1d] - cur_f5) if last_1d > pos else np.nan
    row[25] = (group_f4[last_1d] - cur_f4) if last_1d > pos else np.nan
    row[35] = (
        ((group_f5[last_1d] - cur_f5) / (cur_f5 + 0.02)) if last_1d > pos else np.nan
    )

    last_2d = np.searchsorted(group_ts, cur_ts + 2 * SECONDS_PER_DAY, side="right") - 1
    row[26] = (group_f5[last_2d] - cur_f5) if last_2d > pos else np.nan
    row[27] = (group_f4[last_2d] - cur_f4) if last_2d > pos else np.nan

    last_4d = np.searchsorted(group_ts, cur_ts + 4 * SECONDS_PER_DAY, side="right") - 1
    row[28] = (group_f5[last_4d] - cur_f5) if last_4d > pos else np.nan
    row[29] = (group_f4[last_4d] - cur_f4) if last_4d > pos else np.nan

    hi_6h = np.searchsorted(group_ts, cur_ts + GAP_6H, side="right")
    hi_1d = np.searchsorted(group_ts, cur_ts + SECONDS_PER_DAY, side="right")
    hi_4d = np.searchsorted(group_ts, cur_ts + 4 * SECONDS_PER_DAY, side="right")
    lo_1d = np.searchsorted(group_ts, cur_ts + SECONDS_PER_DAY, side="left")
    prev_lo = np.searchsorted(group_ts, cur_ts - SECONDS_PER_DAY, side="left")
    prev_hi = np.searchsorted(group_ts, cur_ts - 1, side="right")

    row[30] = (
        float(prefix_counts[hi_6h] - prefix_counts[next_idx])
        if hi_6h > next_idx
        else 0.0
    )
    row[31] = (
        float(prefix_counts[hi_1d] - prefix_counts[next_idx])
        if hi_1d > next_idx
        else 0.0
    )
    row[32] = (
        float(prefix_counts[hi_4d] - prefix_counts[lo_1d]) if hi_4d > lo_1d else 0.0
    )
    row[33] = (
        float(prefix_counts[prev_hi] - prefix_counts[prev_lo])
        if prev_hi > prev_lo
        else 0.0
    )
    remaining = world_end_ts - cur_ts
    capped = remaining if remaining < 4 * SECONDS_PER_DAY else 4 * SECONDS_PER_DAY
    row[34] = float(capped) / float(SECONDS_PER_DAY)
    row[36] = cur_f5
    row[37] = cur_f4
    row[38] = float((cur_ts + MOSCOW_SHIFT) % SECONDS_PER_DAY) / 3600.0


@nb.njit(cache=False)
def _super_feats_sorted(
    item_ids: np.ndarray,
    timestamps: np.ndarray,
    feat_f4: np.ndarray,
    feat_f5: np.ndarray,
    world_end_ts: int,
) -> np.ndarray:
    """Считает 39 признаков динамики f5+f4 за один проход по отсортированным (item_id, timestamp)."""
    n_rows = len(item_ids)
    out = np.full((n_rows, N_TOTAL_FEATURES), np.nan, dtype=np.float32)
    row_buf = np.empty(N_TOTAL_FEATURES, dtype=np.float32)
    start_idx = 0
    while start_idx < n_rows:
        cur_item = item_ids[start_idx]
        end_idx = start_idx + 1
        while end_idx < n_rows and item_ids[end_idx] == cur_item:
            end_idx += 1
        (
            group_ts,
            group_f4,
            group_f5,
            group_start,
            group_end,
            prefix_counts,
            suffix_max,
            suffix_min,
            run_ts0,
            run_ts1,
            run_f5,
            group_run,
            counts,
        ) = _group_item_series(timestamps, feat_f4, feat_f5, start_idx, end_idx)
        n_groups = counts[0]
        n_runs = counts[1]
        for pos in range(n_groups):
            _fill_f5corr_features(
                row_buf,
                pos,
                n_groups,
                n_runs,
                group_ts,
                group_f5,
                prefix_counts,
                suffix_max,
                suffix_min,
                run_ts0,
                run_ts1,
                run_f5,
                group_run,
            )
            _fill_leak_features(
                row_buf,
                pos,
                n_groups,
                group_ts,
                group_f4,
                group_f5,
                prefix_counts,
                world_end_ts,
            )
            for row_idx in range(group_start[pos], group_end[pos]):
                out[row_idx, :] = row_buf
        start_idx = end_idx
    return out


def build_super_feats(
    item_ids: np.ndarray,
    timestamps: np.ndarray,
    feat_f4: np.ndarray,
    feat_f5: np.ndarray,
    world_end_ts: int,
) -> np.ndarray:
    """Сортирует строки по (item_id, timestamp), считает 39 признаков и возвращает в исходном порядке."""
    order = np.lexsort((timestamps.astype(np.int64), item_ids.astype(np.int64)))
    sorted_res = _super_feats_sorted(
        item_ids[order].astype(np.int64),
        timestamps[order].astype(np.int64),
        feat_f4[order].astype(np.float32),
        feat_f5[order].astype(np.float32),
        world_end_ts,
    )
    out = np.empty_like(sorted_res)
    out[order] = sorted_res
    return out


def z_feed(
    values: np.ndarray, starts: np.ndarray, sizes: np.ndarray, feed_idx: np.ndarray
) -> np.ndarray:
    """z-нормализация внутри ленты."""
    means = np.add.reduceat(values, starts) / sizes
    stds = np.sqrt(np.add.reduceat((values - means[feed_idx]) ** 2, starts) / sizes)
    return (values - means[feed_idx]) / np.maximum(stds[feed_idx], 1e-8)


def fast_rank(values: np.ndarray, starts: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Точный целочисленный ранг внутри ленты (как blend.int_ranks)."""
    out = np.empty(len(values), dtype=np.float64)
    for start, size in zip(starts, sizes):
        chunk = values[start : start + size]
        out[start : start + size] = np.searchsorted(np.sort(chunk), chunk, side="left")
    return out


def feed_std(
    values: np.ndarray, starts: np.ndarray, sizes: np.ndarray, feed_idx: np.ndarray
) -> float:
    """Среднее внутриленточное стандартное отклонение сигнала."""
    means = np.add.reduceat(values, starts) / sizes
    return float(
        np.sqrt(np.add.reduceat((values - means[feed_idx]) ** 2, starts) / sizes).mean()
    )


def compute_ndcg(
    scores: np.ndarray,
    target: np.ndarray,
    feed_idx: np.ndarray,
    discounts: np.ndarray,
    ideal_dcg: np.ndarray,
    n_feeds: int,
) -> np.ndarray:
    """Полный NDCG без отсечки по каждой ленте."""
    order = np.lexsort((-scores, feed_idx))
    dcg = np.bincount(
        feed_idx, (2.0 ** target[order] - 1.0) * discounts, minlength=n_feeds
    )
    return np.divide(dcg, ideal_dcg, out=np.full(n_feeds, np.nan), where=ideal_dcg > 0)


def sample_train_worlds(
    teacher_path: Path, n_worlds: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Строит n_worlds непересекающихся 4-дневных миров train точной плотности test."""
    feeds = pl.read_parquet(
        RANKER_ARTIFACTS / "data/flat/train/feeds.parquet",
        columns=["fidx", "timestamp", "M", "cand_off"],
    ).sort("fidx")
    feed_ts_all = feeds["timestamp"].to_numpy().astype(np.int64)
    feed_sizes_all = feeds["M"].to_numpy().astype(np.int64)
    feed_offsets_all = feeds["cand_off"].to_numpy().astype(np.int64)
    p_random = np.load(RANKER_ARTIFACTS / "exploration/train_prandom.npz")[
        "p_random"
    ].astype(np.float32)

    items_mm = np.load(
        RANKER_ARTIFACTS / "data/flat/train/cand_item_id.npy", mmap_mode="r"
    )
    f4_mm = np.load(RANKER_ARTIFACTS / "data/flat/train/cand_f4.npy", mmap_mode="r")
    f5_mm = np.load(RANKER_ARTIFACTS / "data/flat/train/cand_f5.npy", mmap_mode="r")
    target_mm = np.load(
        RANKER_ARTIFACTS / "data/flat/train/cand_target.npy", mmap_mode="r"
    )
    teacher_mm = np.load(teacher_path, mmap_mode="r")

    days = (feed_ts_all + MOSCOW_SHIFT) // SECONDS_PER_DAY
    blocks = (days - days.min()) // 4
    rng = np.random.default_rng(42)
    test_feeds_per_day = len(np.load(FRESH_DATA_DIR / "test/ts.npy")) / 4.0

    chosen_worlds: list[np.ndarray] = []
    for block_id in (0, 1, 2, 3):
        block_feeds = np.flatnonzero(blocks == block_id)
        n_days = len(np.unique(days[block_feeds]))
        world_size = round(test_feeds_per_day * n_days)
        n_take = 4 if block_id < 3 else (n_worlds - 12)
        perm = rng.permutation(block_feeds)
        for world_idx in range(n_take):
            chosen_worlds.append(
                np.sort(perm[world_idx * world_size : (world_idx + 1) * world_size])
            )

    feats_list, target_list, group_list, init_list, weight_list = [], [], [], [], []
    coverages = []
    for world_feeds in chosen_worlds:
        world_sizes = feed_sizes_all[world_feeds]
        world_offsets = feed_offsets_all[world_feeds]
        total_rows = int(world_sizes.sum())
        row_indices = np.empty(total_rows, dtype=np.int64)
        row_ts = np.empty(total_rows, dtype=np.int64)
        cursor = 0
        for feed_id, offset, size in zip(world_feeds, world_offsets, world_sizes):
            row_indices[cursor : cursor + size] = np.arange(
                offset, offset + size, dtype=np.int64
            )
            row_ts[cursor : cursor + size] = feed_ts_all[feed_id]
            cursor += size
        world_feats = build_super_feats(
            np.asarray(items_mm[row_indices], dtype=np.int64),
            row_ts,
            np.asarray(f4_mm[row_indices], dtype=np.float32),
            np.asarray(f5_mm[row_indices], dtype=np.float32),
            int(row_ts.max()),
        )
        coverages.append(float(np.isfinite(world_feats[:, 0]).mean()))
        feats_list.append(world_feats)
        target_list.append(np.asarray(target_mm[row_indices], dtype=np.float32))
        group_list.append(world_sizes.astype(np.int32))
        init_list.append(np.asarray(teacher_mm[row_indices], dtype=np.float64))
        weight_list.append(
            np.where(p_random[world_feeds] > 0.5, 3.0, 1.0).astype(np.float32)
        )

    logger.info(
        "sampled %d worlds, mean cov=%.4f",
        len(chosen_worlds),
        float(np.mean(coverages)),
    )
    return (
        np.concatenate(feats_list, axis=0),
        np.concatenate(target_list, axis=0),
        np.concatenate(group_list, axis=0),
        np.concatenate(init_list, axis=0),
        np.concatenate(weight_list, axis=0),
    )


def train_models(
    train_x: np.ndarray,
    train_y: np.ndarray,
    groups: np.ndarray,
    init_scores: np.ndarray,
    feed_weights: np.ndarray,
    started_at: float,
) -> tuple[lgb.Booster, lgb.Booster, lgb.Booster]:
    """Обучает три модели: super_dyn (36 дин. признаков), super_full (39) и super_rw (36 + 3x p_random)."""
    params = {
        "objective": "lambdarank",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 500,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 10.0,
        "num_threads": 4,
        "verbose": -1,
        "lambdarank_truncation_level": 300,
        "max_bin": 127,
    }
    dyn_names = list(FEATURE_NAMES[:N_DYN_FEATURES])
    full_names = list(FEATURE_NAMES)

    ds_dyn = lgb.Dataset(
        train_x[:, :N_DYN_FEATURES],
        train_y,
        group=groups,
        init_score=init_scores,
        feature_name=dyn_names,
        free_raw_data=True,
    )
    model_dyn = lgb.train(params, ds_dyn, num_boost_round=350)
    model_dyn.save_model(str(AGY_DIR / "f5corr_super_dyn.txt"))
    logger.info("trained super_dyn (36 feats) in %.1fs", time.time() - started_at)
    gains = model_dyn.feature_importance("gain")
    for idx in np.argsort(-gains)[:12]:
        logger.info(
            "  dyn gain %-18s: %5.2f%%",
            dyn_names[idx],
            100.0 * gains[idx] / gains.sum(),
        )
    del ds_dyn
    gc.collect()

    ds_full = lgb.Dataset(
        train_x,
        train_y,
        group=groups,
        init_score=init_scores,
        feature_name=full_names,
        free_raw_data=True,
    )
    model_full = lgb.train(params, ds_full, num_boost_round=350)
    model_full.save_model(str(AGY_DIR / "f5corr_super_full.txt"))
    logger.info("trained super_full (39 feats) in %.1fs", time.time() - started_at)
    gains_full = model_full.feature_importance("gain")
    for idx in np.argsort(-gains_full)[:10]:
        logger.info(
            "  full gain %-18s: %5.2f%%",
            full_names[idx],
            100.0 * gains_full[idx] / gains_full.sum(),
        )
    del ds_full
    gc.collect()

    row_weights = np.repeat(feed_weights, groups)
    ds_rw = lgb.Dataset(
        train_x[:, :N_DYN_FEATURES],
        train_y,
        weight=row_weights,
        group=groups,
        init_score=init_scores,
        feature_name=dyn_names,
        free_raw_data=True,
    )
    model_rw = lgb.train(params, ds_rw, num_boost_round=350)
    model_rw.save_model(str(AGY_DIR / "f5corr_super_rw.txt"))
    logger.info(
        "trained super_rw (36 feats, 3x prand) in %.1fs", time.time() - started_at
    )
    del ds_rw, row_weights
    gc.collect()
    return model_dyn, model_full, model_rw


def build_val_test_super_features() -> tuple[np.ndarray, np.ndarray]:
    """Считает 39 признаков для val (в мире val∪test) и для test (в мире test)."""
    names = json.loads((FRESH_DATA_DIR / "feat/val_v1_names.json").read_text())
    col_f5, col_f4 = names.index("f5"), names.index("f4")

    val_keys = np.load(FRESH_DATA_DIR / "feat/val_v1_K.npy")
    val_x_mm = np.load(FRESH_DATA_DIR / "feat/val_v1_X.npy", mmap_mode="r")
    val_ts = np.load(FRESH_DATA_DIR / "val/ts.npy").astype(np.int64)[val_keys[:, 0]]
    val_f4 = np.asarray(val_x_mm[:, col_f4], dtype=np.float32)
    val_f5 = np.asarray(val_x_mm[:, col_f5], dtype=np.float32)

    test_keys = np.load(FRESH_DATA_DIR / "feat/test_v1_K.npy")
    test_x_mm = np.load(FRESH_DATA_DIR / "feat/test_v1_X.npy", mmap_mode="r")
    test_ts = np.load(FRESH_DATA_DIR / "test/ts.npy").astype(np.int64)[test_keys[:, 0]]
    test_f4 = np.asarray(test_x_mm[:, col_f4], dtype=np.float32)
    test_f5 = np.asarray(test_x_mm[:, col_f5], dtype=np.float32)

    joint_feats = build_super_feats(
        np.concatenate([val_keys[:, 1], test_keys[:, 1]]),
        np.concatenate([val_ts, test_ts]),
        np.concatenate([val_f4, test_f4]),
        np.concatenate([val_f5, test_f5]),
        int(test_ts.max()),
    )
    val_feats = joint_feats[: len(val_keys)].copy()
    del joint_feats
    test_feats = build_super_feats(
        test_keys[:, 1], test_ts, test_f4, test_f5, int(test_ts.max())
    )
    return val_feats, test_feats


def load_c30_val_context() -> dict[str, np.ndarray]:
    """Загружает все слои c30 на val для точной оценки по чистым лентам, дням и срезам."""
    sizes = np.load(FRESH_DATA_DIR / "val/M.npy").astype(np.int64)
    starts = np.cumsum(sizes) - sizes
    feed_idx = np.repeat(np.arange(len(sizes)), sizes)
    feed_ids = np.repeat(
        np.load(FRESH_DATA_DIR / "val/feed_id.npy").astype(np.int32), sizes
    )
    item_ids = np.load(FRESH_DATA_DIR / "val/c_item_id.npy").astype(np.int32)
    target = np.load(FRESH_DATA_DIR / "val/c_target.npy").astype(np.float64)
    clean_mask = np.load(FRESH_DATA_DIR / "feat/val_clean_feed_mask.npy").astype(bool)
    feed_ts = np.load(FRESH_DATA_DIR / "val/ts.npy").astype(np.int64)
    day_ids = (feed_ts + MOSCOW_SHIFT) // SECONDS_PER_DAY
    is_day2 = day_ids > day_ids.min() + 1

    discounts = 1.0 / np.log2(np.arange(len(target)) - np.repeat(starts, sizes) + 2.0)
    ideal_order = np.lexsort((-target, feed_idx))
    ideal_dcg = np.bincount(
        feed_idx, (2.0 ** target[ideal_order] - 1.0) * discounts, minlength=len(sizes)
    )

    flat_val = RANKER_ARTIFACTS / "data/flat/val"
    hv_feeds = pl.read_parquet(
        flat_val / "feeds.parquet", columns=["fidx", "feed_id"]
    ).sort("fidx")
    hv_frame = pl.DataFrame(
        {
            "feed_id": hv_feeds["feed_id"]
            .to_numpy()[np.load(flat_val / "cand_fidx.npy")]
            .astype(np.int32),
            "item_id": np.load(flat_val / "cand_item_id.npy").astype(np.int32),
        }
    ).with_row_index("hv_row")
    key_frame = pl.DataFrame({"feed_id": feed_ids, "item_id": item_ids}).with_row_index(
        "row"
    )
    hv_idx = (
        key_frame.join(hv_frame, on=["feed_id", "item_id"], how="left")
        .sort("row")["hv_row"]
        .to_numpy()
    )

    pp4_full = z_feed(
        sum(
            z_feed(
                np.load(
                    RANKER_ARTIFACTS
                    / f"runs/predictions/nn_{member}_n2cpv3s3_val_oof.npy"
                ).astype(np.float64)[hv_idx],
                starts,
                sizes,
                feed_idx,
            )
            for member in PPOOL_MEMBERS
        ),
        starts,
        sizes,
        feed_idx,
    )
    pp4_nopop = z_feed(
        sum(
            z_feed(
                np.load(
                    AGY_PRED_DIR / f"nn_{member}_n2cpv3s3_nopop_val_oof.npy"
                ).astype(np.float64)[hv_idx],
                starts,
                sizes,
                feed_idx,
            )
            for member in PPOOL_MEMBERS
        ),
        starts,
        sizes,
        feed_idx,
    )
    fk3_frame = pl.read_parquet(FK3_VAL_PATH).select(
        [
            pl.col("feed_id").cast(pl.Int32),
            pl.col("item_id").cast(pl.Int32),
            pl.col("score").cast(pl.Float64),
        ]
    )
    val_fk3 = z_feed(
        key_frame.join(fk3_frame, on=["feed_id", "item_id"], how="left")
        .sort("row")["score"]
        .to_numpy(),
        starts,
        sizes,
        feed_idx,
    )

    val_base = np.load(CACHE_DIR / "val_layer_base.npy")
    val_adj = np.load(CACHE_DIR / "val_layer_adjustment.npy")
    val_lift = np.load(CACHE_DIR / "val_layer_lift.npy")
    val_mine = np.load(CACHE_DIR / "val_mine.npy")
    val_nets = np.load(CACHE_DIR / "val_networks.npy")
    val_pure = np.load(CACHE_DIR / "val_f5corr_pure.npy")
    anchor_z = z_feed(
        fast_rank(val_base + 1.25 * (val_adj + val_lift), starts, sizes),
        starts,
        sizes,
        feed_idx,
    )
    base_mix = anchor_z + val_mine
    base_means = np.add.reduceat(base_mix, starts) / sizes
    spread = np.sqrt(
        np.add.reduceat((base_mix - base_means[feed_idx]) ** 2, starts) / sizes
    )

    return {
        "sizes": sizes,
        "starts": starts,
        "feed_idx": feed_idx,
        "target": target,
        "clean": clean_mask,
        "day1": clean_mask & ~is_day2,
        "day2": clean_mask & is_day2,
        "discounts": discounts,
        "ideal_dcg": ideal_dcg,
        "val_base": val_base,
        "val_adj": val_adj,
        "val_lift": val_lift,
        "val_mine": val_mine,
        "val_nets": val_nets,
        "val_pure": val_pure,
        "anchor_z": anchor_z,
        "spread": spread,
        "hv_tail": 0.18 * val_fk3
        + 0.17 * z_feed(pp4_full + pp4_nopop, starts, sizes, feed_idx),
    }


def score_c30_variant(
    ctx: dict[str, np.ndarray], corr: np.ndarray, lam: float, anchor_z: np.ndarray
) -> np.ndarray:
    """Формула c30 на val с подстановкой коррекции corr и якоря anchor_z."""
    mixed = (
        anchor_z
        + (ctx["val_mine"] + lam * corr)
        + 0.04 * ctx["spread"][ctx["feed_idx"]] * ctx["val_nets"]
    )
    return z_feed(mixed, ctx["starts"], ctx["sizes"], ctx["feed_idx"]) + ctx["hv_tail"]


def report_super_variants(
    ctx: dict[str, np.ndarray],
    val_preds: dict[str, np.ndarray],
    val_has_next: np.ndarray,
) -> np.ndarray:
    """Сравнивает все варианты f5corr_super с эталоном c30 (0.65 * f5corr_pure)."""
    clean, day1, day2 = ctx["clean"], ctx["day1"], ctx["day2"]
    n_feeds = len(ctx["sizes"])
    ref_scores = score_c30_variant(ctx, ctx["val_pure"], 0.65, ctx["anchor_z"])
    ref_ndcg = compute_ndcg(
        ref_scores,
        ctx["target"],
        ctx["feed_idx"],
        ctx["discounts"],
        ctx["ideal_dcg"],
        n_feeds,
    )
    logger.info(
        "=== F5CORR_SUPER VS C30 (0.65*pure = %.5f) ===", ref_ndcg[clean].mean()
    )

    candidates = (
        ("super_dyn", val_preds["dyn"]),
        ("super_full", val_preds["full"]),
        ("super_rw", val_preds["rw"]),
        ("0.5*(dyn+rw)", 0.5 * (val_preds["dyn"] + val_preds["rw"])),
        ("0.5*(pure+dyn)", 0.5 * (ctx["val_pure"] + val_preds["dyn"])),
    )
    for label, arr in candidates:
        fstd_all = feed_std(arr, ctx["starts"], ctx["sizes"], ctx["feed_idx"])
        logger.info(
            "  [%s] std=%.4f fstd=%.4f std(~next)=%.4f corr(zm)=%+.4f corr(adj+lft)=%+.4f corr(pure)=%+.4f",
            label,
            arr.std(),
            fstd_all,
            arr[~val_has_next].std(),
            np.corrcoef(arr, ctx["val_mine"])[0, 1],
            np.corrcoef(arr, ctx["val_adj"] + ctx["val_lift"])[0, 1],
            np.corrcoef(arr, ctx["val_pure"])[0, 1],
        )
        for lam in (0.538, 0.65, 0.80, 1.00):
            cand_scores = score_c30_variant(ctx, arr, lam, ctx["anchor_z"])
            cand_ndcg = compute_ndcg(
                cand_scores,
                ctx["target"],
                ctx["feed_idx"],
                ctx["discounts"],
                ctx["ideal_dcg"],
                n_feeds,
            )
            delta = cand_ndcg - ref_ndcg
            stderr = delta[clean].std() / np.sqrt(clean.sum())
            logger.info(
                "    lam=%5.3f (fstd=%.4f) | cln=%+.5f±%.5f (d1=%+.5f d2=%+.5f)",
                lam,
                feed_std(lam * arr, ctx["starts"], ctx["sizes"], ctx["feed_idx"]),
                delta[clean].mean(),
                stderr,
                delta[day1].mean(),
                delta[day2].mean(),
            )
    return ref_ndcg


def report_anchor_and_lift(
    ctx: dict[str, np.ndarray],
    ref_ndcg: np.ndarray,
    val_dyn: np.ndarray,
    val_has_future: np.ndarray,
) -> None:
    """Проверяет подмешивание super_dyn в слой leak3/4/5 якоря и чувствительность к ext-lift."""
    clean, day1, day2 = ctx["clean"], ctx["day1"], ctx["day2"]
    n_feeds = len(ctx["sizes"])
    sup_cov = np.where(val_has_future, val_dyn - val_dyn[val_has_future].mean(), 0.0)
    scale_adj = ctx["val_adj"][val_has_future].std() / max(
        sup_cov[val_has_future].std(), 1e-6
    )
    logger.info(
        "=== ANCHOR LEAK3/4/5 BLEND & EXT-LIFT AUDIT (scale_adj=%.3f) ===", scale_adj
    )

    for alpha in (0.00, 0.25, 0.50, 0.75, 1.00):
        adj_new = (1.0 - alpha) * ctx["val_adj"] + alpha * (sup_cov * scale_adj)
        anchor_new = z_feed(
            fast_rank(
                ctx["val_base"] + 1.25 * (adj_new + ctx["val_lift"]),
                ctx["starts"],
                ctx["sizes"],
            ),
            ctx["starts"],
            ctx["sizes"],
            ctx["feed_idx"],
        )
        cand_scores = score_c30_variant(ctx, val_dyn, 0.65, anchor_new)
        cand_ndcg = compute_ndcg(
            cand_scores,
            ctx["target"],
            ctx["feed_idx"],
            ctx["discounts"],
            ctx["ideal_dcg"],
            n_feeds,
        )
        delta = cand_ndcg - ref_ndcg
        stderr = delta[clean].std() / np.sqrt(clean.sum())
        logger.info(
            "  anchor alpha=%.2f + 0.65*super_dyn | cln=%+.5f±%.5f (d1=%+.5f d2=%+.5f)",
            alpha,
            delta[clean].mean(),
            stderr,
            delta[day1].mean(),
            delta[day2].mean(),
        )

    for lift_mult in (0.0, 0.5, 1.0, 1.25):
        raw_lift = ctx["val_base"] + 1.25 * (
            ctx["val_adj"] + lift_mult * ctx["val_lift"]
        )
        anchor_lift = z_feed(
            fast_rank(raw_lift, ctx["starts"], ctx["sizes"]),
            ctx["starts"],
            ctx["sizes"],
            ctx["feed_idx"],
        )
        cand_scores = score_c30_variant(ctx, val_dyn, 0.65, anchor_lift)
        cand_ndcg = compute_ndcg(
            cand_scores,
            ctx["target"],
            ctx["feed_idx"],
            ctx["discounts"],
            ctx["ideal_dcg"],
            n_feeds,
        )
        delta = cand_ndcg - ref_ndcg
        stderr = delta[clean].std() / np.sqrt(clean.sum())
        logger.info(
            "  lift_mult=%4.2f + 0.65*super_dyn | cln=%+.5f±%.5f (d1=%+.5f d2=%+.5f)",
            lift_mult,
            delta[clean].mean(),
            stderr,
            delta[day1].mean(),
            delta[day2].mean(),
        )


def main() -> None:
    started_at = time.time()
    teacher_path = RANKER_ARTIFACTS / "teachers/teacher_div16.npy"
    while not teacher_path.exists():
        time.sleep(20)
    logger.info("found %s, starting (%.1fs)", teacher_path, time.time() - started_at)

    train_x, train_y, groups, init_scores, feed_weights = sample_train_worlds(
        teacher_path, N_WORLDS_TAKE
    )
    model_dyn, model_full, model_rw = train_models(
        train_x, train_y, groups, init_scores, feed_weights, started_at
    )
    del train_x, train_y, groups, init_scores, feed_weights
    gc.collect()

    val_feats, test_feats = build_val_test_super_features()
    val_preds = {
        "dyn": model_dyn.predict(val_feats[:, :N_DYN_FEATURES], num_threads=4).astype(
            np.float64
        ),
        "full": model_full.predict(val_feats, num_threads=4).astype(np.float64),
        "rw": model_rw.predict(val_feats[:, :N_DYN_FEATURES], num_threads=4).astype(
            np.float64
        ),
    }
    test_preds = {
        "dyn": model_dyn.predict(test_feats[:, :N_DYN_FEATURES], num_threads=4).astype(
            np.float64
        ),
        "full": model_full.predict(test_feats, num_threads=4).astype(np.float64),
        "rw": model_rw.predict(test_feats[:, :N_DYN_FEATURES], num_threads=4).astype(
            np.float64
        ),
    }
    for tag in ("dyn", "full", "rw"):
        np.save(CACHE_DIR / f"val_f5corr_super_{tag}.npy", val_preds[tag])
        np.save(CACHE_DIR / f"test_f5corr_super_{tag}.npy", test_preds[tag])

    val_has_next = np.isfinite(val_feats[:, 0])
    val_has_future = (
        np.isfinite(val_feats[:, 19]) | (val_feats[:, 31] > 0) | (val_feats[:, 32] > 0)
    )
    ctx = load_c30_val_context()
    ref_ndcg = report_super_variants(ctx, val_preds, val_has_next)
    report_anchor_and_lift(ctx, ref_ndcg, val_preds["dyn"], val_has_future)

    non_future = ~np.load(CACHE_DIR / "test_future.npy").astype(bool)
    test_adj = np.load(CACHE_DIR / "test_layer_adjustment.npy")
    test_lift = np.load(CACHE_DIR / "test_layer_lift.npy")
    test_zm = np.load(CACHE_DIR / "test_z_mine.npy")
    for tag in ("dyn", "full", "rw"):
        pred = test_preds[tag]
        logger.info(
            "test super_%s: std=%.4f corr(zm)=%+.4f corr(adj+lft)=%+.4f",
            tag,
            pred[non_future].std(),
            np.corrcoef(pred[non_future], test_zm[non_future])[0, 1],
            np.corrcoef(pred[non_future], (test_adj + test_lift)[non_future])[0, 1],
        )
    logger.info("TRAIN_F5CORR_SUPER_DONE (%.1fs)", time.time() - started_at)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )
    main()
