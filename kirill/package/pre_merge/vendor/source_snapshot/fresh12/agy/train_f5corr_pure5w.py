"""5-мировый ансамбль f5corr_pure_sc10 (ровно 22 чистых признака, 5 разных разбиений tr400 на 4-дневные миры).

Низкое потребление памяти (<= 4.5 ГБ RAM, num_threads=4): убирает дисперсию одного случайного разбиения seed=7
и снижает шум коррекции f5 без добавления коррелирующих с leak3/4/5 признаков.
"""

import gc
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import train_f5corr_super as super_mod


warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

FRESH_DATA = Path("work/fresh_1113/data")
AGY_DIR = Path("work/fresh12_1126/agy")
CACHE_DIR = AGY_DIR / "cache"
SECONDS_PER_DAY = 86_400
MOSCOW_SHIFT = 10_800
WORLD_SEEDS = (7, 17, 27, 37, 47)


def feed_z_by_id(scores: np.ndarray, feed_ids: np.ndarray) -> np.ndarray:
    """Внутриленточный z-score для tr400_v1_K."""
    counts = np.bincount(feed_ids)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    means = np.add.reduceat(scores, starts) / np.maximum(counts, 1)
    diff = scores - means[feed_ids]
    stds = np.sqrt(np.add.reduceat(diff * diff, starts) / np.maximum(counts, 1))
    return diff / (stds[feed_ids] + 1e-9)


def build_pure22_matrix(
    keys_tr: np.ndarray,
    f4_tr: np.ndarray,
    f5_tr: np.ndarray,
    feed_ts_tr: np.ndarray,
    zb_all: np.ndarray,
    test_feeds_per_day: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Строит 22 чистых признака f5corr_pure на 15 непересекающихся 4-дневных мирах tr400."""
    unique_feeds = np.unique(keys_tr[:, 0])
    days = (feed_ts_tr[unique_feeds].astype(np.int64) + MOSCOW_SHIFT) // SECONDS_PER_DAY
    blocks = (days - days.min()) // 4
    rng = np.random.default_rng(seed)
    world_of_feed = np.full(len(unique_feeds), -1, dtype=np.int64)
    n_worlds = 0
    for block_id in np.unique(blocks):
        idx = np.flatnonzero(blocks == block_id)
        n_days = len(np.unique(days[idx]))
        n_split = max(1, round(len(idx) / (test_feeds_per_day * n_days)))
        world_of_feed[idx] = n_worlds + rng.permutation(len(idx)) % n_split
        n_worlds += n_split
    row_world = world_of_feed[np.searchsorted(unique_feeds, keys_tr[:, 0])]

    n_total = len(keys_tr)
    matrix_x = np.empty((n_total, 22), dtype=np.float32)
    y_all = np.empty(n_total, dtype=np.float32)
    z_all = np.empty(n_total, dtype=np.float64)
    group_parts: list[np.ndarray] = []
    covs: list[float] = []
    cursor = 0

    for world_id in range(n_worlds):
        rows = np.flatnonzero(row_world == world_id)
        world_feeds = keys_tr[rows, 0]
        if not np.all(np.diff(world_feeds) >= 0):
            perm = np.argsort(world_feeds, kind="stable")
            rows = rows[perm]
            world_feeds = world_feeds[perm]
        row_ts = feed_ts_tr[world_feeds].astype(np.int64)
        world_f5 = f5_tr[rows]
        world_f4 = f4_tr[rows]
        feats39 = super_mod.build_super_feats(
            keys_tr[rows, 1].astype(np.int64),
            row_ts,
            world_f4,
            world_f5,
            int(row_ts.max()),
        )
        covs.append(float(np.isfinite(feats39[:, 0]).mean()))
        end = cursor + len(rows)
        matrix_x[cursor:end, :19] = feats39[:, :19]
        matrix_x[cursor:end, 19] = world_f5
        matrix_x[cursor:end, 20] = world_f4
        matrix_x[cursor:end, 21] = ((row_ts + MOSCOW_SHIFT) % SECONDS_PER_DAY) / 3600.0
        y_all[cursor:end] = keys_tr[rows, 2].astype(np.float32)
        z_all[cursor:end] = zb_all[rows]
        group_parts.append(
            np.unique(world_feeds, return_counts=True)[1].astype(np.int32)
        )
        cursor = end
        del feats39

    logger.info(
        "seed=%d built %d worlds, cov=%.4f, rows=%d",
        seed,
        n_worlds,
        float(np.mean(covs)),
        cursor,
    )
    return matrix_x, y_all, np.concatenate(group_parts), z_all


def build_eval_pure22() -> tuple[np.ndarray, np.ndarray]:
    """Строит 22 чистых признака на val (мир val∪test) и test (мир test)."""
    names = json.loads((FRESH_DATA / "feat/val_v1_names.json").read_text())
    col_f5, col_f4 = names.index("f5"), names.index("f4")

    val_k = np.load(FRESH_DATA / "feat/val_v1_K.npy")
    val_x_mm = np.load(FRESH_DATA / "feat/val_v1_X.npy", mmap_mode="r")
    val_ts = np.load(FRESH_DATA / "val/ts.npy").astype(np.int64)[val_k[:, 0]]
    val_f4 = np.asarray(val_x_mm[:, col_f4], dtype=np.float32)
    val_f5 = np.asarray(val_x_mm[:, col_f5], dtype=np.float32)

    tst_k = np.load(FRESH_DATA / "feat/test_v1_K.npy")
    tst_x_mm = np.load(FRESH_DATA / "feat/test_v1_X.npy", mmap_mode="r")
    tst_ts = np.load(FRESH_DATA / "test/ts.npy").astype(np.int64)[tst_k[:, 0]]
    tst_f4 = np.asarray(tst_x_mm[:, col_f4], dtype=np.float32)
    tst_f5 = np.asarray(tst_x_mm[:, col_f5], dtype=np.float32)

    val19 = super_mod.build_super_feats(
        np.concatenate([val_k[:, 1], tst_k[:, 1]]),
        np.concatenate([val_ts, tst_ts]),
        np.concatenate([val_f4, tst_f4]),
        np.concatenate([val_f5, tst_f5]),
        int(tst_ts.max()),
    )[: len(val_k), :19]
    tst19 = super_mod.build_super_feats(
        tst_k[:, 1], tst_ts, tst_f4, tst_f5, int(tst_ts.max())
    )[:, :19]

    val22 = np.column_stack(
        [val19, val_f5, val_f4, ((val_ts + MOSCOW_SHIFT) % SECONDS_PER_DAY) / 3600.0]
    ).astype(np.float32)
    tst22 = np.column_stack(
        [tst19, tst_f5, tst_f4, ((tst_ts + MOSCOW_SHIFT) % SECONDS_PER_DAY) / 3600.0]
    ).astype(np.float32)
    return val22, tst22


def main() -> None:
    started_at = time.time()
    names = json.loads((FRESH_DATA / "feat/val_v1_names.json").read_text())
    col_f5, col_f4 = names.index("f5"), names.index("f4")

    keys_tr = np.load(FRESH_DATA / "feat/tr400_v1_K.npy")
    x_tr_mm = np.load(FRESH_DATA / "feat/tr400_v1_X.npy", mmap_mode="r")
    f4_tr = np.asarray(x_tr_mm[:, col_f4], dtype=np.float32)
    f5_tr = np.asarray(x_tr_mm[:, col_f5], dtype=np.float32)
    feed_ts_tr = np.load(FRESH_DATA / "train/ts.npy")
    preds_nn = np.load(FRESH_DATA / "feat/tr400_nn_full_c.npy").astype(np.float64)
    zb_all = feed_z_by_id(preds_nn[:, 0] + 0.25 * preds_nn[:, 1], keys_tr[:, 0])
    del preds_nn
    test_feeds_per_day = len(np.load(FRESH_DATA / "test/ts.npy")) / 4.0

    val22, tst22 = build_eval_pure22()
    val_sum = np.zeros(len(val22), dtype=np.float64)
    tst_sum = np.zeros(len(tst22), dtype=np.float64)

    # Сид 7 уже обучен как f5corr_pure_sc10.txt — используем его напрямую и доучиваем ещё 4 сида
    base_model = lgb.Booster(model_file=str(AGY_DIR / "f5corr_pure_sc10.txt"))
    val_sum += base_model.predict(val22, num_threads=4)
    tst_sum += base_model.predict(tst22, num_threads=4)
    logger.info("loaded existing seed=7 model (%.1fs)", time.time() - started_at)

    for seed in WORLD_SEEDS[1:]:
        params = {
            "objective": "lambdarank",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_data_in_leaf": 300,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 10.0,
            "num_threads": 4,
            "seed": seed,
            "verbose": -1,
            "lambdarank_truncation_level": 300,
            "max_bin": 127,
        }
        matrix_x, y_all, groups, z_all = build_pure22_matrix(
            keys_tr, f4_tr, f5_tr, feed_ts_tr, zb_all, test_feeds_per_day, seed
        )
        dataset = lgb.Dataset(
            matrix_x,
            y_all,
            group=groups,
            init_score=z_all,
            params=params,
            free_raw_data=True,
        )
        dataset.construct()
        del matrix_x, y_all, groups, z_all
        gc.collect()
        model = lgb.train(params, dataset, num_boost_round=300)
        model.save_model(str(AGY_DIR / f"f5corr_pure_sc10_s{seed}.txt"))
        val_sum += model.predict(val22, num_threads=4)
        tst_sum += model.predict(tst22, num_threads=4)
        del dataset, model
        gc.collect()
        logger.info(
            "trained & predicted seed=%d (%.1fs)", seed, time.time() - started_at
        )

    val_5w = val_sum / len(WORLD_SEEDS)
    tst_5w = tst_sum / len(WORLD_SEEDS)
    np.save(CACHE_DIR / "val_f5corr_pure_5w.npy", val_5w)
    np.save(CACHE_DIR / "test_f5corr_pure_5w.npy", tst_5w)
    val_s7 = np.load(CACHE_DIR / "val_f5corr_pure.npy")
    tst_s7 = np.load(CACHE_DIR / "test_f5corr_pure.npy")
    logger.info(
        "SAVED 5w: val std=%.4f corr(s7)=%.5f | test std=%.4f corr(s7)=%.5f | done in %.1fs",
        val_5w.std(),
        np.corrcoef(val_5w, val_s7)[0, 1],
        tst_5w.std(),
        np.corrcoef(tst_5w, tst_s7)[0, 1],
        time.time() - started_at,
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )
    main()
