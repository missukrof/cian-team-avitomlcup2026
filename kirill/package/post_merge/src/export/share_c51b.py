"""Сборка и проверка поставки скоров c51b (Public LB 0.4041963692) и всех частей для стека с Сашей Красных.

Пишет в work/fresh12_1126/share_c51b/: финалы c51b (hmatch_val, val, zs_hmatch_val, test, zs_test),
все части в parts/ (включая hmatch_val для zero_p9_v33, 3 семейств Zero V3, f5corr и anchor), README.md и md5.json.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl


logger = logging.getLogger(__name__)

HOME = Path('work')
FRESH = HOME / 'fresh_1113/data'
AGY = HOME / 'fresh12_1126/agy'
SHARE_C36 = HOME / 'fresh12_1126/share_c36'
CADG_DIR = AGY / 'gemini_cadg'
ZERO_GROUPS = AGY / 'share_c51a/share_zero_groups'
VAL_KEYS_PATH = AGY / 'share_c51a/val_keys_1125.parquet'
VAL_KEYS_MD5 = 'b642c1576dca0fd6b93cdba08ce178c2'
SUBMITTED_C51B = AGY / 'subs/c51b_warmC_p9_v33_a45.parquet'
SUBMITTED_C51B_MD5 = '968ae1367ef9fb0a98cd3f2d6306959b'
SUBMITTED_C46A = AGY / 'subs/c46a_ensk3_pure_add06.parquet'
SAMPLE_SUB = HOME / 'avito_jupyter_bundle/work/data/competition/sample_submission.parquet'
OUTPUT = HOME / 'fresh12_1126/share_c51b'

VAL_ROWS = 1_389_971
TEST_ROWS = 2_904_806
VAL_FEEDS = 14_423
TEST_FEEDS = 28_595
SECONDS_PER_DAY = 86_400
MOSCOW_SHIFT = 10_800
LEAK_GAMMA = 1.25
F5_STRENGTH = 0.85
NETWORK_BETA = 0.04
G13_WEIGHT = 0.18
PPOOL_WEIGHT = 0.20
ENS_K3_WEIGHT = 0.06
C51B_ALPHA = 0.45
MAX_REPRO_DIFF = 1e-5
F5CORR_MODELS = (
    'f5corr_pure_sc10.txt',
    'f5corr_pure_sc10_s17.txt',
    'f5corr_pure_sc10_s27.txt',
    'f5corr_pure_sc10_s37.txt',
    'f5corr_pure_sc10_s47.txt',
)


@dataclass(frozen=True)
class FeedLayout:
    """Границы непрерывных лент в массиве кандидатов."""

    starts: np.ndarray
    sizes: np.ndarray
    feed_idx: np.ndarray


@dataclass(frozen=True)
class WorldIndex:
    """Отсортированные (item, ts) группы и f5-раны по val U test для товаров val."""

    uniq_items: np.ndarray
    starts: np.ndarray
    counts: np.ndarray
    g_ts: np.ndarray
    g_f5: np.ndarray
    g_k: np.ndarray
    g_cum_k: np.ndarray
    g_run: np.ndarray
    run_ts0: np.ndarray
    run_ts1: np.ndarray
    run_f5: np.ndarray
    g_key: np.ndarray
    ts_min: int


@dataclass(frozen=True)
class HorizonMasks:
    """Маски горизонта hmatch на val: будущий показ товара и следующая лента пользователя."""

    feed_horizon_sec: np.ndarray
    has_next_full: np.ndarray
    has_next_hmatch: np.ndarray
    future_feed_hmatch_rows: np.ndarray


def make_layout(feed_ids: np.ndarray) -> FeedLayout:
    """Строит FeedLayout для массива feed_id, сгруппированного блоками по лентам."""
    starts = np.r_[0, np.flatnonzero(feed_ids[1:] != feed_ids[:-1]) + 1].astype(np.int64)
    sizes = np.diff(np.r_[starts, len(feed_ids)]).astype(np.int64)
    feed_idx = np.repeat(np.arange(len(sizes), dtype=np.int64), sizes)
    return FeedLayout(starts=starts, sizes=sizes, feed_idx=feed_idx)


def z_by_feed(values: np.ndarray, layout: FeedLayout) -> np.ndarray:
    """Внутриленточная z-нормировка (x - mean) / max(std, 1e-6)."""
    arr = np.asarray(values, dtype=np.float64)
    means = np.add.reduceat(arr, layout.starts) / layout.sizes
    centered = arr - means[layout.feed_idx]
    stds = np.sqrt(np.add.reduceat(centered * centered, layout.starts) / layout.sizes)
    return centered / np.maximum(stds[layout.feed_idx], 1e-6)


def int_ranks_by_feed(values: np.ndarray, layout: FeedLayout) -> np.ndarray:
    """Целый ранг внутри ленты (число строго меньших значений), как blend.int_ranks."""
    ranks = np.empty(len(values), dtype=np.float64)
    for start, size in zip(layout.starts, layout.sizes, strict=True):
        chunk = values[start : start + size]
        ranks[start : start + size] = np.searchsorted(np.sort(chunk), chunk, side='left')
    return ranks


def load_parquet_aligned(path: Path, target_keys: pd.DataFrame) -> np.ndarray:
    """Читает parquet и выравнивает score строго по порядку строк target_keys."""
    frame = pd.read_parquet(path)
    same_order = (
        len(frame) == len(target_keys)
        and bool((frame['feed_id'].to_numpy() == target_keys['feed_id'].to_numpy()).all())
        and bool((frame['item_id'].to_numpy() == target_keys['item_id'].to_numpy()).all())
    )
    if same_order:
        return frame['score'].to_numpy(dtype=np.float64)
    src = frame.copy()
    src['dup'] = src.groupby(['feed_id', 'item_id']).cumcount()
    dst = target_keys[['feed_id', 'item_id']].copy()
    dst['dup'] = dst.groupby(['feed_id', 'item_id']).cumcount()
    merged = dst.merge(src, on=['feed_id', 'item_id', 'dup'], how='left')
    if merged['score'].isna().any():
        raise ValueError(f'{path.name}: пропуски после выравнивания ключей')
    return merged['score'].to_numpy(dtype=np.float64)


def prepare_world_index(
    val_items: np.ndarray,
    val_ts: np.ndarray,
    val_f5: np.ndarray,
    test_items: np.ndarray,
    test_ts: np.ndarray,
    test_f5: np.ndarray,
) -> WorldIndex:
    """Строит индекс (item, ts) групп и f5-ранов по val U test для товаров val."""
    test_mask = np.isin(test_items, np.unique(val_items))
    grouped = (
        pl.DataFrame(
            {
                'item': np.concatenate([val_items, test_items[test_mask]]),
                'ts': np.concatenate([val_ts, test_ts[test_mask]]),
                'f5': np.concatenate([val_f5, test_f5[test_mask]]),
            }
        )
        .sort(['item', 'ts'], maintain_order=True)
        .group_by(['item', 'ts'], maintain_order=True)
        .agg(pl.col('f5').first(), pl.len().alias('k'))
    )
    g_item = grouped['item'].to_numpy()
    g_ts = grouped['ts'].to_numpy().astype(np.int64)
    g_f5 = grouped['f5'].to_numpy().astype(np.float64)
    g_k = grouped['k'].to_numpy().astype(np.int64)

    uniq_items, starts, counts = np.unique(g_item, return_index=True, return_counts=True)
    is_new_item = np.zeros(len(g_item), dtype=bool)
    is_new_item[starts] = True
    is_new_run = is_new_item | (g_f5 != np.r_[np.nan, g_f5[:-1]])
    g_run = np.cumsum(is_new_run) - 1

    run_starts = np.flatnonzero(is_new_run)
    run_ends = np.r_[run_starts[1:], len(g_item)]
    cum_all = np.cumsum(g_k)
    g_cum_k = cum_all - np.repeat(np.r_[0, cum_all[starts[1:] - 1]], counts)

    ts_min = int(g_ts.min())
    g_key = np.repeat(np.arange(len(uniq_items), dtype=np.int64), counts) * (1 << 31) + (g_ts - ts_min)
    return WorldIndex(
        uniq_items=uniq_items,
        starts=starts,
        counts=counts,
        g_ts=g_ts,
        g_f5=g_f5,
        g_k=g_k,
        g_cum_k=g_cum_k,
        g_run=g_run,
        run_ts0=g_ts[run_starts],
        run_ts1=g_ts[run_ends - 1],
        run_f5=g_f5[run_starts],
        g_key=g_key,
        ts_min=ts_min,
    )


def _compute_fmax_fmin(
    g_f5: np.ndarray, pos: np.ndarray, end: np.ndarray, has_next: np.ndarray, f5_cur: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Считает max и min f5 на полуинтервале [pos, end) для запросов с будущим показом."""
    fmax = f5_cur.copy()
    fmin = f5_cur.copy()
    for query_idx in np.flatnonzero(has_next):
        segment = g_f5[pos[query_idx] : end[query_idx]]
        fmax[query_idx] = segment.max()
        fmin[query_idx] = segment.min()
    return fmax, fmin


def build_f5corr_raw19(
    world: WorldIndex,
    val_items: np.ndarray,
    val_ts: np.ndarray,
    row_cutoffs: np.ndarray,
) -> np.ndarray:
    """Считает 19 признаков динамики f5corr при per-row обрезке будущего <= row_cutoffs."""
    item_idx = np.searchsorted(world.uniq_items, val_items)
    queries = pl.DataFrame(
        {
            'item_idx': item_idx.astype(np.int32),
            'ts': val_ts.astype(np.int64),
            'cut': row_cutoffs.astype(np.int64),
            'row': np.arange(len(val_items), dtype=np.int32),
        }
    )
    uniq_q = queries.select(['item_idx', 'ts', 'cut']).unique(maintain_order=True)
    uq_item = uniq_q['item_idx'].to_numpy().astype(np.int64)
    uq_ts = uniq_q['ts'].to_numpy().astype(np.int64)
    uq_cut = uniq_q['cut'].to_numpy().astype(np.int64)

    shift = 1 << 31
    pos = np.searchsorted(world.g_key, uq_item * shift + (uq_ts - world.ts_min), side='left')
    end = np.searchsorted(world.g_key, uq_item * shift + (uq_cut - world.ts_min), side='right')
    slice_start = world.starts[uq_item]
    end = np.minimum(end, slice_start + world.counts[uq_item])

    f5_cur, ts_cur, k_cur = world.g_f5[pos], world.g_ts[pos], world.g_k[pos]
    cum_cur, tot_end, ts_last = world.g_cum_k[pos], world.g_cum_k[end - 1], world.g_ts[end - 1]
    has_next, has_next2, has_prev = (pos + 1) < end, (pos + 2) < end, pos > slice_start
    pos_n1, pos_n2, pos_p1 = (
        np.where(has_next, pos + 1, pos),
        np.where(has_next2, pos + 2, pos),
        np.where(has_prev, pos - 1, pos),
    )

    cur_r, end_r, start_r = world.g_run[pos], world.g_run[end - 1], world.g_run[slice_start]
    has_nr, has_nr2, has_pr = cur_r < end_r, (cur_r + 1) < end_r, cur_r > start_r
    nr_idx = np.where(has_nr, cur_r + 1, cur_r)
    nr2_idx = np.where(has_nr2, cur_r + 2, cur_r)
    pr_idx = np.where(has_pr, cur_r - 1, cur_r)
    r_ts1_cur = np.where(cur_r == end_r, ts_last, world.run_ts1[cur_r])
    fmax, fmin = _compute_fmax_fmin(world.g_f5, pos, end, has_next, f5_cur)

    mat_q = np.column_stack(
        [
            np.where(has_next, world.g_f5[pos_n1] - f5_cur, np.nan),
            np.where(has_next, (world.g_ts[pos_n1] - ts_cur).astype(np.float64), np.nan),
            np.where(has_prev, f5_cur - world.g_f5[pos_p1], np.nan),
            np.where(has_prev, (ts_cur - world.g_ts[pos_p1]).astype(np.float64), np.nan),
            np.where(has_next2, world.g_f5[pos_n2] - f5_cur, np.nan),
            fmax - f5_cur,
            fmin - f5_cur,
            (tot_end - cum_cur).astype(np.float64),
            (cum_cur - k_cur).astype(np.float64),
            k_cur.astype(np.float64),
            (ts_last - ts_cur).astype(np.float64),
            np.where(has_nr, world.run_f5[nr_idx] - f5_cur, np.nan),
            np.where(has_nr, (world.run_ts0[nr_idx] - ts_cur).astype(np.float64), np.nan),
            np.where(has_nr2, world.run_f5[nr2_idx] - f5_cur, np.nan),
            np.where(has_nr2, (world.run_ts0[nr2_idx] - ts_cur).astype(np.float64), np.nan),
            np.where(has_pr, f5_cur - world.run_f5[pr_idx], np.nan),
            (ts_cur - world.run_ts0[cur_r]).astype(np.float64),
            (r_ts1_cur - ts_cur).astype(np.float64),
            np.where(has_nr, (world.run_f5[nr_idx] - f5_cur) / (f5_cur + 0.02), np.nan),
        ]
    ).astype(np.float32)

    mapped = (
        queries.join(uniq_q.with_row_index('q_idx'), on=['item_idx', 'ts', 'cut'], how='left')
        .sort('row')['q_idx']
        .to_numpy()
    )
    return np.ascontiguousarray(mat_q[mapped], dtype=np.float32)


def _future_feed_within_horizon(val_feed_ts: np.ndarray, feed_horizon_sec: np.ndarray) -> np.ndarray:
    """Флаг ленты val, у пользователя которой следующая лента в val попадает в t + horizon."""
    user_ids = np.load(FRESH / 'val/user_id.npy').astype(np.int64)
    by_user: dict[int, list[tuple[int, int]]] = {}
    for feed_pos, (uid, ts_val) in enumerate(zip(user_ids, val_feed_ts, strict=True)):
        if uid > 0:
            by_user.setdefault(int(uid), []).append((int(ts_val), feed_pos))
    next_user_ts = np.full(len(val_feed_ts), np.iinfo(np.int64).max, dtype=np.int64)
    for entries in by_user.values():
        entries.sort()
        for idx in range(len(entries) - 1):
            ts_cur, pos_cur = entries[idx]
            ts_nxt, _ = entries[idx + 1]
            if ts_nxt > ts_cur:
                next_user_ts[pos_cur] = ts_nxt
    return next_user_ts <= (val_feed_ts + feed_horizon_sec)


def compute_val_f5corr_and_masks(
    feed_horizon_sec: np.ndarray, val_f5corr_ref: np.ndarray, val_layout: FeedLayout
) -> tuple[np.ndarray, HorizonMasks]:
    """Пересчитывает 5 LightGBM f5corr на горизонте feed_horizon_sec и строит HorizonMasks."""
    names = json.loads((FRESH / 'feat/val_v1_names.json').read_text())
    col_f5, col_f4 = names.index('f5'), names.index('f4')

    val_k = np.load(FRESH / 'feat/val_v1_K.npy')
    val_x = np.load(FRESH / 'feat/val_v1_X.npy', mmap_mode='r')
    val_feed_ts = np.load(FRESH / 'val/ts.npy').astype(np.int64)
    val_ts = val_feed_ts[val_k[:, 0]]
    val_f4 = np.asarray(val_x[:, col_f4], dtype=np.float32)
    val_f5 = np.asarray(val_x[:, col_f5], dtype=np.float32)

    test_k = np.load(FRESH / 'feat/test_v1_K.npy')
    test_x = np.load(FRESH / 'feat/test_v1_X.npy', mmap_mode='r')
    test_ts = np.load(FRESH / 'test/ts.npy').astype(np.int64)[test_k[:, 0]]
    test_f5 = np.asarray(test_x[:, col_f5], dtype=np.float32)

    world = prepare_world_index(val_k[:, 1], val_ts, val_f5, test_k[:, 1], test_ts, test_f5)
    hour = ((val_ts + MOSCOW_SHIFT) % SECONDS_PER_DAY) / 3600.0
    models = [lgb.Booster(model_file=str(AGY / name)) for name in F5CORR_MODELS]

    full19 = build_f5corr_raw19(world, val_k[:, 1], val_ts, np.full(len(val_k), int(test_ts.max()), dtype=np.int64))
    full22 = np.column_stack([full19, val_f5, val_f4, hour]).astype(np.float32)
    pred_full = np.mean([mdl.predict(full22, num_threads=4) for mdl in models], axis=0)
    self_diff = float(np.abs(pred_full - val_f5corr_ref).mean())
    self_corr = float(np.corrcoef(pred_full, val_f5corr_ref)[0, 1])
    logger.info('F5CORR SELF-TEST (val U test full): mean_abs=%.2e corr=%.7f', self_diff, self_corr)
    if self_diff > 1e-3 or self_corr < 0.9999:
        raise ValueError(f'f5corr self-test failed: mean_abs={self_diff} corr={self_corr}')

    hm19 = build_f5corr_raw19(world, val_k[:, 1], val_ts, val_ts + feed_horizon_sec[val_k[:, 0]])
    hm22 = np.column_stack([hm19, val_f5, val_f4, hour]).astype(np.float32)
    pred_hm = np.mean([mdl.predict(hm22, num_threads=4) for mdl in models], axis=0)
    has_next_full = np.isfinite(full19[:, 0])
    has_next_hm = np.isfinite(hm19[:, 0])
    future_hm_feeds = _future_feed_within_horizon(val_feed_ts, feed_horizon_sec)
    logger.info(
        'F5CORR HMATCH | has_next full=%.4f hmatch=%.4f | future_feeds val=25 hmatch=%d | corr=%.4f',
        float(has_next_full.mean()),
        float(has_next_hm.mean()),
        int(future_hm_feeds.sum()),
        float(np.corrcoef(pred_full, pred_hm)[0, 1]),
    )
    masks = HorizonMasks(
        feed_horizon_sec=feed_horizon_sec,
        has_next_full=has_next_full,
        has_next_hmatch=has_next_hm,
        future_feed_hmatch_rows=np.repeat(future_hm_feeds.astype(np.float64), val_layout.sizes),
    )
    return pred_hm.astype(np.float64), masks


def c10_core_np(
    layout: FeedLayout,
    anchor: np.ndarray,
    mine: np.ndarray,
    f5corr: np.ndarray,
    nets: np.ndarray,
) -> np.ndarray:
    """Ядро c10: z(anchor + mine + 0.85 * f5corr + 0.04 * sigma(anchor + mine) * nets)."""
    base = anchor + mine
    means = np.add.reduceat(base, layout.starts) / layout.sizes
    spread = np.sqrt(np.add.reduceat((base - means[layout.feed_idx]) ** 2, layout.starts) / layout.sizes)
    return z_by_feed(base + F5_STRENGTH * f5corr + NETWORK_BETA * spread[layout.feed_idx] * nets, layout)


def build_anchor_variants_val(layout: FeedLayout, masks: HorizonMasks) -> dict[str, np.ndarray]:
    """Строит anchor_zs и честные hmatch-версии anchor и anchor_zs с обрезкой flags/adj/lift."""
    base_l = np.load(AGY / 'cache/val_layer_base.npy').astype(np.float64)
    flags_l = np.load(AGY / 'cache/val_layer_flags.npy').astype(np.float64)
    adj_l = np.load(AGY / 'cache/val_layer_adjustment.npy').astype(np.float64)
    lift_l = np.load(AGY / 'cache/val_layer_lift.npy').astype(np.float64)

    flags_hm = np.where(masks.future_feed_hmatch_rows > 0.5, flags_l, 0.0)
    adj_hm = np.where(masks.has_next_hmatch, adj_l, 0.0)
    lift_hm = np.where(masks.has_next_hmatch, lift_l, 0.0)
    logger.info(
        'ANCHOR HMATCH MASK | adj %.4f -> %.4f | lift %.4f -> %.4f | flags nz %d -> %d',
        float((adj_l != 0).mean()),
        float((adj_hm != 0).mean()),
        float((lift_l != 0).mean()),
        float((lift_hm != 0).mean()),
        int((flags_l != 0).sum()),
        int((flags_hm != 0).sum()),
    )
    return {
        'anchor_zs': z_by_feed(int_ranks_by_feed(base_l + flags_l + LEAK_GAMMA * adj_l, layout), layout),
        'anchor_hmatch': z_by_feed(
            int_ranks_by_feed(base_l + flags_hm + LEAK_GAMMA * (adj_hm + lift_hm), layout), layout
        ),
        'anchor_zs_hmatch': z_by_feed(int_ranks_by_feed(base_l + flags_hm + LEAK_GAMMA * adj_hm, layout), layout),
    }


def build_anchor_zs_test(layout: FeedLayout, perm: np.ndarray) -> np.ndarray:
    """Якорь без ext-lift на test: z целых рангов (base + flags + 1.25 * adjustment)."""
    layers = (
        np.load(AGY / 'cache/test_layer_base.npy').astype(np.float64)
        + np.load(AGY / 'cache/test_layer_flags.npy').astype(np.float64)
        + LEAK_GAMMA * np.load(AGY / 'cache/test_layer_adjustment.npy').astype(np.float64)
    )[perm]
    return z_by_feed(int_ranks_by_feed(layers, layout), layout)


def compute_ndcg_metric_py(scores: np.ndarray, targets: np.ndarray, layout: FeedLayout) -> float:
    """Точный полный NDCG без отсечки (pessimistic ties) по avito_repro.mix.metric.ndcg_feed."""
    sys.path.insert(0, str(HOME / 'fresh12_1126/repo_c36/src'))
    from avito_repro.mix.metric import ndcg_feed  # noqa: PLC0415

    per_feed = np.array(
        [
            ndcg_feed(scores[start : start + size], targets[start : start + size])
            for start, size in zip(layout.starts, layout.sizes, strict=True)
        ],
        dtype=np.float64,
    )
    return float(per_feed.mean())


def write_parquet(
    keys: pd.DataFrame, layout: FeedLayout, path: Path, score: np.ndarray, allow_constant_feeds: bool = False
) -> str:
    """Пишет parquet (feed_id int32, item_id int32, score float32) с проверкой NaN и константных лент."""
    arr = np.asarray(score, dtype=np.float32)
    if len(arr) != len(keys) or not np.isfinite(arr).all():
        raise ValueError(f'{path.name}: неверная длина или NaN/Inf')
    if not allow_constant_feeds:
        const_feeds = sum(
            1
            for start, size in zip(layout.starts, layout.sizes, strict=True)
            if size > 1 and float(arr[start : start + size].max()) == float(arr[start : start + size].min())
        )
        if const_feeds > 0:
            raise ValueError(f'{path.name}: найдено {const_feeds} константных лент')
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            'feed_id': keys['feed_id'].astype(np.int32),
            'item_id': keys['item_id'].astype(np.int32),
            'score': arr,
        }
    )
    frame.to_parquet(path, index=False)
    return hashlib.md5(path.read_bytes()).hexdigest()


def _load_c36_base_parts(split_name: str, keys: pd.DataFrame) -> dict[str, np.ndarray]:
    """Загружает готовые части share_c36 и anchor_noleak, выровненные по keys."""
    parts_dir = SHARE_C36 / 'parts'
    part_names = (
        'anchor',
        'mine',
        'f5corr',
        'nets',
        'g13',
        'g13_zs',
        'ppool',
        'ppool_zs',
        'c10core',
        'c10core_zs',
        'future_feed',
    )
    loaded = {name: load_parquet_aligned(parts_dir / f'{split_name}_{name}.parquet', keys) for name in part_names}
    loaded['c36_main'] = load_parquet_aligned(SHARE_C36 / f'{split_name}_main.parquet', keys)
    loaded['c36_zs'] = load_parquet_aligned(SHARE_C36 / f'{split_name}_zs.parquet', keys)
    loaded['anchor_noleak'] = load_parquet_aligned(
        HOME / f'fresh11_1124/share_c10/anchor_noleak_{split_name}.parquet', keys
    )
    if split_name == 'test':
        loaded['future_override'] = load_parquet_aligned(parts_dir / 'test_future_override.parquet', keys)
    return loaded


def _load_ens_k3(split_name: str, layout: FeedLayout, perm: np.ndarray | None = None) -> np.ndarray:
    """Считает ens_k3 = z(0.50 * z(tabr_k3) + 0.50 * z(cadg_k3)) на split_name."""
    cadg = np.load(CADG_DIR / f'k3/{split_name}_pred_ema_k3.npy').astype(np.float64)
    tabr = np.load(CADG_DIR / f'tabr_conv_v2/{split_name}_pred_ema_k3.npy').astype(np.float64)
    if perm is not None:
        cadg = cadg[perm]
        tabr = tabr[perm]
    return z_by_feed(
        0.50 * z_by_feed(tabr[:, 0] + 0.25 * tabr[:, 1], layout)
        + 0.50 * z_by_feed(cadg[:, 0] + 0.25 * cadg[:, 1], layout),
        layout,
    )


def _assemble_val_scores(
    val_keys: pd.DataFrame, layout: FeedLayout, feed_horizon_sec: np.ndarray
) -> tuple[dict[str, tuple[np.ndarray, bool]], HorizonMasks]:
    """Собирает словарь (массив, allow_const) всех val-частей и финалов c51b."""
    base = _load_c36_base_parts('val', val_keys)
    f5corr_hm, masks = compute_val_f5corr_and_masks(feed_horizon_sec, base['f5corr'], layout)
    anc_var = build_anchor_variants_val(layout, masks)

    c10_chk = c10_core_np(layout, base['anchor'], base['mine'], base['f5corr'], base['nets'])
    logger.info('VAL CHECK c10core repro max_diff=%.2e', float(np.abs(c10_chk - base['c10core']).max()))
    c10_hm = c10_core_np(layout, anc_var['anchor_hmatch'], base['mine'], f5corr_hm, base['nets'])
    c10_zs_hm = c10_core_np(layout, anc_var['anchor_zs_hmatch'], base['mine'], f5corr_hm, base['nets'])
    c36_hm = c10_hm + G13_WEIGHT * base['g13'] + PPOOL_WEIGHT * base['ppool']
    c36_zs_hm = c10_zs_hm + G13_WEIGHT * base['g13_zs'] + PPOOL_WEIGHT * base['ppool_zs']

    ens_k3 = _load_ens_k3('val', layout)
    c46a_main = base['c36_main'] + ENS_K3_WEIGHT * ens_k3
    c46a_hm = c36_hm + ENS_K3_WEIGHT * ens_k3
    c46a_zs_hm = c36_zs_hm + ENS_K3_WEIGHT * ens_k3

    zt33_k1 = np.load(ZERO_GROUPS / 'zero_tabr_v33_val_4d_k1.npy').astype(np.float64)
    zu3_k1 = np.load(ZERO_GROUPS / 'zero_unet_v3_val_4d_k1.npy').astype(np.float64)
    zpg_k1 = np.load(ZERO_GROUPS / 'zero_pairgraph_v33_val_4d_k1.npy').astype(np.float64)
    zt32_k1 = np.load(ZERO_GROUPS / 'zero_tabr_v32_val_4d_k1.npy').astype(np.float64)
    zp9_k1 = z_by_feed((zt33_k1 + zu3_k1 + zpg_k1) / 3.0, layout)

    zt33_hm = np.load(ZERO_GROUPS / 'zero_tabr_v33_val_hmatch_k1.npy').astype(np.float64)
    zu3_hm = np.load(ZERO_GROUPS / 'zero_unet_v3_val_hmatch_k1.npy').astype(np.float64)
    zpg_hm = np.load(ZERO_GROUPS / 'zero_pairgraph_v33_val_hmatch_k1.npy').astype(np.float64)
    zt32_hm = np.load(ZERO_GROUPS / 'zero_tabr_v32_val_hmatch_k1.npy').astype(np.float64)
    zp9_hm = z_by_feed((zt33_hm + zu3_hm + zpg_hm) / 3.0, layout)
    zp9_old = np.load(ZERO_GROUPS / 'zero_p9_v33_val_old.npy').astype(np.float64)

    c51b_val = (1.0 - C51B_ALPHA) * z_by_feed(c46a_main, layout) + C51B_ALPHA * zp9_k1
    c51b_hm_val = (1.0 - C51B_ALPHA) * z_by_feed(c46a_hm, layout) + C51B_ALPHA * zp9_hm
    c51b_zs_hm_val = (1.0 - C51B_ALPHA) * z_by_feed(c46a_zs_hm, layout) + C51B_ALPHA * zp9_hm

    items: dict[str, tuple[np.ndarray, bool]] = {
        'c51b_val.parquet': (c51b_val, False),
        'c51b_hmatch_val.parquet': (c51b_hm_val, False),
        'c51b_zs_hmatch_val.parquet': (c51b_zs_hm_val, False),
        'parts/zero_p9_v33_val.parquet': (zp9_k1, False),
        'parts/zero_p9_v33_hmatch_val.parquet': (zp9_hm, False),
        'parts/zero_p9_v33_old_val.parquet': (zp9_old, False),
        'parts/zero_tabr_v33_val.parquet': (zt33_k1, False),
        'parts/zero_tabr_v33_hmatch_val.parquet': (zt33_hm, False),
        'parts/zero_unet_v3_val.parquet': (zu3_k1, False),
        'parts/zero_unet_v3_hmatch_val.parquet': (zu3_hm, False),
        'parts/zero_pairgraph_v33_val.parquet': (zpg_k1, False),
        'parts/zero_pairgraph_v33_hmatch_val.parquet': (zpg_hm, False),
        'parts/zero_tabr_v32_val.parquet': (zt32_k1, False),
        'parts/zero_tabr_v32_hmatch_val.parquet': (zt32_hm, False),
        'parts/c46a_main_val.parquet': (c46a_main, False),
        'parts/c46a_main_hmatch_val.parquet': (c46a_hm, False),
        'parts/c46a_zs_hmatch_val.parquet': (c46a_zs_hm, False),
        'parts/c36_main_val.parquet': (base['c36_main'], False),
        'parts/c36_main_hmatch_val.parquet': (c36_hm, False),
        'parts/c36_zs_val.parquet': (base['c36_zs'], False),
        'parts/c36_zs_hmatch_val.parquet': (c36_zs_hm, False),
        'parts/c10core_val.parquet': (base['c10core'], False),
        'parts/c10core_hmatch_val.parquet': (c10_hm, False),
        'parts/c10core_zs_val.parquet': (base['c10core_zs'], False),
        'parts/c10core_zs_hmatch_val.parquet': (c10_zs_hm, False),
        'parts/anchor_val.parquet': (base['anchor'], False),
        'parts/anchor_hmatch_val.parquet': (anc_var['anchor_hmatch'], False),
        'parts/anchor_zs_val.parquet': (anc_var['anchor_zs'], False),
        'parts/anchor_zs_hmatch_val.parquet': (anc_var['anchor_zs_hmatch'], False),
        'parts/anchor_noleak_val.parquet': (base['anchor_noleak'], False),
        'parts/mine_val.parquet': (base['mine'], False),
        'parts/f5corr_val.parquet': (base['f5corr'], False),
        'parts/f5corr_hmatch_val.parquet': (f5corr_hm, False),
        'parts/nets_val.parquet': (base['nets'], False),
        'parts/g13_val.parquet': (base['g13'], False),
        'parts/g13_zs_val.parquet': (base['g13_zs'], False),
        'parts/ppool_val.parquet': (base['ppool'], False),
        'parts/ppool_zs_val.parquet': (base['ppool_zs'], False),
        'parts/ens_k3_val.parquet': (ens_k3, False),
        'parts/rule_future_feed_val.parquet': (base['future_feed'], True),
        'parts/rule_future_feed_hmatch_val.parquet': (masks.future_feed_hmatch_rows, True),
    }
    return items, masks


def build_val_pack(
    val_keys: pd.DataFrame, layout: FeedLayout, feed_horizon_sec: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, str], HorizonMasks]:
    """Собирает и записывает все val-части и финалы c51b."""
    items, masks = _assemble_val_scores(val_keys, layout, feed_horizon_sec)
    md5s = {
        rel: write_parquet(val_keys, layout, OUTPUT / rel, arr, allow_const)
        for rel, (arr, allow_const) in items.items()
    }
    return {rel: arr for rel, (arr, _) in items.items()}, md5s, masks


def _build_test_permutations(test_keys: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Строит перестановки fresh_1113 -> test_keys и share_c36/build11 -> test_keys."""
    tk_dup = test_keys.copy()
    tk_dup['dup'] = tk_dup.groupby(['feed_id', 'item_id']).cumcount()

    sz_fr = np.load(FRESH / 'test/M.npy').astype(np.int64)
    fr_df = pd.DataFrame(
        {
            'feed_id': np.repeat(np.load(FRESH / 'test/feed_id.npy'), sz_fr).astype(np.int32),
            'item_id': np.load(FRESH / 'test/c_item_id.npy').astype(np.int32),
            'fr_row': np.arange(TEST_ROWS, dtype=np.int64),
        }
    )
    fr_df['dup'] = fr_df.groupby(['feed_id', 'item_id']).cumcount()
    to_fr = tk_dup.merge(fr_df, on=['feed_id', 'item_id', 'dup'], how='left')['fr_row'].to_numpy(dtype=np.int64)

    b11_df = pd.read_parquet(SHARE_C36 / 'test_main.parquet', columns=['feed_id', 'item_id'])
    b11_df['b11_row'] = np.arange(TEST_ROWS, dtype=np.int64)
    b11_df['dup'] = b11_df.groupby(['feed_id', 'item_id']).cumcount()
    to_b11 = tk_dup.merge(b11_df, on=['feed_id', 'item_id', 'dup'], how='left')['b11_row'].to_numpy(dtype=np.int64)
    return to_fr, to_b11


def build_test_pack() -> tuple[pd.DataFrame, FeedLayout, dict[str, np.ndarray], dict[str, str]]:
    """Собирает и проверяет все test-части и финал c51b до правила future_feed=0.0."""
    if hashlib.md5(SUBMITTED_C51B.read_bytes()).hexdigest() != SUBMITTED_C51B_MD5:
        raise ValueError('md5 отправленного c51b не совпадает с эталоном')
    sub_c51b = pd.read_parquet(SUBMITTED_C51B)
    test_keys = sub_c51b[['feed_id', 'item_id']].copy()
    layout = make_layout(test_keys['feed_id'].to_numpy())
    if len(test_keys) != TEST_ROWS or len(layout.sizes) != TEST_FEEDS:
        raise ValueError(f'Неверный размер test: {len(test_keys)} / {len(layout.sizes)}')

    to_fr, to_b11 = _build_test_permutations(test_keys)
    base = _load_c36_base_parts('test', test_keys)
    anchor_zs = build_anchor_zs_test(layout, to_b11)
    ens_k3 = _load_ens_k3('test', layout, to_b11)
    c46a_main = base['c36_main'] + ENS_K3_WEIGHT * ens_k3
    c46a_zs = base['c36_zs'] + ENS_K3_WEIGHT * ens_k3

    non_future = base['future_feed'] == 0.0
    sub_c46a = load_parquet_aligned(SUBMITTED_C46A, test_keys)
    c46a_diff = float(np.abs(c46a_main[non_future] - sub_c46a[non_future]).max())
    logger.info('TEST CHECK c46a_main (non-future) vs submitted c46a: max_diff=%.2e', c46a_diff)
    if c46a_diff > MAX_REPRO_DIFF:
        raise ValueError(f'c46a test reproduction failed: {c46a_diff}')

    zt33 = np.load(ZERO_GROUPS / 'zero_tabr_v33_test.npy').astype(np.float64)[to_fr]
    zu3 = np.load(ZERO_GROUPS / 'zero_unet_v3_test.npy').astype(np.float64)[to_fr]
    zpg = np.load(ZERO_GROUPS / 'zero_pairgraph_v33_test.npy').astype(np.float64)[to_fr]
    zt32 = np.load(ZERO_GROUPS / 'zero_tabr_v32_test.npy').astype(np.float64)[to_fr]
    zp9 = z_by_feed((zt33 + zu3 + zpg) / 3.0, layout)

    c51b_test = (1.0 - C51B_ALPHA) * z_by_feed(c46a_main, layout) + C51B_ALPHA * zp9
    c51b_zs_test = (1.0 - C51B_ALPHA) * z_by_feed(c46a_zs, layout) + C51B_ALPHA * zp9

    c51b_after = np.where(base['future_feed'] > 0.5, 0.0, c51b_test).astype(np.float32)
    c51b_diff = float(np.abs(c51b_after.astype(np.float64) - sub_c51b['score'].to_numpy(dtype=np.float64)).max())
    logger.info('TEST CHECK c51b + future_feed=0.0 vs SUBMITTED c51b (LB 0.404196): max_diff=%.2e', c51b_diff)
    if c51b_diff > MAX_REPRO_DIFF:
        raise ValueError(f'c51b test reproduction failed: {c51b_diff}')

    test_items: dict[str, tuple[np.ndarray, bool]] = {
        'c51b_test.parquet': (c51b_test, False),
        'c51b_zs_test.parquet': (c51b_zs_test, False),
        'parts/zero_p9_v33_test.parquet': (zp9, False),
        'parts/zero_tabr_v33_test.parquet': (zt33, False),
        'parts/zero_unet_v3_test.parquet': (zu3, False),
        'parts/zero_pairgraph_v33_test.parquet': (zpg, False),
        'parts/zero_tabr_v32_test.parquet': (zt32, False),
        'parts/c46a_main_test.parquet': (c46a_main, False),
        'parts/c46a_zs_test.parquet': (c46a_zs, False),
        'parts/c36_main_test.parquet': (base['c36_main'], False),
        'parts/c36_zs_test.parquet': (base['c36_zs'], False),
        'parts/c10core_test.parquet': (base['c10core'], False),
        'parts/c10core_zs_test.parquet': (base['c10core_zs'], False),
        'parts/anchor_test.parquet': (base['anchor'], False),
        'parts/anchor_zs_test.parquet': (anchor_zs, False),
        'parts/anchor_noleak_test.parquet': (base['anchor_noleak'], False),
        'parts/mine_test.parquet': (base['mine'], False),
        'parts/f5corr_test.parquet': (base['f5corr'], False),
        'parts/nets_test.parquet': (base['nets'], False),
        'parts/g13_test.parquet': (base['g13'], False),
        'parts/g13_zs_test.parquet': (base['g13_zs'], False),
        'parts/ppool_test.parquet': (base['ppool'], False),
        'parts/ppool_zs_test.parquet': (base['ppool_zs'], False),
        'parts/ens_k3_test.parquet': (ens_k3, False),
        'parts/rule_future_feed_test.parquet': (base['future_feed'], True),
        'parts/rule_c36_future_override_test.parquet': (base['future_override'], False),
    }
    md5s = {
        rel: write_parquet(test_keys, layout, OUTPUT / rel, arr, allow_const)
        for rel, (arr, allow_const) in test_items.items()
    }
    return test_keys, layout, {rel: arr for rel, (arr, _) in test_items.items()}, md5s


def _verify_repro_from_parquets(val_layout: FeedLayout, test_layout: FeedLayout) -> None:
    """Проверяет воспроизведение финалов и промежуточных узлов из записанных parquet-файлов."""

    def load_s(rel: str) -> np.ndarray:
        return pd.read_parquet(OUTPUT / rel)['score'].to_numpy(dtype=np.float64)

    checks = {
        'c51b_val': float(
            np.abs(
                (1.0 - C51B_ALPHA) * z_by_feed(load_s('parts/c46a_main_val.parquet'), val_layout)
                + C51B_ALPHA * load_s('parts/zero_p9_v33_val.parquet')
                - load_s('c51b_val.parquet')
            ).max()
        ),
        'c51b_hmatch_val': float(
            np.abs(
                (1.0 - C51B_ALPHA) * z_by_feed(load_s('parts/c46a_main_hmatch_val.parquet'), val_layout)
                + C51B_ALPHA * load_s('parts/zero_p9_v33_hmatch_val.parquet')
                - load_s('c51b_hmatch_val.parquet')
            ).max()
        ),
        'c51b_zs_hmatch_val': float(
            np.abs(
                (1.0 - C51B_ALPHA) * z_by_feed(load_s('parts/c46a_zs_hmatch_val.parquet'), val_layout)
                + C51B_ALPHA * load_s('parts/zero_p9_v33_hmatch_val.parquet')
                - load_s('c51b_zs_hmatch_val.parquet')
            ).max()
        ),
        'c51b_test': float(
            np.abs(
                (1.0 - C51B_ALPHA) * z_by_feed(load_s('parts/c46a_main_test.parquet'), test_layout)
                + C51B_ALPHA * load_s('parts/zero_p9_v33_test.parquet')
                - load_s('c51b_test.parquet')
            ).max()
        ),
        'c51b_zs_test': float(
            np.abs(
                (1.0 - C51B_ALPHA) * z_by_feed(load_s('parts/c46a_zs_test.parquet'), test_layout)
                + C51B_ALPHA * load_s('parts/zero_p9_v33_test.parquet')
                - load_s('c51b_zs_test.parquet')
            ).max()
        ),
        'zp9_hmatch_val': float(
            np.abs(
                z_by_feed(
                    (
                        load_s('parts/zero_tabr_v33_hmatch_val.parquet')
                        + load_s('parts/zero_unet_v3_hmatch_val.parquet')
                        + load_s('parts/zero_pairgraph_v33_hmatch_val.parquet')
                    )
                    / 3.0,
                    val_layout,
                )
                - load_s('parts/zero_p9_v33_hmatch_val.parquet')
            ).max()
        ),
        'c36_hmatch_val': float(
            np.abs(
                load_s('parts/c10core_hmatch_val.parquet')
                + G13_WEIGHT * load_s('parts/g13_val.parquet')
                + PPOOL_WEIGHT * load_s('parts/ppool_val.parquet')
                - load_s('parts/c36_main_hmatch_val.parquet')
            ).max()
        ),
    }
    for name, diff in checks.items():
        logger.info('REPRO CHECK %-20s max_diff=%.2e', name, diff)
        if diff > MAX_REPRO_DIFF:
            raise ValueError(f'Воспроизведение {name} превышает {MAX_REPRO_DIFF}: {diff}')


def verify_and_report_ndcg(
    val_keys: pd.DataFrame,
    val_layout: FeedLayout,
    val_scores: dict[str, np.ndarray],
    test_keys: pd.DataFrame,
    test_layout: FeedLayout,
) -> dict[str, float]:
    """Проверяет схему, ключи, не-константность, воспроизведение и считает NDCG по metric.py."""
    _verify_repro_from_parquets(val_layout, test_layout)
    targets = np.load(FRESH / 'val/c_target.npy').astype(np.float64)

    ndcg_keys = (
        ('c51b_val_raw', 'c51b_val.parquet'),
        ('c51b_hmatch_val_raw', 'c51b_hmatch_val.parquet'),
        ('c51b_zs_hmatch_val_raw', 'c51b_zs_hmatch_val.parquet'),
        ('c46a_main_val', 'parts/c46a_main_val.parquet'),
        ('c46a_main_hmatch_val', 'parts/c46a_main_hmatch_val.parquet'),
        ('c46a_zs_hmatch_val', 'parts/c46a_zs_hmatch_val.parquet'),
        ('zero_p9_v33_val_4d_k1', 'parts/zero_p9_v33_val.parquet'),
        ('zero_p9_v33_hmatch_val', 'parts/zero_p9_v33_hmatch_val.parquet'),
        ('zero_p9_v33_old_val', 'parts/zero_p9_v33_old_val.parquet'),
        ('zero_tabr_v33_hmatch', 'parts/zero_tabr_v33_hmatch_val.parquet'),
        ('zero_unet_v3_hmatch', 'parts/zero_unet_v3_hmatch_val.parquet'),
        ('zero_pairgraph_v33_hmatch', 'parts/zero_pairgraph_v33_hmatch_val.parquet'),
        ('c36_main_val', 'parts/c36_main_val.parquet'),
        ('c36_main_hmatch_val', 'parts/c36_main_hmatch_val.parquet'),
        ('anchor_val', 'parts/anchor_val.parquet'),
        ('anchor_hmatch_val', 'parts/anchor_hmatch_val.parquet'),
        ('anchor_noleak_val', 'parts/anchor_noleak_val.parquet'),
        ('ens_k3_val', 'parts/ens_k3_val.parquet'),
    )
    ndcgs = {label: compute_ndcg_metric_py(val_scores[key], targets, val_layout) for label, key in ndcg_keys}
    fut_val = val_scores['parts/rule_future_feed_val.parquet']
    fut_hm = val_scores['parts/rule_future_feed_hmatch_val.parquet']
    ndcgs['c51b_val_with_rule'] = compute_ndcg_metric_py(
        np.where(fut_val > 0.5, 0.0, val_scores['c51b_val.parquet']), targets, val_layout
    )
    ndcgs['c51b_hmatch_val_with_rule'] = compute_ndcg_metric_py(
        np.where(fut_hm > 0.5, 0.0, val_scores['c51b_hmatch_val.parquet']), targets, val_layout
    )
    for label, value in ndcgs.items():
        logger.info('METRIC.PY NDCG %-28s = %.6f', label, value)

    expected_v = np.sort(val_keys['feed_id'].to_numpy(np.int64) * (1 << 32) + val_keys['item_id'].to_numpy(np.int64))
    sample_t = pd.read_parquet(SAMPLE_SUB, columns=['feed_id', 'item_id'])
    expected_t = np.sort(sample_t['feed_id'].to_numpy(np.int64) * (1 << 32) + sample_t['item_id'].to_numpy(np.int64))
    for path in sorted(OUTPUT.glob('*.parquet')) + sorted((OUTPUT / 'parts').glob('*.parquet')):
        if path.name == 'val_hmatch_horizon_sec.parquet':
            continue
        frame = pd.read_parquet(path)
        ok_schema = list(frame.columns) == ['feed_id', 'item_id', 'score'] and list(frame.dtypes.astype(str)) == [
            'int32',
            'int32',
            'float32',
        ]
        if not ok_schema or not np.isfinite(frame['score'].to_numpy()).all():
            raise ValueError(f'{path.name}: ошибка схемы или NaN/Inf')
        packed = np.sort(frame['feed_id'].to_numpy(np.int64) * (1 << 32) + frame['item_id'].to_numpy(np.int64))
        if '_val.parquet' in path.name:
            if not np.array_equal(packed, expected_v):
                raise ValueError(f'{path.name}: ключи не совпадают с val_keys_1125')
        else:
            bad_test = (
                len(frame) != TEST_ROWS
                or frame['feed_id'].nunique() != TEST_FEEDS
                or not np.array_equal(packed, expected_t)
            )
            if bad_test:
                raise ValueError(f'{path.name}: test ключи не совпадают с sample_submission')
    logger.info('ALL PARQUET SCHEMA & KEY CHECKS PASSED (val=%d test=%d)', len(val_keys), len(test_keys))
    return ndcgs


def write_readme_and_md5(ndcgs: dict[str, float], md5s: dict[str, str], masks: HorizonMasks) -> None:
    """Пишет val_hmatch_horizon_sec.parquet, README.md и md5.json в OUTPUT."""
    val_fids = np.load(FRESH / 'val/feed_id.npy').astype(np.int32)
    val_sizes = np.load(FRESH / 'val/M.npy').astype(np.int64)
    test_sizes = np.load(FRESH / 'test/M.npy').astype(np.int64)
    test_row_ts = np.repeat(np.load(FRESH / 'test/ts.npy').astype(np.int64), test_sizes)
    test_h_hr = float(np.minimum(int(test_row_ts.max()) - test_row_ts, 4 * SECONDS_PER_DAY).mean() / 3600.0)
    val_h_hr = float(np.repeat(masks.feed_horizon_sec, val_sizes).mean() / 3600.0)
    has_full_pct = masks.has_next_full.mean() * 100.0
    has_hm_pct = masks.has_next_hmatch.mean() * 100.0

    h_path = OUTPUT / 'parts/val_hmatch_horizon_sec.parquet'
    pd.DataFrame({'feed_id': val_fids, 'horizon_sec': masks.feed_horizon_sec.astype(np.int32)}).to_parquet(
        h_path, index=False
    )
    md5s['parts/val_hmatch_horizon_sec.parquet'] = hashlib.md5(h_path.read_bytes()).hexdigest()

    readme = '\n'.join(
        (
            '# Поставка скоров Кирилла для общего стека (`c51b`, 05.12.2026)',
            '',
            '1. **Решение:** `c51b_warmC_p9_v33_a45.parquet` (Кирилл Сергеев; решение Насти отдельно),',
            '   лучший Public LB **`0.4041963692`** (05.12.2026 00:06 МСК; ранее `c51a = 0.4040403583`,',
            '   `c50b = 0.4040093752`, `c46a = 0.40192137`, `c36 = 0.40178092`).',
            '2. **Состав, веса и нормировка** (`z(x)` — внутриленточный `(x - mean) / max(std, 1e-6)`):',
            '   - Финал до правил: `c51b = 0.55 * z(c46a_main) + 0.45 * z(zero_p9_v33)`',
            '     (`c51b_hmatch_val.parquet`, `c51b_val.parquet`, `c51b_test.parquet`).',
            '   - Правая часть (`0.45`, 0% дистилляции, 0% кликов `val`):',
            '     `zero_p9_v33 = z((zero_tabr_v33 + zero_unet_v3 + zero_pairgraph_v33) / 3)`',
            '     (3 семейства × 3 сида `w1c`, 1/9 на сеть: `TabR V3.3 s3/s4/s5`, `UNet V3 s1/s2/s3`,',
            '     `PairGraph V3.3 s2/s3/s4`; каждая группа — среднее 3 z-скоров без повторного z).',
            '     Справочно приложена `zero_tabr_v32` (`s1/s2`, база `c50b`/`c51c`).',
            '   - Левая часть (`0.55`): `c46a_main = c36_main + 0.06 * ens_k3`,',
            '     `ens_k3 = z(0.50 * z(tabr_k3) + 0.50 * z(cadg_k3))` (`trainonly` EMA),',
            '     `c36_main = c10core + 0.18 * g13 + 0.20 * ppool`,',
            '     `c10core = z(anchor + mine + 0.85 * f5corr + 0.04 * sigma(anchor + mine) * nets)`.',
            '     Вариант `zs` (`c51b_zs_hmatch_val`, `c51b_zs_test`, `c46a_zs`, `c36_zs`, `c10core_zs`,',
            '     `anchor_zs`, `g13_zs`, `ppool_zs`) — без дообучения `g13`/`ppool` на `val` и без `ext-lift`.',
            '   - Правило постобработки: `parts/rule_future_feed_{val,hmatch_val,test}.parquet`',
            '     (`1.0` для 116 поздних лент `test`, 25 лент `val`, 18 лент `val` при `hmatch`). На `test`',
            '     применено `where(rule_future_feed_test == 1, 0.0, c51b_test)` (разница с сабмитом `<= 1e-5`).',
            '3. **Клики `val` и фолды (п. 2):**',
            '   - `zero_p9_v33` (вес `0.45`), `ens_k3`, `mine`, `f5corr`, `nets`, `g13_zs`, `ppool_zs`',
            '     клики `val` не видели нигде (фиксированное `cosine -> 0` на `EMA`).',
            '   - В `c36_main` клики `val` видели `g13`, `ppool` (5 фолдов `user_id` × 3 сида OOF),',
            '     `ext-lift` в `anchor` (5 фолдов `user_id`, `seed=1125` OOF) и 16 линий `ftval_*` (~4% `anchor`).',
            '     Под новую формулу фолдов `(|user_id * 2654435761| mod 1000003) mod 5` не переобучали;',
            '     чистая граница без `val-FT` и `ext-lift` — `c51b_zs_hmatch_val`.',
            '     По всему `val` выбирались `alpha=0.45`, состав пулов, `k=3` и веса `c36` (оптимизм).',
            '4. **Горизонт будущего (п. 3):**',
            '   - Единый вектор горизонтов `parts/val_hmatch_horizon_sec.parquet`: каждой из 14 423 лент `val`',
            '     назначен случайный `h_i` (`seed=20261204`) из `min(T_end_test - t_test, 4 сут)` по строкам `test`',
            f'     (`mean_h` по строкам: `val={val_h_hr:.2f}ч`, `test={test_h_hr:.2f}ч`);',
            '     события `val U test` обрезаны по `ts <= t_i + h_i`.',
            f'     Доля строк с будущим показом на `val`: `{has_full_pct:.2f}%` -> **`{has_hm_pct:.2f}%`**.',
            '   - `zero_p9_v33` (+ 3 семейства): `hmatch_val` (точный горизонт `10.42%`, `classic K=1`),',
            '     `val` (`4D_K1`: 2д `val` + 2д `test`, `20.8%`, `K=1`), `old_val` (только `val`, `10.81%`).',
            '     На `test`: 4д `test` (`18.0%`, `classic K=3`).',
            '   - `f5corr`: `hmatch_val` (5 LightGBM на горизонте `10.42%`) и `val` (`val U test`, `26.61%`).',
            '     На `test`: 4д `test` (`18.0%`).',
            '   - `anchor`: `hmatch_val` (слои `adjustment` `26.31% -> 10.12%`, `ext-lift` `18.74% -> 10.36%`',
            '     и `flags` `25 -> 18` лент замаскированы по `ts_next <= t_i + h_i`), `val` (`val U test`),',
            '     `anchor_noleak` (0% будущего). На `test`: 4д `test` (`adj 17.58%`, `lift 17.99%`, `399` флагов).',
            '   - `mine`: 80/94 голов используют `val_f5w` (только 2д `val`, `10.81%`; на `test`: 4д `test`, `18.0%`).',
            '   - `g13`, `ppool`, `ens_k3`: используют трансдуктивные счётчики `k=3` по снимкам историй `val U test`',
            '     (без обрезки по времени); `ens_k3` дополнительно использует `val_f5w` (`10.81%` val / `18.0%` test).',
            '   - `nets` и `anchor_noleak`: 0% будущего на `val` и `test`.',
            '5. **NDCG на `val` (14 423 ленты, полный NDCG по `metric.py`, pessimistic ties):**',
            (
                '   - `c51b_hmatch_val` (главный честный, до / с правилом): '
                f'`{ndcgs["c51b_hmatch_val_raw"]:.6f}` / `{ndcgs["c51b_hmatch_val_with_rule"]:.6f}`'
            ),
            (
                '   - `c51b_zs_hmatch_val` (без `val-FT`/`ext-lift`, `hmatch`, до правила): '
                f'`{ndcgs["c51b_zs_hmatch_val_raw"]:.6f}`'
            ),
            (
                '   - `c51b_val` (как есть, до / с правилом): '
                f'`{ndcgs["c51b_val_raw"]:.6f}` / `{ndcgs["c51b_val_with_rule"]:.6f}`'
            ),
            (
                '   - `c46a_main` (`val` / `hmatch`): '
                f'`{ndcgs["c46a_main_val"]:.6f}` / `{ndcgs["c46a_main_hmatch_val"]:.6f}`; '
                f'`c46a_zs_hmatch={ndcgs["c46a_zs_hmatch_val"]:.6f}`'
            ),
            (
                '   - `zero_p9_v33` (`4D_K1` / `hmatch` / `old`): '
                f'`{ndcgs["zero_p9_v33_val_4d_k1"]:.6f}` / '
                f'`{ndcgs["zero_p9_v33_hmatch_val"]:.6f}` / '
                f'`{ndcgs["zero_p9_v33_old_val"]:.6f}`'
            ),
            (
                '   - Семейства `hmatch`: '
                f'`tabr_v33={ndcgs["zero_tabr_v33_hmatch"]:.6f}`, '
                f'`unet_v3={ndcgs["zero_unet_v3_hmatch"]:.6f}`, '
                f'`pairgraph={ndcgs["zero_pairgraph_v33_hmatch"]:.6f}`'
            ),
            (
                '   - `c36_main` (`val` / `hmatch`): '
                f'`{ndcgs["c36_main_val"]:.6f}` / `{ndcgs["c36_main_hmatch_val"]:.6f}`; '
                f'`ens_k3={ndcgs["ens_k3_val"]:.6f}`'
            ),
            (
                '   - `anchor` (`val` / `hmatch` / `noleak`): '
                f'`{ndcgs["anchor_val"]:.6f}` / '
                f'`{ndcgs["anchor_hmatch_val"]:.6f}` / '
                f'`{ndcgs["anchor_noleak_val"]:.6f}`'
            ),
            f'6. **Контрольные суммы:** см. `md5.json` (`{len(md5s) + 1}` файлов).',
            '',
        )
    )
    readme_path = OUTPUT / 'README.md'
    readme_path.write_text(readme, encoding='utf-8')
    md5s['README.md'] = hashlib.md5(readme_path.read_bytes()).hexdigest()
    (OUTPUT / 'md5.json').write_text(json.dumps(dict(sorted(md5s.items())), indent=2) + '\n', encoding='utf-8')


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', stream=sys.stdout)
    if hashlib.md5(VAL_KEYS_PATH.read_bytes()).hexdigest() != VAL_KEYS_MD5:
        raise ValueError('md5 val_keys_1125.parquet не совпадает')
    val_keys = pd.read_parquet(VAL_KEYS_PATH)
    if len(val_keys) != VAL_ROWS or val_keys['feed_id'].nunique() != VAL_FEEDS:
        raise ValueError(f'val_keys размер {len(val_keys)} / {val_keys["feed_id"].nunique()}')
    val_layout = make_layout(val_keys['feed_id'].to_numpy())
    feed_horizon_sec = np.load(ZERO_GROUPS / 'val_hmatch_horizon.npy').astype(np.int64)

    val_scores, val_md5s, masks = build_val_pack(val_keys, val_layout, feed_horizon_sec)
    test_keys, test_layout, _, test_md5s = build_test_pack()
    ndcgs = verify_and_report_ndcg(val_keys, val_layout, val_scores, test_keys, test_layout)
    all_md5s = {**val_md5s, **test_md5s}
    write_readme_and_md5(ndcgs, all_md5s, masks)
    logger.info('SHARE_C51B_DONE (%d files in %s)', len(all_md5s) + 1, OUTPUT)


if __name__ == '__main__':
    main()
