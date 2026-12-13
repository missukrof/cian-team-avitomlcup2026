"""Build strictly causal A/B user-split ab_counts (24 cols) and ranker<->fresh row bijections."""

from __future__ import annotations

import argparse
import datetime
import os
import sys
import logging
import math
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

import numba as nb
import numpy as np
import polars as pl


LOGGER = logging.getLogger(__name__)
FRESH_DATA = Path(os.environ.get("AVITO_FRESH_ROOT", "work/fresh_1113/data"))
HV_FLAT = Path(
    os.environ.get("AVITO_RANKER_FLAT", "work/fresh12_1126/ranker/artifacts/data/flat")
)
CACHE_DIR = Path(os.environ.get("AVITO_ZERO_CACHE", "work/fresh12_1126/zero_v3/cache"))
HUB_CACHE_DIR = CACHE_DIR

MAX_ITEM_ID = 111_320_000
N_AB_COLS = 24
N_F5_COLS = 24
N_TRAIN_DAYS = 12
PUBLIC_END_TS = int(
    datetime.datetime(2026, 9, 27, 11, 32, tzinfo=ZoneInfo("Europe/Moscow")).timestamp()
)

PRIOR_CTR = 0.02203
PRIOR_POS_CTR = 0.10967
PRIOR_MEAN_LOG_POS = 3.9412
PRIOR_TOP10 = 0.1083

AB_COL_NAMES = (
    "has_cand",
    "log_imp_12d",
    "log_clk_12d",
    "ctr_s20_dev",
    "ctr_s100_dev",
    "pos_adj_ctr_dev",
    "mean_log_pos_dev",
    "top10_rate_dev",
    "cand_recency",
    "cand_recent3d_share",
    "cand_days_frac",
    "cand_f5_delta",
    "cand_imp_velocity",
    "has_hist",
    "log_h_feeds_12d",
    "log_h_events_12d",
    "log_h_et1_12d",
    "log_h_et2_12d",
    "log_h_et3_12d",
    "log_h_deep_12d",
    "h_touches_per_user",
    "h_deep_ratio",
    "h_to_cand_ratio",
    "h_recent3d_share",
)

F5_COL_NAMES = (
    "has_next",
    "has_prev",
    "has_both",
    "d_next_f5_raw",
    "d_next_f5_slog",
    "d_prev_f5_raw",
    "d_prev_f5_slog",
    "d_next_f5_vel",
    "d_prev_f5_vel",
    "d_f5_fut_max",
    "d_f5_fut_min",
    "d_f5_fut_mean",
    "d_f5_other_mean",
    "f5_accel",
    "log_dt_next_h",
    "log_dt_prev_h",
    "log_nfut_6h",
    "log_nfut_24h",
    "log_nfut_all",
    "log_nprev_all",
    "fut_vs_prev_log",
    "fut_decay_24h",
    "d_next_f4_slog",
    "d_prev_f4_slog",
)


@dataclass
class HalfTable:
    """Direct-indexed item accumulation arrays for one user half (A or B), ~6.5 GB."""

    imp: np.ndarray
    clk: np.ndarray
    pos_prop: np.ndarray
    log_pos_sum: np.ndarray
    top10: np.ndarray
    last_f5: np.ndarray
    last_cday: np.ndarray
    cday_mask: np.ndarray
    hist_feeds: np.ndarray
    hist_events: np.ndarray
    hist_et1: np.ndarray
    hist_et2: np.ndarray
    hist_et3: np.ndarray
    hist_deep: np.ndarray
    imp_ring: np.ndarray
    hfeed_ring: np.ndarray


def alloc_half_table() -> HalfTable:
    """Allocate zero-initialized accumulation arrays for one half."""
    return HalfTable(
        imp=np.zeros(MAX_ITEM_ID, dtype=np.int32),
        clk=np.zeros(MAX_ITEM_ID, dtype=np.int32),
        pos_prop=np.zeros(MAX_ITEM_ID, dtype=np.float32),
        log_pos_sum=np.zeros(MAX_ITEM_ID, dtype=np.float32),
        top10=np.zeros(MAX_ITEM_ID, dtype=np.int32),
        last_f5=np.zeros(MAX_ITEM_ID, dtype=np.float32),
        last_cday=np.full(MAX_ITEM_ID, -1, dtype=np.int8),
        cday_mask=np.zeros(MAX_ITEM_ID, dtype=np.uint16),
        hist_feeds=np.zeros(MAX_ITEM_ID, dtype=np.int32),
        hist_events=np.zeros(MAX_ITEM_ID, dtype=np.int32),
        hist_et1=np.zeros(MAX_ITEM_ID, dtype=np.int32),
        hist_et2=np.zeros(MAX_ITEM_ID, dtype=np.int32),
        hist_et3=np.zeros(MAX_ITEM_ID, dtype=np.int32),
        hist_deep=np.zeros(MAX_ITEM_ID, dtype=np.int32),
        imp_ring=np.zeros((3, MAX_ITEM_ID), dtype=np.uint16),
        hfeed_ring=np.zeros((3, MAX_ITEM_ID), dtype=np.uint16),
    )


def compute_ab_split(user_ids: np.ndarray, feed_ids: np.ndarray) -> np.ndarray:
    """Assign each feed deterministically to half 0 (A) or 1 (B) by user_id hash."""
    hashed = (
        (user_ids.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(32)
    ) & np.uint64(1)
    return np.where(
        user_ids != 0, hashed.astype(np.int8), (feed_ids & 1).astype(np.int8)
    )


def map_active_day_index(timestamps: np.ndarray) -> np.ndarray:
    """Map Moscow calendar days to contiguous active-day indices 0..11."""
    raw_days = ((timestamps.astype(np.int64) + 3 * 3600) // 86400).astype(np.int32)
    raw_days = np.where(raw_days == 20711, 20710, raw_days)
    raw_days = np.where(raw_days == 20716, 20715, raw_days)
    uniq = np.unique(raw_days)
    if len(uniq) != N_TRAIN_DAYS:
        raise ValueError(f"Expected {N_TRAIN_DAYS} active train days, got {len(uniq)}")
    day_idx = np.searchsorted(uniq, raw_days).astype(np.int32)
    if not bool(np.all(np.diff(day_idx) >= 0)):
        raise ValueError(
            "Active train day indices are not monotonically non-decreasing"
        )
    return day_idx


@nb.njit(cache=False)
def _popcount16(bits: int) -> int:
    count = 0
    val = bits
    while val > 0:
        count += val & 1
        val >>= 1
    return count


@nb.njit(cache=False)
def _fill_cand_ab_cols(
    out_row: np.ndarray,
    imp_count: float,
    clk_count: float,
    pos_prop_val: float,
    log_pos_val: float,
    top10_val: float,
    last_f5_val: float,
    last_day_val: int,
    active_days_cnt: int,
    imp_2d: int,
    imp_3d: int,
    f5_now: float,
    n_past_days: int,
    scale: float,
    ref_last_day: int,
    has_2d: bool,
) -> float:
    """Populate candidate columns 0..12 of ab_counts and return log_imp."""
    if imp_count <= 0.0:
        for col in range(13):
            out_row[col] = 0.0
        return 0.0

    log_imp = math.log1p(imp_count * scale)
    out_row[0] = 1.0
    out_row[1] = log_imp
    out_row[2] = math.log1p(clk_count * scale)
    out_row[3] = (clk_count + 20.0 * PRIOR_CTR) / (imp_count + 20.0) - PRIOR_CTR
    out_row[4] = (clk_count + 100.0 * PRIOR_CTR) / (imp_count + 100.0) - PRIOR_CTR
    out_row[5] = (clk_count + 10.0 * PRIOR_POS_CTR) / (
        pos_prop_val + 10.0
    ) - PRIOR_POS_CTR
    out_row[6] = (log_pos_val / imp_count) - PRIOR_MEAN_LOG_POS
    out_row[7] = (top10_val + 5.0 * PRIOR_TOP10) / (imp_count + 5.0) - PRIOR_TOP10
    lag = max(ref_last_day - last_day_val, 0)
    out_row[8] = 1.0 / (1.0 + float(lag))
    if n_past_days >= 3:
        out_row[9] = (float(imp_3d) / (imp_count + 1.0)) - (3.0 / float(n_past_days))
        out_row[12] = (float(imp_2d) / (imp_count + 1.0)) - (2.0 / float(n_past_days))
    else:
        out_row[9] = 0.0
        out_row[12] = 0.0
    out_row[10] = float(active_days_cnt) / float(n_past_days)
    out_row[11] = f5_now - last_f5_val
    return log_imp


@nb.njit(cache=False)
def _fill_hist_ab_cols(
    out_row: np.ndarray,
    hist_feeds_val: float,
    hist_events_val: float,
    et1_val: float,
    et2_val: float,
    et3_val: float,
    deep_val: float,
    hfeed_3d: int,
    log_imp: float,
    scale: float,
    n_past_days: int,
) -> None:
    """Populate history columns 13..23 of ab_counts."""
    if hist_feeds_val <= 0.0:
        for col in range(13, 24):
            out_row[col] = 0.0
        out_row[22] = -log_imp
        return

    log_hfeeds = math.log1p(hist_feeds_val * scale)
    out_row[13] = 1.0
    out_row[14] = log_hfeeds
    out_row[15] = math.log1p(hist_events_val * scale)
    out_row[16] = math.log1p(et1_val * scale)
    out_row[17] = math.log1p(et2_val * scale)
    out_row[18] = math.log1p(et3_val * scale)
    out_row[19] = math.log1p(deep_val * scale)
    touches_extra = (hist_events_val / hist_feeds_val) - 1.0
    out_row[20] = math.log1p(touches_extra) if touches_extra > 0.0 else 0.0
    out_row[21] = (et3_val + deep_val) / (hist_events_val + 5.0)
    out_row[22] = log_hfeeds - log_imp
    out_row[23] = (
        ((float(hfeed_3d) / (hist_feeds_val + 1.0)) - (3.0 / float(n_past_days)))
        if n_past_days >= 3
        else 0.0
    )


@nb.njit(cache=False)
def _query_single_table_row(
    item_id: int,
    f5_now: float,
    n_past_days: int,
    scale: float,
    ref_last_day: int,
    slot_prev1: int,
    slot_prev2: int,
    slot_prev3: int,
    has_2d: bool,
    has_3d: bool,
    imp_arr: np.ndarray,
    clk_arr: np.ndarray,
    pos_prop_arr: np.ndarray,
    log_pos_arr: np.ndarray,
    top10_arr: np.ndarray,
    last_f5_arr: np.ndarray,
    last_cday_arr: np.ndarray,
    cday_mask_arr: np.ndarray,
    hfeeds_arr: np.ndarray,
    hevents_arr: np.ndarray,
    het1_arr: np.ndarray,
    het2_arr: np.ndarray,
    het3_arr: np.ndarray,
    hdeep_arr: np.ndarray,
    imp_ring: np.ndarray,
    hfeed_ring: np.ndarray,
    out_row: np.ndarray,
) -> None:
    """Fill 24 ab_counts features for one item from a single half table; exact zeros if absent."""
    imp_cnt = int(imp_arr[item_id])
    hf_cnt = int(hfeeds_arr[item_id])
    if imp_cnt == 0 and hf_cnt == 0:
        for col in range(24):
            out_row[col] = 0.0
        return

    imp_2d = int(imp_ring[slot_prev1, item_id]) + (
        int(imp_ring[slot_prev2, item_id]) if has_2d else 0
    )
    imp_3d = imp_2d + (int(imp_ring[slot_prev3, item_id]) if has_3d else 0)
    hf_3d = (
        int(hfeed_ring[slot_prev1, item_id])
        + (int(hfeed_ring[slot_prev2, item_id]) if has_2d else 0)
        + (int(hfeed_ring[slot_prev3, item_id]) if has_3d else 0)
    )
    active_days = _popcount16(int(cday_mask_arr[item_id]))
    log_imp = _fill_cand_ab_cols(
        out_row,
        float(imp_cnt),
        float(clk_arr[item_id]),
        float(pos_prop_arr[item_id]),
        float(log_pos_arr[item_id]),
        float(top10_arr[item_id]),
        float(last_f5_arr[item_id]),
        int(last_cday_arr[item_id]),
        active_days,
        imp_2d,
        imp_3d,
        f5_now,
        n_past_days,
        scale,
        ref_last_day,
        has_2d,
    )
    _fill_hist_ab_cols(
        out_row,
        float(hf_cnt),
        float(hevents_arr[item_id]),
        float(het1_arr[item_id]),
        float(het2_arr[item_id]),
        float(het3_arr[item_id]),
        float(hdeep_arr[item_id]),
        hf_3d,
        log_imp,
        scale,
        n_past_days,
    )


@nb.njit(parallel=True, cache=False)
def query_train_day_ab(
    cand_items: np.ndarray,
    cand_fidx: np.ndarray,
    cand_f5: np.ndarray,
    ab_feed: np.ndarray,
    day_idx: int,
    imp_a: np.ndarray,
    clk_a: np.ndarray,
    pp_a: np.ndarray,
    lp_a: np.ndarray,
    t10_a: np.ndarray,
    lf5_a: np.ndarray,
    lcday_a: np.ndarray,
    cmask_a: np.ndarray,
    hf_a: np.ndarray,
    he_a: np.ndarray,
    he1_a: np.ndarray,
    he2_a: np.ndarray,
    he3_a: np.ndarray,
    hed_a: np.ndarray,
    imp_ring_a: np.ndarray,
    hf_ring_a: np.ndarray,
    imp_b: np.ndarray,
    clk_b: np.ndarray,
    pp_b: np.ndarray,
    lp_b: np.ndarray,
    t10_b: np.ndarray,
    lf5_b: np.ndarray,
    lcday_b: np.ndarray,
    cmask_b: np.ndarray,
    hf_b: np.ndarray,
    he_b: np.ndarray,
    he1_b: np.ndarray,
    he2_b: np.ndarray,
    he3_b: np.ndarray,
    hed_b: np.ndarray,
    imp_ring_b: np.ndarray,
    hf_ring_b: np.ndarray,
    out_day: np.ndarray,
) -> None:
    """Query opposite half table strictly causally (days < day_idx) for one train day."""
    n_rows = len(cand_items)
    if day_idx == 0:
        for idx in nb.prange(n_rows):
            for col in range(24):
                out_day[idx, col] = np.float32(0.0)
        return

    # Unscaled raw log1p counts match val/PUB30/PRV70 quantiles cleanly without early-day 12x blowup.
    scale = 1.0
    ref_last = day_idx - 1
    slot_prev1 = (day_idx - 1) % 3
    slot_prev2 = (day_idx - 2) % 3
    slot_prev3 = (day_idx - 3) % 3
    has_2d = day_idx >= 2
    has_3d = day_idx >= 3

    for idx in nb.prange(n_rows):
        item_id = int(cand_items[idx])
        f5_now = float(cand_f5[idx])
        half_id = ab_feed[cand_fidx[idx]]
        buf = np.empty(24, dtype=np.float32)
        if half_id == 0:
            _query_single_table_row(
                item_id,
                f5_now,
                day_idx,
                scale,
                ref_last,
                slot_prev1,
                slot_prev2,
                slot_prev3,
                has_2d,
                has_3d,
                imp_b,
                clk_b,
                pp_b,
                lp_b,
                t10_b,
                lf5_b,
                lcday_b,
                cmask_b,
                hf_b,
                he_b,
                he1_b,
                he2_b,
                he3_b,
                hed_b,
                imp_ring_b,
                hf_ring_b,
                buf,
            )
        else:
            _query_single_table_row(
                item_id,
                f5_now,
                day_idx,
                scale,
                ref_last,
                slot_prev1,
                slot_prev2,
                slot_prev3,
                has_2d,
                has_3d,
                imp_a,
                clk_a,
                pp_a,
                lp_a,
                t10_a,
                lf5_a,
                lcday_a,
                cmask_a,
                hf_a,
                he_a,
                he1_a,
                he2_a,
                he3_a,
                hed_a,
                imp_ring_a,
                hf_ring_a,
                buf,
            )
        for col in range(24):
            val = min(max(buf[col], -60000.0), 60000.0)
            out_day[idx, col] = np.float32(val)


@nb.njit(nogil=True, cache=False)
def update_cand_day(
    cand_items: np.ndarray,
    cand_fidx: np.ndarray,
    cand_target: np.ndarray,
    cand_pos: np.ndarray,
    cand_f5: np.ndarray,
    ab_feed: np.ndarray,
    day_idx: int,
    target_half: int,
    imp: np.ndarray,
    clk: np.ndarray,
    pos_prop: np.ndarray,
    log_pos_sum: np.ndarray,
    top10: np.ndarray,
    last_f5: np.ndarray,
    last_cday: np.ndarray,
    cday_mask: np.ndarray,
    imp_ring_slot: np.ndarray,
) -> None:
    """Accumulate one train day of candidate rows into target_half (0=A or 1=B)."""
    n_rows = len(cand_items)
    day_code = np.int8(day_idx)
    day_bit = np.uint16(1 << day_idx)
    for idx in range(n_rows):
        if ab_feed[cand_fidx[idx]] != target_half:
            continue
        item_id = int(cand_items[idx])
        pos = max(int(cand_pos[idx]), 0)
        imp[item_id] += 1
        if cand_target[idx] > 0:
            clk[item_id] += 1
        pos_prop[item_id] += np.float32((1.0 + float(pos)) ** (-0.45))
        log_pos_sum[item_id] += np.float32(math.log1p(float(pos)))
        if pos < 10:
            top10[item_id] += 1
        last_f5[item_id] = np.float32(cand_f5[idx])
        last_cday[item_id] = day_code
        cday_mask[item_id] |= day_bit
        cur = int(imp_ring_slot[item_id])
        if cur < 65535:
            imp_ring_slot[item_id] = np.uint16(cur + 1)


@nb.njit(nogil=True, cache=False)
def update_hist_day(
    feed_start: int,
    feed_end: int,
    hist_off: np.ndarray,
    hist_len: np.ndarray,
    ab_feed: np.ndarray,
    hist_items: np.ndarray,
    hist_et: np.ndarray,
    base_h_off: int,
    target_half: int,
    hist_feeds: np.ndarray,
    hist_events: np.ndarray,
    hist_et1: np.ndarray,
    hist_et2: np.ndarray,
    hist_et3: np.ndarray,
    hist_deep: np.ndarray,
    hfeed_ring_slot: np.ndarray,
) -> None:
    """Accumulate one train day of history events for target_half with exact per-feed dedup."""
    ht_keys = np.full(512, -1, dtype=np.int32)
    touched = np.empty(512, dtype=np.int32)

    for fidx in range(feed_start, feed_end):
        if ab_feed[fidx] != target_half:
            continue
        h_len = int(hist_len[fidx])
        if h_len <= 0:
            continue
        h_start = int(hist_off[fidx]) - base_h_off
        n_touched = 0
        for pos in range(h_len):
            item_id = int(hist_items[h_start + pos])
            event_type = int(hist_et[h_start + pos])
            hist_events[item_id] += 1
            if event_type == 1:
                hist_et1[item_id] += 1
            elif event_type == 2:
                hist_et2[item_id] += 1
            elif event_type == 3:
                hist_et3[item_id] += 1
            elif event_type >= 4:
                hist_deep[item_id] += 1

            slot = (item_id * 2654435761) & 511
            is_new = True
            while True:
                existing = ht_keys[slot]
                if existing == -1:
                    ht_keys[slot] = item_id
                    touched[n_touched] = slot
                    n_touched += 1
                    break
                if existing == item_id:
                    is_new = False
                    break
                slot = (slot + 1) & 511
            if is_new:
                hist_feeds[item_id] += 1
                cur = int(hfeed_ring_slot[item_id])
                if cur < 65535:
                    hfeed_ring_slot[item_id] = np.uint16(cur + 1)
        for idx in range(n_touched):
            ht_keys[touched[idx]] = -1


@nb.njit(parallel=True, cache=False)
def query_eval_single_half(
    cand_items: np.ndarray,
    cand_f5: np.ndarray,
    imp: np.ndarray,
    clk: np.ndarray,
    pos_prop: np.ndarray,
    log_pos_sum: np.ndarray,
    top10: np.ndarray,
    last_f5: np.ndarray,
    last_cday: np.ndarray,
    cday_mask: np.ndarray,
    hist_feeds: np.ndarray,
    hist_events: np.ndarray,
    hist_et1: np.ndarray,
    hist_et2: np.ndarray,
    hist_et3: np.ndarray,
    hist_deep: np.ndarray,
    imp_ring: np.ndarray,
    hfeed_ring: np.ndarray,
) -> np.ndarray:
    """Query full 12-day single half (A or B) for val/test candidates."""
    n_rows = len(cand_items)
    out = np.empty((n_rows, 24), dtype=np.float32)
    slot_prev1 = (N_TRAIN_DAYS - 1) % 3
    slot_prev2 = (N_TRAIN_DAYS - 2) % 3
    slot_prev3 = (N_TRAIN_DAYS - 3) % 3
    for idx in nb.prange(n_rows):
        buf = np.empty(24, dtype=np.float32)
        _query_single_table_row(
            int(cand_items[idx]),
            float(cand_f5[idx]),
            N_TRAIN_DAYS,
            1.0,
            N_TRAIN_DAYS - 1,
            slot_prev1,
            slot_prev2,
            slot_prev3,
            True,
            True,
            imp,
            clk,
            pos_prop,
            log_pos_sum,
            top10,
            last_f5,
            last_cday,
            cday_mask,
            hist_feeds,
            hist_events,
            hist_et1,
            hist_et2,
            hist_et3,
            hist_deep,
            imp_ring,
            hfeed_ring,
            buf,
        )
        for col in range(24):
            out[idx, col] = buf[col]
    return out


@nb.njit(parallel=True, cache=False)
def query_eval_combined_half_scaled(
    cand_items: np.ndarray,
    cand_f5: np.ndarray,
    imp_a: np.ndarray,
    clk_a: np.ndarray,
    pp_a: np.ndarray,
    lp_a: np.ndarray,
    t10_a: np.ndarray,
    lf5_a: np.ndarray,
    lcday_a: np.ndarray,
    cmask_a: np.ndarray,
    hf_a: np.ndarray,
    he_a: np.ndarray,
    he1_a: np.ndarray,
    he2_a: np.ndarray,
    he3_a: np.ndarray,
    hed_a: np.ndarray,
    imp_ring_a: np.ndarray,
    hf_ring_a: np.ndarray,
    imp_b: np.ndarray,
    clk_b: np.ndarray,
    pp_b: np.ndarray,
    lp_b: np.ndarray,
    t10_b: np.ndarray,
    lf5_b: np.ndarray,
    lcday_b: np.ndarray,
    cmask_b: np.ndarray,
    hf_b: np.ndarray,
    he_b: np.ndarray,
    he1_b: np.ndarray,
    he2_b: np.ndarray,
    he3_b: np.ndarray,
    hed_b: np.ndarray,
    imp_ring_b: np.ndarray,
    hf_ring_b: np.ndarray,
) -> np.ndarray:
    """Query combined A+B table with exact x0.5 count scaling for val/test comparison."""
    n_rows = len(cand_items)
    out = np.empty((n_rows, 24), dtype=np.float32)
    slot_prev1 = (N_TRAIN_DAYS - 1) % 3
    slot_prev2 = (N_TRAIN_DAYS - 2) % 3
    slot_prev3 = (N_TRAIN_DAYS - 3) % 3
    ref_last = N_TRAIN_DAYS - 1
    for idx in nb.prange(n_rows):
        item_id = int(cand_items[idx])
        imp_tot = int(imp_a[item_id]) + int(imp_b[item_id])
        hf_tot = int(hf_a[item_id]) + int(hf_b[item_id])
        if imp_tot == 0 and hf_tot == 0:
            for col in range(24):
                out[idx, col] = np.float32(0.0)
            continue

        buf = np.empty(24, dtype=np.float32)
        day_a = int(lcday_a[item_id])
        day_b = int(lcday_b[item_id])
        last_day = max(day_a, day_b)
        if day_a > day_b:
            last_f5_val = float(lf5_a[item_id])
        elif day_b > day_a:
            last_f5_val = float(lf5_b[item_id])
        else:
            last_f5_val = 0.5 * (float(lf5_a[item_id]) + float(lf5_b[item_id]))

        imp_2d = (
            int(imp_ring_a[slot_prev1, item_id])
            + int(imp_ring_b[slot_prev1, item_id])
            + int(imp_ring_a[slot_prev2, item_id])
            + int(imp_ring_b[slot_prev2, item_id])
        )
        imp_3d = (
            imp_2d
            + int(imp_ring_a[slot_prev3, item_id])
            + int(imp_ring_b[slot_prev3, item_id])
        )
        hf_3d = (
            int(hf_ring_a[slot_prev1, item_id])
            + int(hf_ring_b[slot_prev1, item_id])
            + int(hf_ring_a[slot_prev2, item_id])
            + int(hf_ring_b[slot_prev2, item_id])
            + int(hf_ring_a[slot_prev3, item_id])
            + int(hf_ring_b[slot_prev3, item_id])
        )
        active_days = _popcount16(int(cmask_a[item_id]) | int(cmask_b[item_id]))
        log_imp = _fill_cand_ab_cols(
            buf,
            float(imp_tot),
            float(int(clk_a[item_id]) + int(clk_b[item_id])),
            float(pp_a[item_id]) + float(pp_b[item_id]),
            float(lp_a[item_id]) + float(lp_b[item_id]),
            float(int(t10_a[item_id]) + int(t10_b[item_id])),
            last_f5_val,
            last_day,
            active_days,
            imp_2d,
            imp_3d,
            float(cand_f5[idx]),
            N_TRAIN_DAYS,
            0.5,
            ref_last,
            True,
        )
        _fill_hist_ab_cols(
            buf,
            float(hf_tot),
            float(int(he_a[item_id]) + int(he_b[item_id])),
            float(int(he1_a[item_id]) + int(he1_b[item_id])),
            float(int(he2_a[item_id]) + int(he2_b[item_id])),
            float(int(he3_a[item_id]) + int(he3_b[item_id])),
            float(int(hed_a[item_id]) + int(hed_b[item_id])),
            hf_3d,
            log_imp,
            0.5,
            N_TRAIN_DAYS,
        )
        for col in range(24):
            out[idx, col] = buf[col]
    return out


def _update_both_halves_day(
    day_val: int,
    f_start: int,
    f_end: int,
    h_start: int,
    day_c_item: np.ndarray,
    day_c_fidx: np.ndarray,
    day_c_target: np.ndarray,
    day_c_pos: np.ndarray,
    day_c_f5: np.ndarray,
    day_h_item: np.ndarray,
    day_h_et: np.ndarray,
    tr_hist_off: np.ndarray,
    tr_h: np.ndarray,
    ab_feed: np.ndarray,
    tab_a: HalfTable,
    tab_b: HalfTable,
) -> None:
    """Update Table A and Table B in parallel for one train day."""
    slot = day_val % 3
    for tab in (tab_a, tab_b):
        tab.imp_ring[slot].fill(0)
        tab.hfeed_ring[slot].fill(0)

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_ca = pool.submit(
            update_cand_day,
            day_c_item,
            day_c_fidx,
            day_c_target,
            day_c_pos,
            day_c_f5,
            ab_feed,
            day_val,
            0,
            tab_a.imp,
            tab_a.clk,
            tab_a.pos_prop,
            tab_a.log_pos_sum,
            tab_a.top10,
            tab_a.last_f5,
            tab_a.last_cday,
            tab_a.cday_mask,
            tab_a.imp_ring[slot],
        )
        fut_cb = pool.submit(
            update_cand_day,
            day_c_item,
            day_c_fidx,
            day_c_target,
            day_c_pos,
            day_c_f5,
            ab_feed,
            day_val,
            1,
            tab_b.imp,
            tab_b.clk,
            tab_b.pos_prop,
            tab_b.log_pos_sum,
            tab_b.top10,
            tab_b.last_f5,
            tab_b.last_cday,
            tab_b.cday_mask,
            tab_b.imp_ring[slot],
        )
        fut_ca.result()
        fut_cb.result()

        fut_ha = pool.submit(
            update_hist_day,
            f_start,
            f_end,
            tr_hist_off,
            tr_h,
            ab_feed,
            day_h_item,
            day_h_et,
            h_start,
            0,
            tab_a.hist_feeds,
            tab_a.hist_events,
            tab_a.hist_et1,
            tab_a.hist_et2,
            tab_a.hist_et3,
            tab_a.hist_deep,
            tab_a.hfeed_ring[slot],
        )
        fut_hb = pool.submit(
            update_hist_day,
            f_start,
            f_end,
            tr_hist_off,
            tr_h,
            ab_feed,
            day_h_item,
            day_h_et,
            h_start,
            1,
            tab_b.hist_feeds,
            tab_b.hist_events,
            tab_b.hist_et1,
            tab_b.hist_et2,
            tab_b.hist_et3,
            tab_b.hist_deep,
            tab_b.hfeed_ring[slot],
        )
        fut_ha.result()
        fut_hb.result()


def _save_eval_ab_splits(tab_a: HalfTable, tab_b: HalfTable) -> None:
    """Query and save val and test ab_counts for Table A, Table B, and combined half-scaled AB."""
    for split in ("val", "test"):
        c_item = np.load(HV_FLAT / split / "cand_item_id.npy")
        c_f5 = np.load(HV_FLAT / split / "cand_f5.npy")
        for tag, tab in (("A", tab_a), ("B", tab_b)):
            arr = query_eval_single_half(
                c_item,
                c_f5,
                tab.imp,
                tab.clk,
                tab.pos_prop,
                tab.log_pos_sum,
                tab.top10,
                tab.last_f5,
                tab.last_cday,
                tab.cday_mask,
                tab.hist_feeds,
                tab.hist_events,
                tab.hist_et1,
                tab.hist_et2,
                tab.hist_et3,
                tab.hist_deep,
                tab.imp_ring,
                tab.hfeed_ring,
            )
            dst = CACHE_DIR / f"{split}_ab_counts_{tag}.npy"
            np.save(dst, arr.astype(np.float16))

        arr_ab = query_eval_combined_half_scaled(
            c_item,
            c_f5,
            tab_a.imp,
            tab_a.clk,
            tab_a.pos_prop,
            tab_a.log_pos_sum,
            tab_a.top10,
            tab_a.last_f5,
            tab_a.last_cday,
            tab_a.cday_mask,
            tab_a.hist_feeds,
            tab_a.hist_events,
            tab_a.hist_et1,
            tab_a.hist_et2,
            tab_a.hist_et3,
            tab_a.hist_deep,
            tab_a.imp_ring,
            tab_a.hfeed_ring,
            tab_b.imp,
            tab_b.clk,
            tab_b.pos_prop,
            tab_b.log_pos_sum,
            tab_b.top10,
            tab_b.last_f5,
            tab_b.last_cday,
            tab_b.cday_mask,
            tab_b.hist_feeds,
            tab_b.hist_events,
            tab_b.hist_et1,
            tab_b.hist_et2,
            tab_b.hist_et3,
            tab_b.hist_deep,
            tab_b.imp_ring,
            tab_b.hfeed_ring,
        )
        dst_ab = CACHE_DIR / f"{split}_ab_counts_AB.npy"
        np.save(dst_ab, arr_ab.astype(np.float16))
        cov_a = float(
            (np.load(CACHE_DIR / f"{split}_ab_counts_A.npy")[:, 0] > 0.5).mean()
        )
        cov_ab = float((arr_ab[:, 0] > 0.5).mean())
        LOGGER.info(
            "  saved %s ab_counts (A/B/AB) | has_cand(A)=%.4f (AB)=%.4f",
            split,
            cov_a,
            cov_ab,
        )


def build_ab_counts_all() -> None:
    """Build strictly causal A/B user-split ab_counts for train, val (A/B/AB), and test (A/B/AB)."""
    started = time.time()
    LOGGER.info("=== Building strictly causal A/B ab_counts (24 cols) ===")
    tr_df = pl.read_parquet(HV_FLAT / "train/feeds.parquet").sort("fidx")
    tr_uid = tr_df["user_id"].to_numpy().astype(np.int64)
    tr_fid = tr_df["feed_id"].to_numpy().astype(np.int64)
    tr_ts = tr_df["timestamp"].to_numpy().astype(np.int64)
    tr_cand_off = tr_df["cand_off"].to_numpy().astype(np.int64)
    tr_m = tr_df["M"].to_numpy().astype(np.int64)
    tr_hist_off = tr_df["hist_off"].to_numpy().astype(np.int64)
    tr_h = tr_df["H"].to_numpy().astype(np.int64)
    n_train_rows = int(tr_m.sum())

    ab_feed = compute_ab_split(tr_uid, tr_fid)
    day_idx = map_active_day_index(tr_ts)
    np.save(HUB_CACHE_DIR / "train_ab_feed.npy", ab_feed)

    c_item_mm = np.load(HV_FLAT / "train/cand_item_id.npy", mmap_mode="r")
    c_fidx_mm = np.load(HV_FLAT / "train/cand_fidx.npy", mmap_mode="r")
    c_target_mm = np.load(HV_FLAT / "train/cand_target.npy", mmap_mode="r")
    c_pos_mm = np.load(HV_FLAT / "train/cand_pos.npy", mmap_mode="r")
    c_f5_mm = np.load(HV_FLAT / "train/cand_f5.npy", mmap_mode="r")
    h_item_mm = np.load(HV_FLAT / "train/hist_item_id.npy", mmap_mode="r")
    h_et_mm = np.load(HV_FLAT / "train/hist_event_type.npy", mmap_mode="r")

    tab_a = alloc_half_table()
    tab_b = alloc_half_table()
    out_mm = np.lib.format.open_memmap(
        CACHE_DIR / "train_ab_counts.npy",
        mode="w+",
        dtype=np.float16,
        shape=(n_train_rows, N_AB_COLS),
    )

    for day_val in range(N_TRAIN_DAYS):
        day_t0 = time.time()
        f_start = int(np.searchsorted(day_idx, day_val, side="left"))
        f_end = int(np.searchsorted(day_idx, day_val, side="right"))
        c_start = int(tr_cand_off[f_start])
        c_end = int(tr_cand_off[f_end - 1] + tr_m[f_end - 1])
        h_start = int(tr_hist_off[f_start])
        h_end = int(tr_hist_off[f_end - 1] + tr_h[f_end - 1])

        day_c_item = np.ascontiguousarray(c_item_mm[c_start:c_end])
        day_c_fidx = np.ascontiguousarray(c_fidx_mm[c_start:c_end])
        day_c_target = np.ascontiguousarray(c_target_mm[c_start:c_end])
        day_c_pos = np.ascontiguousarray(c_pos_mm[c_start:c_end])
        day_c_f5 = np.ascontiguousarray(c_f5_mm[c_start:c_end])

        day_out = np.empty((c_end - c_start, N_AB_COLS), dtype=np.float32)
        query_train_day_ab(
            day_c_item,
            day_c_fidx,
            day_c_f5,
            ab_feed,
            day_val,
            tab_a.imp,
            tab_a.clk,
            tab_a.pos_prop,
            tab_a.log_pos_sum,
            tab_a.top10,
            tab_a.last_f5,
            tab_a.last_cday,
            tab_a.cday_mask,
            tab_a.hist_feeds,
            tab_a.hist_events,
            tab_a.hist_et1,
            tab_a.hist_et2,
            tab_a.hist_et3,
            tab_a.hist_deep,
            tab_a.imp_ring,
            tab_a.hfeed_ring,
            tab_b.imp,
            tab_b.clk,
            tab_b.pos_prop,
            tab_b.log_pos_sum,
            tab_b.top10,
            tab_b.last_f5,
            tab_b.last_cday,
            tab_b.cday_mask,
            tab_b.hist_feeds,
            tab_b.hist_events,
            tab_b.hist_et1,
            tab_b.hist_et2,
            tab_b.hist_et3,
            tab_b.hist_deep,
            tab_b.imp_ring,
            tab_b.hfeed_ring,
            day_out,
        )
        out_mm[c_start:c_end] = day_out.astype(np.float16)

        day_h_item = np.ascontiguousarray(h_item_mm[h_start:h_end])
        day_h_et = np.ascontiguousarray(h_et_mm[h_start:h_end])
        _update_both_halves_day(
            day_val,
            f_start,
            f_end,
            h_start,
            day_c_item,
            day_c_fidx,
            day_c_target,
            day_c_pos,
            day_c_f5,
            day_h_item,
            day_h_et,
            tr_hist_off,
            tr_h,
            ab_feed,
            tab_a,
            tab_b,
        )
        LOGGER.info(
            "  day %2d/11 | feeds=%6d rows=%8d | has_cand=%.4f has_hist=%.4f | %.1fs",
            day_val,
            f_end - f_start,
            c_end - c_start,
            float((day_out[:, 0] > 0.5).mean()),
            float((day_out[:, 13] > 0.5).mean()),
            time.time() - day_t0,
        )

    out_mm.flush()
    del out_mm
    _save_eval_ab_splits(tab_a, tab_b)
    LOGGER.info("ab_counts complete in %.1fs", time.time() - started)


def build_row_maps() -> None:
    """Compute exact row bijections train_hv_to_fr.npy and {val,test}_fr_to_hv.npy."""
    started = time.time()
    for split in ("val", "test"):
        out_path = CACHE_DIR / f"{split}_fr_to_hv.npy"
        if out_path.exists():
            continue
        hv_feeds = pl.read_parquet(
            HV_FLAT / split / "feeds.parquet", columns=["fidx", "feed_id", "M"]
        ).sort("fidx")
        hv_fid = np.repeat(
            hv_feeds["feed_id"].to_numpy().astype(np.int32),
            hv_feeds["M"].to_numpy().astype(np.int64),
        )
        hv_item = np.load(HV_FLAT / split / "cand_item_id.npy").astype(np.int32)
        fr_fid = np.repeat(
            np.load(FRESH_DATA / split / "feed_id.npy").astype(np.int32),
            np.load(FRESH_DATA / split / "M.npy").astype(np.int64),
        )
        fr_item = np.load(FRESH_DATA / split / "c_item_id.npy").astype(np.int32)
        df_fr = pl.DataFrame({"fid": fr_fid, "iid": fr_item}).with_columns(
            pl.cum_count("iid").over(["fid", "iid"]).alias("dup")
        )
        df_hv = pl.DataFrame(
            {
                "fid": hv_fid,
                "iid": hv_item,
                "hv": np.arange(len(hv_item), dtype=np.int32),
            }
        ).with_columns(pl.cum_count("hv").over(["fid", "iid"]).alias("dup"))
        idx = df_fr.join(
            df_hv, on=["fid", "iid", "dup"], how="left", maintain_order="left"
        )["hv"].to_numpy()
        if len(idx) != len(fr_item) or bool(np.isnan(idx).any()):
            raise ValueError(f"Failed fr->hv row mapping for {split}")
        np.save(out_path, idx.astype(np.int32))
        LOGGER.info(
            "Saved %s (%d rows, %.1fs)", out_path.name, len(idx), time.time() - started
        )

    tr_out = CACHE_DIR / "train_hv_to_fr.npy"
    if not tr_out.exists():
        hv_df = pl.read_parquet(
            HV_FLAT / "train/feeds.parquet",
            columns=["fidx", "feed_id", "M", "cand_off"],
        ).sort("fidx")
        hv_feeds = hv_df["feed_id"].to_numpy().astype(np.int64)
        hv_sizes = hv_df["M"].to_numpy().astype(np.int64)
        hv_off = hv_df["cand_off"].to_numpy().astype(np.int64)
        fr_feeds = np.load(FRESH_DATA / "train/feed_id.npy").astype(np.int64)
        fr_sizes = np.load(FRESH_DATA / "train/M.npy").astype(np.int64)
        fr_off = np.r_[0, np.cumsum(fr_sizes)[:-1]].astype(np.int64)
        fr_ord = np.argsort(fr_feeds)
        fr_sorted = fr_feeds[fr_ord]
        pos = np.searchsorted(fr_sorted, hv_feeds)
        if not np.array_equal(fr_sorted[pos], hv_feeds):
            raise ValueError("train feed_id mismatch between ranker and fresh")
        fr_of_hv = fr_ord[pos].astype(np.int64)
        hv_items = np.load(HV_FLAT / "train/cand_item_id.npy", mmap_mode="r")
        fr_items = np.load(FRESH_DATA / "train/c_item_id.npy", mmap_mode="r")
        out = np.empty(len(hv_items), dtype=np.int32)

        @nb.njit(cache=False)
        def _map_rows(
            h_off: np.ndarray,
            h_sz: np.ndarray,
            h_it: np.ndarray,
            f_of_h: np.ndarray,
            f_off: np.ndarray,
            f_sz: np.ndarray,
            f_it: np.ndarray,
            dst: np.ndarray,
        ) -> int:
            bad = 0
            for hf in range(len(h_sz)):
                ff = f_of_h[hf]
                sz = h_sz[hf]
                if sz != f_sz[ff]:
                    bad += 1
                    continue
                ho, fo = h_off[hf], f_off[ff]
                for idx in range(sz):
                    item = h_it[ho + idx]
                    if f_it[fo + idx] == item:
                        dst[ho + idx] = fo + idx
                    else:
                        found = -1
                        for p in range(sz):
                            if f_it[fo + p] == item:
                                found = fo + p
                                break
                        if found < 0:
                            bad += 1
                        else:
                            dst[ho + idx] = found
            return bad

        bad = int(
            _map_rows(
                hv_off, hv_sizes, hv_items, fr_of_hv, fr_off, fr_sizes, fr_items, out
            )
        )
        if bad != 0:
            raise ValueError(f"train_hv_to_fr mismatches={bad}")
        np.save(tr_out, out)
        LOGGER.info(
            "Saved %s (%d rows, %.1fs)", tr_out.name, len(out), time.time() - started
        )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps-only", action="store_true")
    args = parser.parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    build_row_maps()
    if not args.maps_only:
        build_ab_counts_all()


if __name__ == "__main__":
    main()
