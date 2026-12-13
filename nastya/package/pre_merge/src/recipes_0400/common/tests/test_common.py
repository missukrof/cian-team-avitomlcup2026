from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from recipes_0400.common.constants import (
    PUBLIC_TS_CUT,
    f4_to_age_seconds,
    moscow_day,
    scored_feed_mask,
    user_group_key,
)
from recipes_0400.common.metrics import (
    break_ties_fp32,
    count_within_feed_fp32_ties,
    ndcg_pessimistic_per_feed,
    verify_submission_frame,
    zfeed,
)
from recipes_0400.common.synth_store import build_synthetic_ecosystem


def test_pessimistic_ndcg_exact():

    code = np.array([0, 0, 0, 1, 1, 1, 2, 2], dtype=np.int64)
    tgt = np.array([1, 0, 0, 1, 0, 0, 0, 0], dtype=np.float64)
    sc = np.array([1.0, 1.0, 1.0, 2.0, 1.0, 0.0, 0.5, 0.5], dtype=np.float32)
    ndcg = ndcg_pessimistic_per_feed(code, tgt, sc)
    assert np.isclose(ndcg[0], 1.0 / np.log2(4.0))
    assert np.isclose(ndcg[1], 1.0)
    assert np.isclose(ndcg[2], 1.0)


def test_break_ties_fp32_eliminates_all_ties_and_preserves_order():
    fid = np.array([1, 1, 1, 1, 2, 2, 2], dtype=np.int64)
    iid = np.array([10, 20, 30, 40, 100, 200, 300], dtype=np.int64)

    p = np.array([1.0, 1.0 + 1e-12, 1.0, 0.5, -3.0, -3.0, -3.0], dtype=np.float64)
    sec = np.array([0.1, 0.2, 0.9, 0.0, 5.0, 2.0, 9.0], dtype=np.float64)
    assert count_within_feed_fp32_ties(fid, p.astype(np.float32)) > 0

    out = break_ties_fp32(fid, iid, p, secondary_score=sec)
    assert out.dtype == np.float32
    assert count_within_feed_fp32_ties(fid, out) == 0

    assert out[1] > out[2] > out[0] > out[3]

    assert out[6] > out[4] > out[5]


def test_scored_feed_mask_and_user_group_key():
    fid = np.array([10, 11, 12, 13, 14], dtype=np.int64)
    uid = np.array([0, 0, 500, 500, 700], dtype=np.int64)
    ts = np.array([100, 200, 150, 300, 100], dtype=np.int64)
    mask = scored_feed_mask(fid, uid, ts)

    assert mask.tolist() == [True, True, False, True, True]
    gk = user_group_key(uid, fid)

    assert gk[0] != gk[1] and gk[0] < 0 and gk[1] < 0
    assert gk[2] == gk[3] == 500


def test_f4_age_monotone():
    grid = np.linspace(0.0, 1.0, 65)
    ages = f4_to_age_seconds(grid)
    assert np.all(np.diff(ages) >= 0)
    assert ages[1] < 300 and ages[-1] > 1_000_000


def test_synthetic_ecosystem_and_verifier(tmp_path):
    eco = build_synthetic_ecosystem(
        tmp_path, n_train_stores=2, feeds_per_train_store=40, n_val_feeds=30, n_test_feeds=30
    )
    sub = pl.read_parquet(eco['sample_submission'])
    fid = sub['feed_id'].to_numpy()
    iid = sub['item_id'].to_numpy()
    scores = break_ties_fp32(fid, iid, np.linspace(0.0, 1.0, len(fid)))
    sub_ok = sub.with_columns(pl.Series('score', scores))
    stats = verify_submission_frame(sub_ok, sample=sub)
    assert stats['ties'] == 0 and stats['sample_exact_match'] is True

    for tag in eco['train_tags']:
        days = moscow_day(np.load(eco['store'] / tag / 'feeds.npz')['ts'])
        assert not np.isin(days, [20711, 20712]).any()
    test_ts = np.load(eco['store'] / 'test' / 'feeds.npz')['ts']
    assert (test_ts <= PUBLIC_TS_CUT).any() and (test_ts > PUBLIC_TS_CUT).any()
