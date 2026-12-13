import math

import numpy as np
import polars as pl
import pytest

from avito_ranker import future_hist as H
from avito_ranker import future_model as FM

DAY, HOUR = 86400, 3600


def synth_feeds(seed=0, n=60, n_items=40, start=1_789_000_000, span=6 * DAY, users=12):
    rng = np.random.default_rng(seed)
    ts = np.sort(start + rng.integers(0, span, n)).astype(np.int64)
    if n > 5:
        ts[5] = ts[4]
    rows = []
    for i in range(n):
        m = int(rng.integers(3, 9))
        hl = int(rng.integers(0, 30))
        u = int(rng.integers(0, users))
        cand = rng.choice(n_items, m, replace=False) + 1
        rows.append(
            {
                'feed_id': 1000 + i,
                'timestamp': int(ts[i]),
                'user_id': u,
                'item_id': cand.tolist(),
                'category_id': (cand % 5 + 1).tolist(),
                'f1': rng.random(m).tolist(),
                'f2': rng.random(m).tolist(),
                'f3': rng.random(m).tolist(),
                'f4': rng.random(m).tolist(),
                'f5': np.round(rng.random(m), 1).tolist(),
                'target': (rng.random(m) < 0.2).astype(int).tolist(),
                'history__item_id': (rng.integers(1, n_items + 1, hl)).tolist(),
                'history__event_type': rng.integers(1, 6, hl).tolist(),
                'history__event_source': rng.integers(0, 3, hl).tolist(),
                'history__category_id': rng.integers(1, 6, hl).tolist(),
            }
        )
    return pl.DataFrame(
        rows,
        schema={
            'feed_id': pl.Int32,
            'timestamp': pl.Int32,
            'user_id': pl.Int32,
            'item_id': pl.List(pl.Int32),
            'category_id': pl.List(pl.Int8),
            'f1': pl.List(pl.Float32),
            'f2': pl.List(pl.Float32),
            'f3': pl.List(pl.Float32),
            'f4': pl.List(pl.Float32),
            'f5': pl.List(pl.Float32),
            'target': pl.List(pl.Int8),
            'history__item_id': pl.List(pl.Int32),
            'history__event_type': pl.List(pl.Int8),
            'history__event_source': pl.List(pl.Int8),
            'history__category_id': pl.List(pl.Int8),
        },
    )


def brute(rows, feeds, fut_end, past_start):
    """per-row loop over every event of every feed"""
    ev = []
    for f in feeds.iter_rows(named=True):
        for p, (it, et, s, c) in enumerate(
            zip(f['history__item_id'], f['history__event_type'], f['history__event_source'], f['history__category_id'])
        ):
            ev.append((f['feed_id'], f['timestamp'], f['user_id'], it, p, et == 1 and s == 1, c, 2 <= et <= 8))
    fts = sorted(f['timestamp'] for f in feeds.iter_rows(named=True))
    out = {c: [] for c in H.H_ALL if c not in ('hf_rate_fc', 'hf_fc_vel')}
    for r, fe, ps in zip(rows.iter_rows(named=True), fut_end, past_start):
        t = r['timestamp']
        end = min(max(int(fe), t), t + FM.MAX_FUT)
        st = min(max(int(ps), t - FM.MAX_PAST), t)
        ok = [
            e
            for e in ev
            if e[3] == r['item_id']
            and e[0] != r['feed_id']
            and e[1] != t
            and (e[2] != r['user_id'] or r['user_id'] == 0)
        ]
        fut = [(e, e[1] - t) for e in ok if t < e[1] <= end]
        pst = [(e, t - e[1]) for e in ok if st <= e[1] < t]
        out['hf_fc_6h'].append(sum(1 for e, d in fut if e[5] and d <= 6 * HOUR))
        out['hf_fc_6h_1d'].append(sum(1 for e, d in fut if e[5] and 6 * HOUR < d <= DAY))
        out['hf_fc_1_4d'].append(sum(1 for e, d in fut if e[5] and d > DAY))
        out['hf_fc_recent'].append(sum(1 for e, d in fut if e[5] and e[4] < H.POS_RECENT and d <= DAY))
        out['hf_oth_1d'].append(sum(1 for e, d in fut if not e[5] and d <= DAY))
        out['hf_oth_1_4d'].append(sum(1 for e, d in fut if not e[5] and d > DAY))
        out['hf_feeds_4d'].append(len({e[0] for e, _ in fut}))
        out['hf_fc_1h'].append(sum(1 for e, d in fut if e[5] and d <= HOUR))
        out['hf_fc_feeds_4d'].append(len({e[0] for e, _ in fut if e[5]}))
        out['hf_deep_4d'].append(sum(1 for e, _ in fut if e[7]))
        out['hp_deep_4d'].append(sum(1 for e, _ in pst if e[7]))
        fcs = [(e, d) for e, d in fut if e[5]]
        out['hf_minpos_fc'].append(min(e[4] for e, _ in fcs) if fcs else np.nan)
        out['hf_lgap_fc'].append(math.log(min(d for _, d in fcs) / 3600.0) if fcs else np.nan)
        out['hp_fc_1d'].append(sum(1 for e, d in pst if e[5] and d <= DAY))
        out['hp_fc_1_4d'].append(sum(1 for e, d in pst if e[5] and d > DAY))
        out['hp_oth_4d'].append(sum(1 for e, d in pst if not e[5]))
        out['hp_feeds_4d'].append(len({e[0] for e, _ in pst}))
        out['hf_obs_lfeeds'].append(math.log1p(sum(1 for x in fts if t < x <= end)))
        out['hp_obs_lfeeds'].append(math.log1p(sum(1 for x in fts if st <= x < t)))
        e1, s1 = min(t + DAY, end), max(t - DAY, st)
        rc = [e for e in ev if e[5] and e[4] < H.POS_RECENT and e[6] == r['cat']]
        nf = sum(1 for x in fts if t < x <= e1)
        out['hf_cat_fc'].append(sum(1 for e in rc if t < e[1] <= e1) / (nf + 1.0) if end > t else np.nan)
        nfp = sum(1 for x in fts if s1 <= x < t)
        out['hp_cat_fc'].append(sum(1 for e in rc if s1 <= e[1] < t) / (nfp + 1.0) if t > s1 else np.nan)
    return {k: np.asarray(v, np.float64) for k, v in out.items()}


def frame_inputs(seed=0, **kw):
    feeds = synth_feeds(seed, **kw)
    rows = H.rows_with_user(feeds)
    rng = np.random.default_rng(seed + 7)
    ts = rows['timestamp'].to_numpy().astype(np.int64)
    fut_end = ts + rng.integers(-HOUR, 5 * DAY, rows.height)
    past_start = ts - rng.integers(-HOUR, 5 * DAY, rows.height)
    return feeds, rows, fut_end, past_start


@pytest.mark.parametrize('seed,chunks', [(0, 1), (1, 3), (2, 4)])
def test_item_and_category_features_equal_brute_force(seed, chunks):
    feeds, rows, fe, ps = frame_inputs(seed)
    ev = H.history_events(feeds)
    got = H.item_features(rows, ev, fe, ps, chunks)
    got.update(H.category_features(rows, ev, H.feed_times(feeds), fe, ps))
    want = brute(rows, feeds, fe, ps)
    for c, w in want.items():
        np.testing.assert_allclose(got[c], w, rtol=1e-12, atol=1e-12, err_msg=c)
    assert (want['hf_fc_6h'] + want['hf_fc_6h_1d'] + want['hf_fc_1_4d']).sum() > 0 and want['hp_fc_1d'].sum() + want[
        'hp_fc_1_4d'
    ].sum() > 0


def test_counterfactual_equals_no_future_rows():
    feeds, rows, fe, ps = frame_inputs(3)
    ev, ft = H.history_events(feeds), H.feed_times(feeds)
    src = FM.make_source(rows)
    ts = rows['timestamp'].to_numpy().astype(np.int64)
    X = FM.feature_frame(rows, src, fe, ps)
    Hm = H.h_frame(rows, ev, ft, fe, ps, X)
    X0 = FM.feature_frame(rows, src, ts, ps)
    H0 = H.h_frame(rows, ev, ft, ts, ps, X0)
    np.testing.assert_array_equal(np.nan_to_num(H.counterfactual_h(Hm), nan=-7.0), np.nan_to_num(H0, nan=-7.0))
    Z = H.v2_matrix(X, Hm)
    np.testing.assert_array_equal(
        np.nan_to_num(H.counterfactual_v2(Z, H.V2_NAMES)[:, len(FM.FEATURES) :], nan=-7.0), np.nan_to_num(H0, nan=-7.0)
    )
    assert np.isfinite(Hm[:, H.H_ALL.index('hf_rate_fc')]).any()


def test_same_user_is_never_read_and_anonymous_reads_others():
    base = synth_feeds(4, n=4)
    d = base.with_columns(
        pl.Series(
            'timestamp',
            [1_789_000_000, 1_789_000_000 + HOUR, 1_789_000_000 + 2 * HOUR, 1_789_000_000 + 3 * HOUR],
            dtype=pl.Int32,
        ),
        pl.Series('user_id', [7, 7, 0, 9], dtype=pl.Int32),
        pl.Series('item_id', [[5], [6], [5], [6]], dtype=pl.List(pl.Int32)),
        pl.Series('category_id', [[1], [1], [1], [1]], dtype=pl.List(pl.Int8)),
        *[pl.Series(c, [[0.5]] * 4, dtype=pl.List(pl.Float32)) for c in ('f1', 'f2', 'f3', 'f4', 'f5')],
        pl.Series('target', [[1]] * 4, dtype=pl.List(pl.Int8)),
        pl.Series('history__item_id', [[], [5], [5], [5]], dtype=pl.List(pl.Int32)),
        pl.Series('history__event_type', [[], [1], [1], [1]], dtype=pl.List(pl.Int8)),
        pl.Series('history__event_source', [[], [1], [1], [1]], dtype=pl.List(pl.Int8)),
        pl.Series('history__category_id', [[], [1], [1], [1]], dtype=pl.List(pl.Int8)),
    )
    rows = H.rows_with_user(d)
    ts = rows['timestamp'].to_numpy().astype(np.int64)
    f = H.item_features(rows, H.history_events(d), ts + DAY, ts - DAY, 1)

    assert f['hf_fc_6h'][0] == 2 and f['hf_feeds_4d'][0] == 2

    assert f['hf_fc_6h'][2] == 1 and f['hp_fc_1d'][2] == 1


def test_window_edges_and_own_second():
    d = synth_feeds(5, n=3).with_columns(
        pl.Series('timestamp', [1_789_000_000, 1_789_000_000, 1_789_000_000 + 6 * HOUR], dtype=pl.Int32),
        pl.Series('user_id', [1, 2, 3], dtype=pl.Int32),
        pl.Series('item_id', [[8], [9], [9]], dtype=pl.List(pl.Int32)),
        pl.Series('category_id', [[2], [2], [2]], dtype=pl.List(pl.Int8)),
        *[pl.Series(c, [[0.1]] * 3, dtype=pl.List(pl.Float32)) for c in ('f1', 'f2', 'f3', 'f4', 'f5')],
        pl.Series('target', [[0]] * 3, dtype=pl.List(pl.Int8)),
        pl.Series('history__item_id', [[], [8], [8]], dtype=pl.List(pl.Int32)),
        pl.Series('history__event_type', [[], [1], [1]], dtype=pl.List(pl.Int8)),
        pl.Series('history__event_source', [[], [1], [1]], dtype=pl.List(pl.Int8)),
        pl.Series('history__category_id', [[], [2], [2]], dtype=pl.List(pl.Int8)),
    )
    rows = H.rows_with_user(d)
    ts = rows['timestamp'].to_numpy().astype(np.int64)
    f = H.item_features(rows, H.history_events(d), ts + DAY, ts - DAY, 1)
    assert f['hf_fc_6h'][0] == 1 and f['hf_fc_6h_1d'][0] == 0
    f2 = H.item_features(rows, H.history_events(d), ts + 6 * HOUR - 1, ts - DAY, 1)
    assert f2['hf_fc_6h'][0] == 0


def test_world_frames_reproduce_v1_world_features():
    feeds = synth_feeds(6, n=80)
    data_end = int(feeds['timestamp'].max())
    rows_v1 = FM.explode_rows(feeds.select(FM.RAW_COLS + ['target']))
    for neg_keep in (0.3, None):
        Xa, ya, fa, ia = FM.world_features(rows_v1, data_end, 0, 5, neg_keep)
        Xb, Hb, yb, fb, ib = H.world_frames(feeds, data_end, 0, 5, neg_keep)
        np.testing.assert_array_equal(np.nan_to_num(Xa, nan=-9), np.nan_to_num(Xb, nan=-9))
        np.testing.assert_array_equal(ya, yb)
        np.testing.assert_array_equal(fa, fb)
        np.testing.assert_array_equal(ia, ib)
        assert Hb.shape == (len(yb), len(H.H_ALL))


def test_world_frames_history_source_superset():
    feeds = synth_feeds(7, n=90)
    data_end = int(feeds['timestamp'].max())
    own = feeds.filter(pl.col('feed_id') % 2 == 0)
    X1, H1, y1, f1, i1 = H.world_frames(own, data_end, 0, 3, None)
    X2, H2, y2, f2, i2 = H.world_frames(own, data_end, 0, 3, None, hist_feeds=feeds)
    np.testing.assert_array_equal(np.nan_to_num(X1, nan=-9), np.nan_to_num(X2, nan=-9))
    np.testing.assert_array_equal(f1, f2)
    rows = H.rows_with_user(own)

    rng = np.random.default_rng([0, 3])
    fd = rows.select('feed_id', 'timestamp').unique().sort('feed_id')
    h, p = FM.draw_horizons(fd.height, rng, None)
    ft_ = fd['timestamp'].to_numpy().astype(np.int64)
    hz = pl.DataFrame({'feed_id': fd['feed_id'], 'fe': np.minimum(ft_ + h, data_end), 'ps': ft_ - p})
    r = rows.with_row_index('_r').join(hz, on='feed_id', how='left').sort('_r')
    want = brute(rows, feeds, r['fe'].to_numpy(), r['ps'].to_numpy())
    for c, w in want.items():
        np.testing.assert_allclose(H2[:, H.H_ALL.index(c)], w, rtol=1e-6, atol=1e-6, err_msg=c)
    assert (H2[:, H.H_ALL.index('hf_feeds_4d')] >= H1[:, H.H_ALL.index('hf_feeds_4d')]).all()


def test_velocity_column():
    feeds, rows, fe, ps = frame_inputs(9)
    ev, ft = H.history_events(feeds), H.feed_times(feeds)
    X = FM.feature_frame(rows, FM.make_source(rows), fe, ps)
    Hm = H.h_frame(rows, ev, ft, fe, ps, X)
    c = lambda n: Hm[:, H.H_ALL.index(n)].astype(np.float64)
    ts = rows['timestamp'].to_numpy().astype(np.int64)
    has = np.minimum(np.maximum(fe, ts), ts + FM.MAX_FUT) > ts
    want = np.where(has, np.log((c('hf_fc_6h') + c('hf_fc_6h_1d') + 1) / (c('hp_fc_1d') + 1)), np.nan)
    np.testing.assert_allclose(np.nan_to_num(c('hf_fc_vel'), nan=-5), np.nan_to_num(want, nan=-5), rtol=1e-6)
