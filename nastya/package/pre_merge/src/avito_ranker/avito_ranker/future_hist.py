from __future__ import annotations

import numpy as np
import polars as pl

from . import future_model as FM

DAY, HOUR = FM.DAY, 3600
POS_RECENT = 16
H_PAST = ['hp_fc_1d', 'hp_fc_1_4d', 'hp_oth_4d', 'hp_feeds_4d', 'hp_obs_lfeeds', 'hp_cat_fc', 'hp_deep_4d']
H_FUT = [
    'hf_fc_6h',
    'hf_fc_6h_1d',
    'hf_fc_1_4d',
    'hf_fc_recent',
    'hf_oth_1d',
    'hf_oth_1_4d',
    'hf_feeds_4d',
    'hf_minpos_fc',
    'hf_lgap_fc',
    'hf_obs_lfeeds',
    'hf_cat_fc',
    'hf_rate_fc',
    'hf_fc_1h',
    'hf_fc_feeds_4d',
    'hf_deep_4d',
    'hf_fc_vel',
]
H_ALL = H_PAST + H_FUT
H_ZERO = {
    'hf_fc_6h',
    'hf_fc_6h_1d',
    'hf_fc_1_4d',
    'hf_fc_recent',
    'hf_oth_1d',
    'hf_oth_1_4d',
    'hf_feeds_4d',
    'hf_obs_lfeeds',
    'hf_fc_1h',
    'hf_fc_feeds_4d',
    'hf_deep_4d',
}
HIST_COLS = ['history__item_id', 'history__event_type', 'history__event_source', 'history__category_id']


def history_events(feeds: pl.DataFrame) -> pl.DataFrame:
    """one row per history event of every feed: fb (feed), tb (its timestamp), ub (its user), item_id, pos (0 = newest), fc (type 1 from
    source 1 = a feed click), hcat (category of the event's item)"""
    d = (
        feeds.select(
            pl.col('feed_id').cast(pl.Int64).alias('fb'),
            pl.col('timestamp').cast(pl.Int64).alias('tb'),
            pl.col('user_id').cast(pl.Int64).alias('ub'),
            *HIST_COLS,
        )
        .with_columns(pl.int_ranges(0, pl.col('history__item_id').list.len()).alias('pos'))
        .explode(HIST_COLS + ['pos'])
        .drop_nulls('history__item_id')
    )
    return d.select(
        'fb',
        'tb',
        'ub',
        pl.col('history__item_id').cast(pl.Int64).alias('item_id'),
        pl.col('pos').cast(pl.Int32),
        ((pl.col('history__event_type') == 1) & (pl.col('history__event_source') == 1)).alias('fc'),
        pl.col('history__event_type').is_between(2, 8).alias('deep'),
        pl.col('history__category_id').cast(pl.Int64).alias('hcat'),
    )


def feed_times(feeds: pl.DataFrame) -> np.ndarray:
    return np.sort(feeds['timestamp'].cast(pl.Int64).to_numpy())


def _window(ts, fut_end, past_start):
    ts = np.asarray(ts, np.int64)
    end = np.minimum(np.maximum(np.asarray(fut_end, np.int64), ts), ts + FM.MAX_FUT)
    ps = np.minimum(np.maximum(np.asarray(past_start, np.int64), ts - FM.MAX_PAST), ts)
    return ts, end, ps


def item_features(rows: pl.DataFrame, ev: pl.DataFrame, fut_end, past_start, chunks: int = 4) -> dict[str, np.ndarray]:
    """per-item columns of H for `rows` (feed_id, timestamp, user_id, item_id) against the events `ev` (history_events); processed in
    chunks of item_id % chunks to bound the join"""
    n = rows.height
    ts, end, ps = _window(rows['timestamp'].to_numpy(), fut_end, past_start)
    R = pl.DataFrame(
        {
            'rid': np.arange(n, dtype=np.int64),
            'fa': rows['feed_id'].cast(pl.Int64).to_numpy(),
            't': ts,
            'u': rows['user_id'].cast(pl.Int64).to_numpy(),
            'item_id': rows['item_id'].cast(pl.Int64).to_numpy(),
            'end': end,
            'ps': ps,
        }
    )
    cnt_f = [
        'hf_fc_6h',
        'hf_fc_6h_1d',
        'hf_fc_1_4d',
        'hf_fc_recent',
        'hf_oth_1d',
        'hf_oth_1_4d',
        'hf_feeds_4d',
        'hf_fc_1h',
        'hf_fc_feeds_4d',
        'hf_deep_4d',
    ]
    cnt_p = ['hp_fc_1d', 'hp_fc_1_4d', 'hp_oth_4d', 'hp_feeds_4d', 'hp_deep_4d']
    out = {c: np.zeros(n) for c in cnt_f + cnt_p}
    out['hf_minpos_fc'] = np.full(n, np.nan)
    out['hf_lgap_fc'] = np.full(n, np.nan)
    d, fc, pos, deep = pl.col('d'), pl.col('fc'), pl.col('pos'), pl.col('deep')
    for k in range(max(int(chunks), 1)):
        Rk = R.filter(pl.col('item_id') % chunks == k) if chunks > 1 else R
        Ek = ev.filter(pl.col('item_id') % chunks == k) if chunks > 1 else ev
        J = Rk.join(Ek, on='item_id', how='inner').filter(
            (pl.col('fb') != pl.col('fa'))
            & (pl.col('tb') != pl.col('t'))
            & ((pl.col('ub') != pl.col('u')) | (pl.col('u') == 0))
        )
        F = J.filter((pl.col('tb') > pl.col('t')) & (pl.col('tb') <= pl.col('end'))).with_columns(
            (pl.col('tb') - pl.col('t')).alias('d')
        )
        if F.height:
            a = F.group_by('rid').agg(
                (fc & (d <= 6 * HOUR)).sum().alias('hf_fc_6h'),
                (fc & (d > 6 * HOUR) & (d <= DAY)).sum().alias('hf_fc_6h_1d'),
                (fc & (d > DAY)).sum().alias('hf_fc_1_4d'),
                (fc & (pos < POS_RECENT) & (d <= DAY)).sum().alias('hf_fc_recent'),
                ((~fc) & (d <= DAY)).sum().alias('hf_oth_1d'),
                ((~fc) & (d > DAY)).sum().alias('hf_oth_1_4d'),
                pl.col('fb').n_unique().alias('hf_feeds_4d'),
                pos.filter(fc).min().alias('hf_minpos_fc'),
                d.filter(fc).min().alias('dmin'),
                (fc & (d <= HOUR)).sum().alias('hf_fc_1h'),
                pl.col('fb').filter(fc).n_unique().alias('hf_fc_feeds_4d'),
                deep.sum().alias('hf_deep_4d'),
            )
            r = a['rid'].to_numpy()
            for c in cnt_f:
                out[c][r] = a[c].to_numpy().astype(np.float64)
            mp = a['hf_minpos_fc'].cast(pl.Float64).to_numpy()
            out['hf_minpos_fc'][r] = np.where(np.isfinite(mp), mp, np.nan)
            dm = a['dmin'].cast(pl.Float64).to_numpy()
            with np.errstate(invalid='ignore', divide='ignore'):
                out['hf_lgap_fc'][r] = np.where(np.isfinite(dm), np.log(dm / 3600.0), np.nan)
        P = J.filter((pl.col('tb') < pl.col('t')) & (pl.col('tb') >= pl.col('ps'))).with_columns(
            (pl.col('t') - pl.col('tb')).alias('d')
        )
        if P.height:
            a = P.group_by('rid').agg(
                (fc & (d <= DAY)).sum().alias('hp_fc_1d'),
                (fc & (d > DAY)).sum().alias('hp_fc_1_4d'),
                (~fc).sum().alias('hp_oth_4d'),
                pl.col('fb').n_unique().alias('hp_feeds_4d'),
                deep.sum().alias('hp_deep_4d'),
            )
            r = a['rid'].to_numpy()
            for c in cnt_p:
                out[c][r] = a[c].to_numpy().astype(np.float64)
        del J, F, P
    return out


def category_features(
    rows: pl.DataFrame, ev: pl.DataFrame, ft: np.ndarray, fut_end, past_start
) -> dict[str, np.ndarray]:
    """hf_obs_lfeeds / hp_obs_lfeeds (feeds readable after / before the row) and the category drift hf_cat_fc / hp_cat_fc; ft = sorted
    timestamps of every feed of the source"""
    ts, end, ps = _window(rows['timestamp'].to_numpy(), fut_end, past_start)
    cat = rows['cat'].cast(pl.Int64).to_numpy()
    ft = np.asarray(ft, np.int64)
    e = ev.filter(pl.col('fc') & (pl.col('pos') < POS_RECENT)).select('hcat', 'tb')
    key = np.sort((e['hcat'].to_numpy().astype(np.int64) << 32) | e['tb'].to_numpy().astype(np.int64))
    base = cat << 32
    out = {}
    with np.errstate(invalid='ignore', divide='ignore'):
        n_lat = np.searchsorted(ft, end, 'right') - np.searchsorted(ft, ts, 'right')
        n_ear = np.searchsorted(ft, ts, 'left') - np.searchsorted(ft, ps, 'left')
        out['hf_obs_lfeeds'] = np.log1p(n_lat.astype(np.float64))
        out['hp_obs_lfeeds'] = np.log1p(n_ear.astype(np.float64))
        e1 = np.minimum(ts + DAY, end)
        s1 = np.maximum(ts - DAY, ps)
        nf_fut = np.searchsorted(ft, e1, 'right') - np.searchsorted(ft, ts, 'right')
        nc_fut = np.searchsorted(key, base | e1, 'right') - np.searchsorted(key, base | ts, 'right')
        out['hf_cat_fc'] = np.where(end > ts, nc_fut / (nf_fut + 1.0), np.nan)
        nf_past = np.searchsorted(ft, ts, 'left') - np.searchsorted(ft, s1, 'left')
        nc_past = np.searchsorted(key, base | ts, 'left') - np.searchsorted(key, base | s1, 'left')
        out['hp_cat_fc'] = np.where(ts > s1, nc_past / (nf_past + 1.0), np.nan)
    return out


def h_frame(
    rows: pl.DataFrame, ev: pl.DataFrame, ft: np.ndarray, fut_end, past_start, X_v1: np.ndarray, chunks: int = 4
) -> np.ndarray:
    """[n, len(H_ALL)] float32 in H_ALL order; X_v1 = future_model.feature_frame of the same rows (its COUNTS give the later impressions)"""
    f = item_features(rows, ev, fut_end, past_start, chunks)
    f.update(category_features(rows, ev, ft, fut_end, past_start))
    ts, end, _ = _window(rows['timestamp'].to_numpy(), fut_end, past_start)
    n_imp = X_v1[:, [FM.FEATURES.index(c) for c in FM.COUNTS]].astype(np.float64).sum(1)
    fc = f['hf_fc_6h'] + f['hf_fc_6h_1d'] + f['hf_fc_1_4d']
    f['hf_rate_fc'] = np.where(end > ts, fc / (n_imp + 1.0), np.nan)
    with np.errstate(divide='ignore', invalid='ignore'):
        f['hf_fc_vel'] = np.where(
            end > ts, np.log((f['hf_fc_6h'] + f['hf_fc_6h_1d'] + 1.0) / (f['hp_fc_1d'] + 1.0)), np.nan
        )
    return np.stack([f[c] for c in H_ALL], 1).astype(np.float32)


def counterfactual_h(H: np.ndarray, names: list[str] | None = None) -> np.ndarray:
    """the H columns with the future unobserved (the values of a row with fut_end <= t)"""
    names = H_ALL if names is None else names
    Z = H.copy()
    for i, c in enumerate(names):
        if c in H_FUT:
            Z[:, i] = 0.0 if c in H_ZERO else np.nan
    return Z


V2_NAMES = FM.FEATURES + H_ALL


def rows_with_user(feeds: pl.DataFrame) -> pl.DataFrame:
    """future_model.explode_rows of the feeds (the exact row order v1 uses) + user_id"""
    cols = FM.RAW_COLS + (['target'] if 'target' in feeds.columns else [])
    r = FM.explode_rows(feeds.select(cols))
    u = feeds.select(pl.col('feed_id').cast(pl.Int64), pl.col('user_id').cast(pl.Int64))
    return r.with_row_index('_o').join(u, on='feed_id', how='left').sort('_o').drop('_o')


def world_frames(
    feeds: pl.DataFrame,
    data_end: int,
    seed: int,
    world: int,
    neg_keep: float | None,
    hz: np.ndarray | None = None,
    chunks: int = 4,
    hist_feeds: pl.DataFrame | None = None,
):
    """v1's world_features step for step (same rng stream: horizon draw first, negative subsample after the features) + the H family.
    Returns X_v1 [kept, FEATURES], H [kept, H_ALL], y, feed ids, item ids - X_v1 / y / ids equal future_model.world_features (tested).
    hist_feeds: the feeds whose histories (and timestamps) the H family reads - default `feeds`; a superset of `feeds` (the density-matched
    source, see the module docstring)."""
    rows = rows_with_user(feeds)
    src = FM.make_source(rows)
    rng = np.random.default_rng([seed, world])
    fd = rows.select('feed_id', 'timestamp').unique().sort('feed_id')
    h, p = FM.draw_horizons(fd.height, rng, hz)
    ft_ = fd['timestamp'].to_numpy().astype(np.int64)
    hzd = pl.DataFrame({'feed_id': fd['feed_id'], 'fut_end': np.minimum(ft_ + h, data_end), 'past_start': ft_ - p})
    r = rows.with_row_index('_r').join(hzd, on='feed_id', how='left').sort('_r').drop('_r')
    y = (r['target'].to_numpy() > 0).astype(np.float32)
    keep = np.ones(r.height, bool) if neg_keep is None else (y > 0) | (rng.random(r.height) < neg_keep)
    fe, pss = r['fut_end'].to_numpy(), r['past_start'].to_numpy()
    X = FM.feature_frame(r, src, fe, pss)
    hsrc = feeds if hist_feeds is None else hist_feeds
    H = h_frame(r, history_events(hsrc), feed_times(hsrc), fe, pss, X, chunks)
    return X[keep], H[keep], y[keep], r['feed_id'].to_numpy()[keep], r['item_id'].to_numpy()[keep]


def v2_matrix(X: np.ndarray, H: np.ndarray) -> np.ndarray:
    return np.concatenate([X, H], 1)


def counterfactual_v2(Z: np.ndarray, names: list[str]) -> np.ndarray:
    """counterfactual of a matrix whose columns are `names` (v1 FEATURES columns by future_model's rule, H columns by counterfactual_h)"""
    out = Z.copy()
    for i, c in enumerate(names):
        if c in FM.ALL_FUTURE:
            out[:, i] = 0.0 if c in FM.ZERO_IF_NO_FUTURE else np.nan
        elif c in H_FUT:
            out[:, i] = 0.0 if c in H_ZERO else np.nan
    return out


def inputs(Z: np.ndarray, booster) -> tuple[np.ndarray, list[str]]:
    names = booster.feature_name()
    return Z[:, [V2_NAMES.index(n) for n in names]], names


def increment_v2(A, Z: np.ndarray) -> np.ndarray:
    Za, names = inputs(Z, A)
    return A.predict(Za, raw_score=True) - A.predict(counterfactual_v2(Za, names), raw_score=True)


__all__ = [
    'H_ALL',
    'H_FUT',
    'H_PAST',
    'POS_RECENT',
    'V2_NAMES',
    'category_features',
    'counterfactual_h',
    'counterfactual_v2',
    'feed_times',
    'h_frame',
    'history_events',
    'increment_v2',
    'inputs',
    'item_features',
    'rows_with_user',
    'world_frames',
]
