from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

DAY = 86400
MSK = 3 * 3600
SHIFT = 32
MIN_GAP = 1800
MAX_FUT = 4 * DAY
MAX_PAST = 4 * DAY
FUT_EDGES = (0, MIN_GAP, 6 * 3600, DAY, 4 * DAY)
RATE = 75
PUBLIC_TS = 1790497920
RAW_COLS = ['feed_id', 'timestamp', 'item_id', 'category_id', 'f1', 'f2', 'f3', 'f4', 'f5']
LIST_COLS = ['item_id', 'category_id', 'f1', 'f2', 'f3', 'f4', 'f5']
PRESENT = [
    'f1',
    'f2',
    'f3',
    'f4',
    'f5',
    'cat',
    'hour',
    'n_past_1d',
    'n_past_1_4d',
    'prev_lgap',
    'prev_df5',
    'past_obs_h',
]
FUTURE = [
    'fut_obs_h',
    'n_0_30m',
    'n_30m_6h',
    'n_6h_1d',
    'n_1d_4d',
    'next_lgap',
    'next_df5',
    'next_df4',
    'next_night',
    'next2_lgap',
    'next2_df5',
    'last1d_lgap',
    'last1d_df5',
    'last4d_lgap',
    'last4d_df5',
]
COUNTS = ['n_0_30m', 'n_30m_6h', 'n_6h_1d', 'n_1d_4d']


FUTURE_EXTRA = [
    'chg_lgap',
    'chg_df5',
    'chg_night',
    'chg_lo_lgap',
    'n_unchanged',
    'ctx_chg_df5',
    'dev_chg_df5',
    'ctx_chg_share',
]


FUTURE_V3 = [
    'next_df5_res',
    'chg_df5_res',
    'last1d_df5_res',
    'last4d_df5_res',
    'bg_exp_win',
    'bg_haz_win',
    'bg_haz_chg',
]
FEATURES_V1 = PRESENT + FUTURE


FUTURE_T = ['next10_lgap', 'next10_df5', 'next60_lgap', 'next60_df5']
FEATURES = PRESENT + FUTURE + FUTURE_EXTRA + FUTURE_V3 + FUTURE_T


FEATURES_OWN = PRESENT + ['fut_obs_h'] + FUTURE_EXTRA
FEATURES_OWN3 = PRESENT + ['fut_obs_h'] + FUTURE_EXTRA + ['chg_df5_res', 'bg_exp_win', 'bg_haz_win', 'bg_haz_chg']


_RES = {'next_df5': 'next_df5_res', 'last1d_df5': 'last1d_df5_res', 'last4d_df5': 'last4d_df5_res'}
FEATURES_V1RES = PRESENT + [_RES.get(c, c) for c in FUTURE if c != 'next2_df5']
FEATURES_T = FEATURES_V1 + FUTURE_T
ALL_FUTURE = FUTURE + FUTURE_EXTRA + FUTURE_V3 + FUTURE_T
ZERO_IF_NO_FUTURE = set(COUNTS) | {'fut_obs_h', 'n_unchanged', 'bg_exp_win', 'bg_haz_win'}
F5_LEVELS = np.array([0.2, 0.35, 0.5, 0.7])
BG_PRIOR_H = 20.0
BG_MAX_GAP = 24 * 3600

P_H0, P_HFULL, P_P0 = 0.15, 0.15, 0.20
PARAMS = {
    'objective': 'binary',
    'learning_rate': 0.05,
    'num_leaves': 63,
    'min_data_in_leaf': 2000,
    'feature_fraction': 0.9,
    'bagging_fraction': 0.8,
    'bagging_freq': 1,
    'lambda_l2': 10.0,
    'max_bin': 255,
    'verbose': -1,
    'seed': 0,
    'deterministic': True,
    'force_row_wise': True,
}


def explode_rows(feeds: pl.DataFrame) -> pl.DataFrame:
    """one row per candidate: feed_id, timestamp (int64), item_id (int64), cat, f1-f5 (float32), target (int8; -1 when absent)"""
    has_t = 'target' in feeds.columns
    cols = LIST_COLS + (['target'] if has_t else [])
    d = feeds.select(['feed_id', 'timestamp'] + cols).explode(cols)
    return d.select(
        pl.col('feed_id').cast(pl.Int64),
        pl.col('timestamp').cast(pl.Int64),
        pl.col('item_id').cast(pl.Int64),
        pl.col('category_id').cast(pl.Int16).alias('cat'),
        *[pl.col(f'f{i}').cast(pl.Float32) for i in range(1, 6)],
        (pl.col('target').cast(pl.Int8) if has_t else pl.lit(-1, pl.Int8).alias('target')),
    )


def covered_days(feed_ts: np.ndarray, min_share: float = 0.05) -> np.ndarray:
    """Moscow days with data: at least min_share of the median day's feeds (drops the boundary artefacts - one timestamp with 1-42
    feeds at the start of an otherwise empty day, e.g. train 20711 / 20716, val 20719 / 20721)"""
    day, n = np.unique((np.asarray(feed_ts, np.int64) + MSK) // DAY, return_counts=True)
    return day[n >= min_share * np.median(n)]


def observed(a: np.ndarray, b: np.ndarray, days: np.ndarray) -> np.ndarray:
    """seconds of (a, b] that fall on covered days (holes are not observed time)"""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    out = np.zeros(np.broadcast(a, b).shape)
    for d in np.asarray(days, np.int64):
        ds = d * DAY - MSK
        out += np.clip(np.minimum(b, ds + DAY) - np.maximum(a, ds), 0, None)
    return out


@dataclass
class Source:
    """the impressions a row may read its past / future from, sorted by (item, time, feed)"""

    key: np.ndarray
    item: np.ndarray
    ts: np.ndarray
    f4: np.ndarray
    f5: np.ndarray
    days: np.ndarray
    next_change: np.ndarray | None = None
    bg: dict | None = None


def make_source(rows: pl.DataFrame) -> Source:
    cols = ['item_id', 'timestamp', 'feed_id', 'f4', 'f5'] + (['cat'] if 'cat' in rows.columns else [])
    d = rows.select(cols).sort(['item_id', 'timestamp', 'feed_id'])
    item, ts = d['item_id'].to_numpy().astype(np.int64), d['timestamp'].to_numpy().astype(np.int64)
    if len(ts) and (ts.min() < 0 or ts.max() + MAX_FUT >= 1 << SHIFT):
        raise ValueError('timestamps out of the key range')
    feed_ts = rows.select('feed_id', 'timestamp').unique()['timestamp'].to_numpy()
    f5 = d['f5'].to_numpy().astype(np.float64)
    n = len(item)
    nxt = np.full(n, n, np.int64)
    if n:
        boundary = np.r_[True, (item[1:] != item[:-1]) | (f5[1:] != f5[:-1])]
        starts = np.flatnonzero(boundary)
        run = np.cumsum(boundary) - 1
        nxt = np.r_[starts[1:], n][run]
        ok = nxt < n
        nxt[ok] = np.where(item[nxt[ok]] == item[ok], nxt[ok], n)
    cat = d['cat'].to_numpy().astype(np.int64) if 'cat' in d.columns else np.zeros(n, np.int64)
    return Source(
        (item << SHIFT) + ts,
        item,
        ts,
        d['f4'].to_numpy().astype(np.float64),
        f5,
        covered_days(feed_ts),
        nxt,
        background(item, ts, f5, cat),
    )


def f5_level(f5) -> np.ndarray:
    return np.searchsorted(F5_LEVELS, np.nan_to_num(np.asarray(f5, np.float64)), 'right')


def background(item, ts, f5, cat) -> dict:
    """Hourly background of the source from consecutive impressions of the same item (gap <= 24 h, assigned to the hour of the pair's
    midpoint): drift = sum of f5 changes / pair-hours, hazard = changed pairs / pair-hours, per (category, f5 level of the earlier
    impression) cell, shrunk with BG_PRIOR_H pseudo pair-hours to (f5 level) of that hour, which is shrunk to the hour, which is shrunk to
    the whole source. Stored cumulatively over the hour grid: expected drift / changes over (a, b] = C(b) - C(a), linear inside an hour."""
    n = len(ts)
    t0 = int(ts.min()) // 3600 * 3600 - 3600 if n else 0
    nh = (int(ts.max()) + MAX_FUT - t0) // 3600 + 2 if n else 2
    ncat, nlev = 128, len(F5_LEVELS) + 1
    ok = np.zeros(max(n - 1, 0), bool)
    if n > 1:
        gap = ts[1:] - ts[:-1]
        ok = (item[1:] == item[:-1]) & (gap > 0) & (gap <= BG_MAX_GAP)
    i = np.flatnonzero(ok)
    gh = (ts[i + 1] - ts[i]) / 3600.0
    dd = f5[i + 1] - f5[i]
    ch = (dd != 0).astype(np.float64)
    hr = np.clip(((ts[i] + ts[i + 1]) // 2 - t0) // 3600, 0, nh - 1)
    c = np.clip(cat[i], 0, ncat - 1)
    lv = f5_level(f5[i])

    def agg(index, size):
        return (
            np.bincount(index, weights=dd, minlength=size),
            np.bincount(index, weights=ch, minlength=size),
            np.bincount(index, weights=gh, minlength=size),
        )

    g_h = gh.sum()
    glob_d, glob_c = dd.sum() / max(g_h, 1e-9), ch.sum() / max(g_h, 1e-9)
    h_d, h_c, h_h = agg(hr, nh)
    r_h = (h_d + BG_PRIOR_H * glob_d) / (h_h + BG_PRIOR_H)
    z_h = (h_c + BG_PRIOR_H * glob_c) / (h_h + BG_PRIOR_H)
    l_d, l_c, l_h = (a.reshape(nh, nlev) for a in agg(hr * nlev + lv, nh * nlev))
    r_l = (l_d + BG_PRIOR_H * r_h[:, None]) / (l_h + BG_PRIOR_H)
    z_l = (l_c + BG_PRIOR_H * z_h[:, None]) / (l_h + BG_PRIOR_H)
    k_d, k_c, k_h = (a.reshape(nh, ncat, nlev) for a in agg((hr * ncat + c) * nlev + lv, nh * ncat * nlev))
    r_k = (k_d + BG_PRIOR_H * r_l[:, None, :]) / (k_h + BG_PRIOR_H)
    z_k = (k_c + BG_PRIOR_H * z_l[:, None, :]) / (k_h + BG_PRIOR_H)
    zero = np.zeros((1, ncat, nlev))
    return {
        't0': t0,
        'nh': nh,
        'drift': np.concatenate([zero, np.cumsum(r_k, 0)]).astype(np.float32),
        'haz': np.concatenate([zero, np.cumsum(z_k, 0)]).astype(np.float32),
    }


def bg_between(src: Source, which: str, cat, lev, a, b) -> np.ndarray:
    """background expectation over (a, b] (seconds) for cells (cat, lev): cumulative table, linear inside the hour; NaN where b is NaN"""
    bg = src.bg
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    ok = np.isfinite(b)
    if bg is None:
        return np.where(ok, 0.0, np.nan)
    C = bg[which]
    c = np.clip(np.asarray(cat, np.int64), 0, C.shape[1] - 1)
    lv = np.asarray(lev, np.int64)

    def at(t):
        x = np.clip((np.nan_to_num(t) - bg['t0']) / 3600.0, 0, bg['nh'] - 1e-6)
        k = np.floor(x).astype(np.int64)
        w = x - k
        return C[k, c, lv] * (1 - w) + C[np.minimum(k + 1, bg['nh']), c, lv] * w

    return np.where(ok, at(b) - at(a), np.nan)


def row_features(src: Source, item, ts, f4, f5, fut_end, past_start, cat=None) -> dict[str, np.ndarray]:
    """Past / future features of target rows (item, ts, f4, f5 arrays) against `src`. fut_end: last second whose impressions may be
    read as future (per row; values < ts mean none); past_start: first second readable as past. Impressions at the row's own second
    (its feed and simultaneous feeds) are neither past nor future. NaN = no such impression."""
    item, ts = np.asarray(item, np.int64), np.asarray(ts, np.int64)
    f4, f5 = np.asarray(f4, np.float64), np.asarray(f5, np.float64)
    K, N = src.key, len(src.key)
    sts = src.ts.astype(np.float64)
    base = item << SHIFT
    end = np.minimum(np.maximum(np.asarray(fut_end, np.int64), ts), ts + MAX_FUT)
    ps = np.minimum(np.maximum(np.asarray(past_start, np.int64), ts - MAX_PAST), ts)

    def right(x):
        return np.searchsorted(K, base + x, 'right')

    def left(x):
        return np.searchsorted(K, base + x, 'left')

    def at(idx, ok, arr):
        return np.where(ok, arr[np.clip(idx, 0, max(N - 1, 0))], np.nan) if N else np.full(len(ts), np.nan)

    def match(idx):
        c = np.clip(idx, 0, max(N - 1, 0))
        return (idx >= 0) & (idx < N) & (src.item[c] == item) if N else np.zeros(len(ts), bool)

    out = {}
    with np.errstate(invalid='ignore'):
        for (a, b), name in zip(zip(FUT_EDGES[:-1], FUT_EDGES[1:]), COUNTS):
            out[name] = (right(np.minimum(ts + b, end)) - right(np.minimum(ts + a, end))).astype(np.float64)
        j = left(ts + MIN_GAP)
        ok = match(j) & (at(j, True, sts) <= end)
        tj = at(j, ok, sts)
        out['next_lgap'] = np.log((tj - ts) / 3600.0)
        out['next_df5'] = at(j, ok, src.f5) - f5
        out['next_df4'] = at(j, ok, src.f4) - f4
        out['next_night'] = np.where(
            ok, (np.floor((np.nan_to_num(tj) + MSK) / DAY) != (ts + MSK) // DAY).astype(np.float64), np.nan
        )
        for name, gap in (('next10', 600), ('next60', 3600)):
            jg = left(ts + gap)
            okg = match(jg) & (at(jg, True, sts) <= end)
            out[f'{name}_lgap'] = np.log((at(jg, okg, sts) - ts) / 3600.0)
            out[f'{name}_df5'] = at(jg, okg, src.f5) - f5
        ok2 = ok & match(j + 1) & (at(j + 1, True, sts) <= end)
        out['next2_lgap'] = np.log((at(j + 1, ok2, sts) - ts) / 3600.0)
        out['next2_df5'] = at(j + 1, ok2, src.f5) - f5
        for name, h in (('last1d', DAY), ('last4d', 4 * DAY)):
            k = right(np.minimum(ts + h, end)) - 1
            okk = match(k) & (at(k, True, sts) >= ts + MIN_GAP)
            out[f'{name}_lgap'] = np.log((at(k, okk, sts) - ts) / 3600.0)
            out[f'{name}_df5'] = at(k, okk, src.f5) - f5
        out['fut_obs_h'] = observed(ts, end, src.days) / 3600.0

        rc = np.zeros(len(ts), np.int64) if cat is None else np.asarray(cat, np.int64)
        rl = f5_level(f5)
        tsf = ts.astype(np.float64)
        has_win = end > ts
        out['bg_exp_win'] = np.where(has_win, bg_between(src, 'drift', rc, rl, tsf, end.astype(np.float64)), 0.0)
        out['bg_haz_win'] = np.where(has_win, bg_between(src, 'haz', rc, rl, tsf, end.astype(np.float64)), 0.0)
        out['next_df5_res'] = out['next_df5'] - bg_between(src, 'drift', rc, rl, tsf, tj)
        for name in ('last1d', 'last4d'):
            tl = ts + np.exp(out[f'{name}_lgap']) * 3600.0
            out[f'{name}_df5_res'] = out[f'{name}_df5'] - bg_between(src, 'drift', rc, rl, tsf, tl)

        j0 = right(ts)
        nc = src.next_change if src.next_change is not None else np.full(N, N, np.int64)
        j0c = np.clip(j0, 0, max(N - 1, 0))
        same0 = match(j0) & (at(j0, True, src.f5) == f5)
        q = np.where(match(j0) & ~same0, j0, np.where(match(j0), nc[j0c] if N else j0, N))
        okq = match(q) & (at(q, True, sts) <= end)
        tq = at(q, okq, sts)
        out['chg_lgap'] = np.log((tq - ts) / 3600.0)
        out['chg_df5'] = at(q, okq, src.f5) - f5
        out['chg_night'] = np.where(
            okq, (np.floor((np.nan_to_num(tq) + MSK) / DAY) != (ts + MSK) // DAY).astype(np.float64), np.nan
        )
        lo = q - 1
        oklo = okq & (lo >= j0) & match(lo)
        out['chg_lo_lgap'] = np.log((at(lo, oklo, sts) - ts) / 3600.0)
        r_end = right(end)
        out['n_unchanged'] = np.clip(np.where(okq, q, r_end) - j0, 0, None).astype(np.float64) * (end > ts)
        out['bg_haz_chg'] = bg_between(src, 'haz', rc, rl, tsf, tq)
        out['chg_df5_res'] = out['chg_df5'] - bg_between(src, 'drift', rc, rl, tsf, tq)
        lo_t = left(ts)
        out['n_past_1d'] = (lo_t - left(np.maximum(ts - DAY, ps))).astype(np.float64)
        out['n_past_1_4d'] = (left(np.maximum(ts - DAY, ps)) - left(ps)).astype(np.float64)
        p = right(ts - MIN_GAP) - 1
        okp = match(p) & (at(p, True, sts) >= ps)
        out['prev_lgap'] = np.log((ts - at(p, okp, sts)) / 3600.0)
        out['prev_df5'] = f5 - at(p, okp, src.f5)
        out['past_obs_h'] = observed(ps, ts, src.days) / 3600.0
    return out


def feature_frame(rows: pl.DataFrame, src: Source, fut_end, past_start) -> np.ndarray:
    """[n, len(FEATURES)] float32 in FEATURES order for the rows of `rows` (columns of explode_rows)"""
    ts = rows['timestamp'].to_numpy().astype(np.int64)
    f = row_features(
        src,
        rows['item_id'].to_numpy(),
        ts,
        rows['f4'].to_numpy(),
        rows['f5'].to_numpy(),
        fut_end,
        past_start,
        rows['cat'].to_numpy() if 'cat' in rows.columns else None,
    )
    for c in ('f1', 'f2', 'f3', 'f4', 'f5'):
        f[c] = rows[c].to_numpy().astype(np.float64)
    f['cat'] = rows['cat'].to_numpy().astype(np.float64)
    f['hour'] = ((ts + MSK) % DAY) / 3600.0
    ctx = (
        pl.DataFrame({'f': rows['feed_id'].to_numpy(), 'c': f['chg_df5']})
        .with_columns(pl.col('c').fill_nan(None))
        .select(pl.col('c').mean().over('f').alias('m'), pl.col('c').is_not_null().mean().over('f').alias('s'))
    )
    f['ctx_chg_df5'] = ctx['m'].fill_null(np.nan).to_numpy().astype(np.float64)
    f['dev_chg_df5'] = f['chg_df5'] - f['ctx_chg_df5']
    f['ctx_chg_share'] = np.where(np.isfinite(f['ctx_chg_df5']), ctx['s'].to_numpy(), np.nan)
    return np.stack([f[c] for c in FEATURES], 1).astype(np.float32)


def counterfactual(X: np.ndarray, names: list[str] | None = None) -> np.ndarray:
    """the same rows with the future unobserved - exactly what feature_frame gives with fut_end = ts (for every row of the feed);
    names: the columns of X (default FEATURES)"""
    names = FEATURES if names is None else names
    Z = X.copy()
    for i, c in enumerate(names):
        if c in ALL_FUTURE:
            Z[:, i] = 0.0 if c in ZERO_IF_NO_FUTURE else np.nan
    return Z


def draw_horizons(n: int, rng: np.random.Generator, hz: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """per training feed: (readable future h, readable past p) in seconds. hz (I255): the readable futures of the test feeds - with it
    h is 0 for P_H0 of the feeds (the counterfactual state) and otherwise drawn from the test's own horizons (Public ~30% with 2.5-4 d,
    Private ~70% with 0-2.5 d), instead of uniform up to 4 d"""
    u = rng.random(n)
    if hz is not None:
        h = np.where(u < P_H0, 0.0, rng.choice(np.asarray(hz, np.float64), n, replace=True))
        p = np.where(rng.random(n) < P_P0, 0.0, rng.random(n) * MAX_PAST)
        return h.astype(np.int64), p.astype(np.int64)
    h = np.where(u < P_H0, 0.0, np.where(u < P_H0 + P_HFULL, float(MAX_FUT), rng.random(n) * MAX_FUT))
    p = np.where(rng.random(n) < P_P0, 0.0, rng.random(n) * MAX_PAST)
    return h.astype(np.int64), p.astype(np.int64)


def world_rows(rows: pl.DataFrame, rate: int, world: int) -> pl.DataFrame:
    return rows.filter(pl.col('feed_id') % rate == world)


def world_features(
    rows: pl.DataFrame, data_end: int, seed: int, world: int, neg_keep: float | None, hz: np.ndarray | None = None
):
    """features of one training world (rows = all candidates of the world's feeds; its own source): X, y, feed ids, kept-row mask.
    neg_keep None = keep every row (report worlds)."""
    src = make_source(rows)
    rng = np.random.default_rng([seed, world])
    feeds = rows.select('feed_id', 'timestamp').unique().sort('feed_id')
    h, p = draw_horizons(feeds.height, rng, hz)
    ft = feeds['timestamp'].to_numpy().astype(np.int64)
    hz = pl.DataFrame({'feed_id': feeds['feed_id'], 'fut_end': np.minimum(ft + h, data_end), 'past_start': ft - p})
    r = rows.with_row_index('_r').join(hz, on='feed_id', how='left').sort('_r').drop('_r')
    y = (r['target'].to_numpy() > 0).astype(np.float32)
    keep = np.ones(r.height, bool) if neg_keep is None else (y > 0) | (rng.random(r.height) < neg_keep)

    X = feature_frame(r, src, r['fut_end'].to_numpy(), r['past_start'].to_numpy())
    return X[keep], y[keep], r['feed_id'].to_numpy()[keep], r['item_id'].to_numpy()[keep]


def read_split_feeds(files: list[Path], feed_filter: pl.Expr | None = None) -> pl.DataFrame:
    """one row per feed (list columns), the columns explode_rows needs"""
    cols = RAW_COLS + (['target'] if 'target' in pl.scan_parquet(files[0]).collect_schema().names() else [])
    q = pl.scan_parquet(files).select(cols)
    if feed_filter is not None:
        q = q.filter(feed_filter)
    return q.collect()


def read_split_rows(files: list[Path], feed_filter: pl.Expr | None = None) -> pl.DataFrame:
    return explode_rows(read_split_feeds(files, feed_filter))


def train_models(
    train_files: list[Path],
    out: Path,
    rate: int = RATE,
    worlds: tuple[int, ...] = tuple(range(16)),
    valid_worlds: tuple[int, ...] = (16, 17),
    report_world: int = 18,
    neg_keep: float = 0.12,
    seed: int = 0,
    rounds: int = 3000,
    log=print,
) -> dict:
    """B (present) and A (present + future, from B) on the training worlds; early stopping on the valid worlds; the report world (all
    rows) gives within-feed metrics. Writes out/fm_B.txt, fm_A.txt, fm.json."""
    import lightgbm as lgb

    from .metrics import per_feed_ndcg_fast

    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    need = sorted(set(worlds) | set(valid_worlds) | {report_world})
    if len(need) != len(worlds) + len(valid_worlds) + 1 or max(need) >= rate:
        raise ValueError('training / valid / report worlds must be distinct and < rate')
    data_end = int(pl.scan_parquet(train_files).select(pl.col('timestamp').max()).collect().item())
    log(f'fm: worlds {need} of 1/{rate}, train data end {data_end}')
    parts = {}
    for w in need:
        rw = read_split_rows(train_files, pl.col('feed_id') % rate == w)
        parts[w] = world_features(rw, data_end, seed, w, None if w == report_world else neg_keep)
        X, y_, _, _ = parts[w]
        cov = np.isfinite(X[:, FEATURES.index('next_lgap')]).mean()
        log(
            f'   world {w}: {rw.height:,} rows -> kept {len(y_):,} (clicks {int(y_.sum()):,}), readable later show {cov:.1%} '
            f'({time.time() - t0:.0f}s)'
        )
        del rw

    iv1 = [FEATURES.index(c) for c in FEATURES_V1]

    def stack(ws):
        return np.concatenate([parts[w][0][:, iv1] for w in ws]), np.concatenate([parts[w][1] for w in ws])

    Xt, yt = stack(worlds)
    Xv, yv = stack(valid_worlds)
    ip = [FEATURES_V1.index(c) for c in PRESENT]
    cat_p, cat_a = [PRESENT.index('cat')], [FEATURES_V1.index('cat')]
    cb = [lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)]
    dB = lgb.Dataset(Xt[:, ip], yt, feature_name=PRESENT, categorical_feature=cat_p, free_raw_data=False)
    dBv = lgb.Dataset(Xv[:, ip], yv, reference=dB, categorical_feature=cat_p)
    B = lgb.train(PARAMS, dB, rounds, valid_sets=[dBv], valid_names=['valid'], callbacks=cb)
    log(
        f'fm: B {B.best_iteration} rounds, valid logloss {B.best_score["valid"]["binary_logloss"]:.5f} ({time.time() - t0:.0f}s)'
    )
    mt, mv = B.predict(Xt[:, ip], raw_score=True), B.predict(Xv[:, ip], raw_score=True)
    dA = lgb.Dataset(Xt, yt, feature_name=FEATURES_V1, categorical_feature=cat_a, init_score=mt, free_raw_data=False)
    dAv = lgb.Dataset(Xv, yv, reference=dA, categorical_feature=cat_a, init_score=mv)
    A = lgb.train(PARAMS, dA, rounds, valid_sets=[dAv], valid_names=['valid'], callbacks=cb)
    log(
        f'fm: A {A.best_iteration} rounds, valid logloss {A.best_score["valid"]["binary_logloss"]:.5f} ({time.time() - t0:.0f}s)'
    )
    B.save_model(str(out / 'fm_B.txt'), num_iteration=B.best_iteration)
    A.save_model(str(out / 'fm_A.txt'), num_iteration=A.best_iteration)

    Xr, yr, fr, _ = parts[report_world]
    Xr = Xr[:, iv1]
    b = B.predict(Xr[:, ip], raw_score=True)
    a_full = A.predict(Xr, raw_score=True)
    adj = a_full - A.predict(counterfactual(Xr, FEATURES_V1), raw_score=True)
    cov = np.isfinite(Xr[:, FEATURES_V1.index('next_lgap')])
    nd = lambda s: per_feed_ndcg_fast(fr, yr, s)[1].mean()
    imp = dict(zip(FEATURES_V1, A.feature_importance('gain').round(1).tolist()))
    info = {
        'rate': rate,
        'worlds': list(worlds),
        'valid_worlds': list(valid_worlds),
        'report_world': report_world,
        'neg_keep': neg_keep,
        'seed': seed,
        'data_end': data_end,
        'features': FEATURES_V1,
        'present': PRESENT,
        'params': PARAMS,
        'horizon_draw': {'p_h0': P_H0, 'p_hfull': P_HFULL, 'p_p0': P_P0, 'max_fut': MAX_FUT, 'max_past': MAX_PAST},
        'rows_train': int(len(yt)),
        'rows_valid': int(len(yv)),
        'B_rounds': B.best_iteration,
        'A_rounds': A.best_iteration,
        'valid_logloss_B': B.best_score['valid']['binary_logloss'],
        'valid_logloss_A': A.best_score['valid']['binary_logloss'],
        'report': {
            'rows': int(len(yr)),
            'covered': float(cov.mean()),
            'ndcg_B': nd(b),
            'ndcg_B_adj': nd(b + adj),
            'ndcg_A': nd(b + a_full),
            'adj_sd_covered': float(adj[cov].std()),
            'adj_sd_uncovered': float(adj[~cov].std()),
        },
        'gain_importance_A': imp,
        'sha256': {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in ('fm_B.txt', 'fm_A.txt')},
    }
    (out / 'fm.json').write_text(json.dumps(info, indent=1))
    log(
        f'fm: report world {len(yr):,} rows, later show readable {cov.mean():.1%}: NDCG B {info["report"]["ndcg_B"]:.5f} -> B + adj '
        f'{info["report"]["ndcg_B_adj"]:.5f}; adj sd covered {info["report"]["adj_sd_covered"]:.3f} / uncovered '
        f'{info["report"]["adj_sd_uncovered"]:.3f} ({time.time() - t0:.0f}s)'
    )
    return info


class CbBooster:
    """a CatBoost model behind the two calls the pipeline makes on a LightGBM Booster: feature_name(), predict(X, raw_score=True)"""

    def __init__(self, path: Path):
        from catboost import CatBoostClassifier

        self.m = CatBoostClassifier()
        self.m.load_model(str(path))

    def feature_name(self) -> list[str]:
        return list(self.m.feature_names_)

    def predict(self, X, raw_score: bool = True):
        return self.m.predict(np.asarray(X, np.float32), prediction_type='RawFormulaVal', thread_count=-1)


def load_models(out: Path):
    """(B, A) of a model dir: LightGBM (fm_*.txt) or CatBoost (fm_*.cbm)"""
    if (out / 'fm_A.cbm').exists():
        return CbBooster(out / 'fm_B.cbm'), CbBooster(out / 'fm_A.cbm')
    import lightgbm as lgb

    return lgb.Booster(model_file=str(out / 'fm_B.txt')), lgb.Booster(model_file=str(out / 'fm_A.txt'))


class EnsembleA:
    """the mean of several A models' counterfactual increments (used through increment(), which calls ensemble_increment)"""

    def __init__(self, models: list):
        self.models = models


def model_inputs(X: np.ndarray, booster) -> tuple[np.ndarray, list[str]]:
    """the columns of X (FEATURES order) a trained booster was fitted on, in its order"""
    names = booster.feature_name()
    return X[:, [FEATURES.index(n) for n in names]], names


def increment(A, X: np.ndarray) -> np.ndarray:
    """adj = A(x) - A(x with the future unobserved), raw margins; X in FEATURES order (an EnsembleA averages its members)"""
    if isinstance(A, EnsembleA):
        return np.mean([increment(m, X) for m in A.models], axis=0)
    Xa, names = model_inputs(X, A)
    return A.predict(Xa, raw_score=True) - A.predict(counterfactual(Xa, names), raw_score=True)


def score(models, rows: pl.DataFrame, src: Source, fut_end, past_start) -> pl.DataFrame:
    """feed_id, item_id, adj (counterfactual future increment), b (present-only margin), covered (a later impression >= 30 min was
    readable), n_fut (readable later impressions), fut_obs_h"""
    B, A = models
    X = feature_frame(rows, src, fut_end, past_start)
    adj = increment(A, X)
    return pl.DataFrame(
        {
            'feed_id': rows['feed_id'],
            'item_id': rows['item_id'],
            'adj': adj,
            'b': B.predict(model_inputs(X, B)[0], raw_score=True),
            'covered': np.isfinite(X[:, FEATURES.index('next_lgap')]),
            'n_fut': X[:, [FEATURES.index(c) for c in COUNTS]].sum(1),
            'fut_obs_h': X[:, FEATURES.index('fut_obs_h')],
        }
    )


def test_horizons(test_feed_ts: np.ndarray, test_end: int) -> dict[str, np.ndarray]:
    """readable future of the test feeds (seconds): all / Public (ts <= PUBLIC_TS) / Private"""
    ts = np.sort(np.asarray(test_feed_ts, np.int64))
    h = test_end - ts
    pub = ts <= PUBLIC_TS
    return {'test': h, 'public': h[pub], 'private': h[~pub]}


def score_splits(
    val_files: list[Path], test_files: list[Path], out: Path, seed: int = 12345, log=print, members=None
) -> dict:
    """fm_val_{full,test,public,private}.parquet and fm_test.parquet in `out`. Source = val + test impressions (a val row reads val and
    test after it, as the FM layer does; a test row reads test after it). Val horizon policies: full = everything up to the test
    end (capped at 4 d); test / public / private = per val feed a horizon drawn from the readable future of the test (Public / Private)
    feeds, seeded."""
    t0 = time.time()
    models = None if members else load_models(out)
    if members:
        ms = [load_models(Path(m)) for m in members]
        models = (ms[0][0], EnsembleA([m[1] for m in ms]))
        out.mkdir(parents=True, exist_ok=True)
        (out / 'members.json').write_text(json.dumps([str(m) for m in members]))
    vr, tr = read_split_rows(val_files), read_split_rows(test_files)
    src = make_source(pl.concat([vr, tr.select(vr.columns)]))
    test_end = int(tr['timestamp'].max())
    hz = test_horizons(tr.select('feed_id', 'timestamp').unique()['timestamp'].to_numpy(), test_end)
    log(
        f'fm-score: val {vr.height:,} / test {tr.height:,} rows; source days {src.days.tolist()}; test horizons: Public '
        f'{np.median(hz["public"]) / 3600:.0f} h median, Private {np.median(hz["private"]) / 3600:.0f} h ({time.time() - t0:.0f}s)'
    )
    info = {'seed': seed, 'test_end': test_end, 'policies': {}}
    vfeeds = vr.select('feed_id', 'timestamp').unique().sort('feed_id')
    for pol in ('full', 'test', 'public', 'private'):
        if pol == 'full':
            h = np.full(vfeeds.height, test_end, np.int64) - vfeeds['timestamp'].to_numpy()
        else:
            rng = np.random.default_rng([seed, ('test', 'public', 'private').index(pol)])
            h = rng.choice(hz[pol], vfeeds.height, replace=True)
        e = pl.DataFrame({'feed_id': vfeeds['feed_id'], 'fut_end': vfeeds['timestamp'].to_numpy() + h})
        r = vr.join(e, on='feed_id', how='left')
        s = score(models, r, src, r['fut_end'].to_numpy(), np.full(r.height, -(1 << 40), np.int64))
        s.write_parquet(out / f'fm_val_{pol}.parquet')
        info['policies'][pol] = {
            'covered': float(s['covered'].mean()),
            'adj_sd': float(s['adj'].std()),
            'fut_obs_h_mean': float(s['fut_obs_h'].mean()),
        }
        log(
            f'   val {pol:<8} later show readable {s["covered"].mean():.1%}, observed future {s["fut_obs_h"].mean():.0f} h, adj sd '
            f'{s["adj"].std():.3f} ({time.time() - t0:.0f}s)'
        )
    s = score(models, tr, src, np.full(tr.height, test_end, np.int64), np.full(tr.height, -(1 << 40), np.int64))
    s.write_parquet(out / 'fm_test.parquet')
    pub = (tr['timestamp'] <= PUBLIC_TS).to_numpy()
    info['test'] = {
        'covered': float(s['covered'].mean()),
        'covered_public': float(s['covered'].to_numpy()[pub].mean()),
        'covered_private': float(s['covered'].to_numpy()[~pub].mean()),
        'adj_sd': float(s['adj'].std()),
    }
    log(
        f'   test: later show readable {info["test"]["covered"]:.1%} (Public {info["test"]["covered_public"]:.1%}, Private '
        f'{info["test"]["covered_private"]:.1%}), adj sd {s["adj"].std():.3f} ({time.time() - t0:.0f}s)'
    )
    (out / 'fm_score.json').write_text(json.dumps(info, indent=1))
    return info


def build_worlds(
    train_files: list[Path],
    cache: Path,
    rate: int,
    worlds: tuple[int, ...],
    full_worlds: tuple[int, ...] = (),
    neg_keep: float = 0.08,
    seed: int = 0,
    log=print,
    hz: np.ndarray | None = None,
) -> None:
    """Feature matrices (FEATURES order) of training worlds (clicks + neg_keep of negatives) and full worlds (every row, for reports)
    -> cache/world_<w>.npz; a world already there with the same settings is kept. One world at a time (bounded memory)."""
    cache.mkdir(parents=True, exist_ok=True)
    data_end = int(pl.scan_parquet(train_files).select(pl.col('timestamp').max()).collect().item())
    t0 = time.time()
    for w in sorted(set(worlds) | set(full_worlds)):
        full = w in full_worlds
        meta = {
            'rate': rate,
            'world': w,
            'seed': seed,
            'neg_keep': None if full else neg_keep,
            'features': FEATURES,
            'data_end': data_end,
            'context': 'whole feed',
            **(
                {
                    'horizons': 'test',
                    'hz_sha': hashlib.sha256(np.sort(np.asarray(hz, np.int64)).tobytes()).hexdigest()[:16],
                }
                if hz is not None
                else {}
            ),
        }
        p = cache / f'world_{w}.npz'
        if p.exists():
            with np.load(p, allow_pickle=False) as z:
                if json.loads(str(z['meta'])) == meta:
                    continue
        rw = read_split_rows(train_files, pl.col('feed_id') % rate == w)
        X, y, fd, _ = world_features(rw, data_end, seed, w, None if full else neg_keep, hz)
        np.savez(p, X=X, y=y, feed=fd.astype(np.int64), meta=np.array(json.dumps(meta)))
        log(
            f'   world {w}{" (full)" if full else ""}: {rw.height:,} rows -> {len(y):,} (clicks {int(y.sum()):,}) ({time.time() - t0:.0f}s)'
        )
        del rw, X


def load_worlds(cache: Path, ws) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    parts = []
    for w in ws:
        with np.load(cache / f'world_{w}.npz', allow_pickle=False) as z:
            parts.append((z['X'], z['y'], z['feed']))
    return (
        np.concatenate([p[0] for p in parts]),
        np.concatenate([p[1] for p in parts]),
        np.concatenate([p[2] for p in parts]),
    )


def report_worlds(models, cache: Path, ws) -> dict:
    """within-feed metrics of models on full worlds (every row): NDCG of B, B + adj, and the covered share - per world and pooled"""
    from .metrics import per_feed_ndcg_fast

    B, A = models
    out, gains = {}, []
    for w in ws:
        X, y, fd = load_worlds(cache, [w])
        b = B.predict(model_inputs(X, B)[0], raw_score=True)
        adj = increment(A, X)
        nb, na = per_feed_ndcg_fast(fd, y, b)[1], per_feed_ndcg_fast(fd, y, b + adj)[1]
        gains.append(na - nb)
        out[str(w)] = {
            'ndcg_B': float(nb.mean()),
            'ndcg_B_adj': float(na.mean()),
            'covered': float(np.isfinite(X[:, FEATURES.index('next_lgap')]).mean()),
        }
    g = np.concatenate(gains) if gains else np.zeros(0)
    out['pooled_gain'] = float(g.mean()) if len(g) else float('nan')
    out['pooled_se'] = float(g.std() / np.sqrt(len(g))) if len(g) else float('nan')
    out['gain_per_feed'] = g
    return out


CB_PARAMS = {
    'loss_function': 'Logloss',
    'depth': 8,
    'learning_rate': 0.12,
    'l2_leaf_reg': 10.0,
    'border_count': 128,
    'bootstrap_type': 'Bernoulli',
    'subsample': 0.8,
    'random_seed': 0,
    'od_type': 'Iter',
    'od_wait': 100,
    'use_best_model': True,
    'thread_count': -1,
    'verbose': 250,
    'allow_writing_files': False,
}


def fit_models_cb(
    cache: Path,
    out: Path,
    features: list[str],
    worlds,
    valid_worlds,
    report: tuple[int, ...],
    params: dict | None = None,
    rounds: int = 3000,
    log=print,
) -> dict:
    """the same B / A pair as fit_models, learner CatBoost (symmetric trees; the category code is a plain numeric column - the same
    information the LightGBM pair gets as a categorical): A starts from B through the Pool baseline"""
    from catboost import CatBoostClassifier, Pool

    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    prm = {**CB_PARAMS, **(params or {}), 'iterations': rounds}
    ip = [FEATURES.index(c) for c in PRESENT]
    ia = [FEATURES.index(c) for c in features]
    Xt, yt, _ = load_worlds(cache, worlds)
    Xv, yv, _ = load_worlds(cache, valid_worlds)
    log(
        f'fm-fit (catboost): {len(yt):,} training rows, valid {len(yv):,}, {len(features)} features ({time.time() - t0:.0f}s)'
    )
    B = CatBoostClassifier(**prm)
    B.fit(Pool(Xt[:, ip], yt, feature_names=PRESENT), eval_set=Pool(Xv[:, ip], yv, feature_names=PRESENT))
    mt = B.predict(Xt[:, ip], prediction_type='RawFormulaVal')
    mv = B.predict(Xv[:, ip], prediction_type='RawFormulaVal')
    log(
        f'fm-fit (catboost): B {B.get_best_iteration()} rounds, valid logloss {B.get_best_score()["validation"]["Logloss"]:.5f} '
        f'({time.time() - t0:.0f}s)'
    )
    Xa = Xt[:, ia]
    del Xt
    A = CatBoostClassifier(**prm)
    A.fit(
        Pool(Xa, yt, feature_names=features, baseline=mt),
        eval_set=Pool(Xv[:, ia], yv, feature_names=features, baseline=mv),
    )
    log(
        f'fm-fit (catboost): A {A.get_best_iteration()} rounds, valid logloss {A.get_best_score()["validation"]["Logloss"]:.5f} '
        f'({time.time() - t0:.0f}s)'
    )
    del Xa
    B.save_model(str(out / 'fm_B.cbm'))
    A.save_model(str(out / 'fm_A.cbm'))
    rep = report_worlds(load_models(out), cache, report)
    g = rep.pop('gain_per_feed')
    np.save(out / 'report_gain_per_feed.npy', g)
    info = {
        'learner': 'catboost',
        'features': features,
        'worlds': list(worlds),
        'valid_worlds': list(valid_worlds),
        'report_worlds': list(report),
        'params': {k: v for k, v in prm.items()},
        'rows_train': int(len(yt)),
        'B_rounds': B.get_best_iteration(),
        'A_rounds': A.get_best_iteration(),
        'valid_logloss_B': B.get_best_score()['validation']['Logloss'],
        'valid_logloss_A': A.get_best_score()['validation']['Logloss'],
        'report': rep,
        'importance_A': dict(zip(features, np.round(A.get_feature_importance(), 2).tolist())),
        'sha256': {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in ('fm_B.cbm', 'fm_A.cbm')},
    }
    (out / 'fm.json').write_text(json.dumps(info, indent=1))
    log(
        f'fm-fit (catboost): report worlds {list(report)}: B + adj - B pooled {rep["pooled_gain"]:+.5f} ± {rep["pooled_se"]:.5f} '
        f'({time.time() - t0:.0f}s)'
    )
    return info


def fit_models(
    cache: Path,
    out: Path,
    features: list[str],
    worlds,
    valid_worlds,
    report: tuple[int, ...],
    params: dict | None = None,
    rounds: int = 4000,
    log=print,
) -> dict:
    """B (PRESENT) and A (features, from B) on cached worlds; early stopping on the valid worlds; report on full worlds"""
    import lightgbm as lgb

    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    prm = {**PARAMS, **(params or {})}
    ip = [FEATURES.index(c) for c in PRESENT]
    ia = [FEATURES.index(c) for c in features]
    Xt, yt, _ = load_worlds(cache, worlds)
    Xv, yv, _ = load_worlds(cache, valid_worlds)
    log(
        f'fm-fit: {len(yt):,} training rows ({int(yt.sum()):,} clicks) in {len(worlds)} worlds, valid {len(yv):,}, {len(features)} features '
        f'({time.time() - t0:.0f}s)'
    )
    cb = [lgb.early_stopping(100, verbose=False), lgb.log_evaluation(500)]
    cp = [PRESENT.index('cat')]
    dB = lgb.Dataset(Xt[:, ip], yt, feature_name=PRESENT, categorical_feature=cp)
    B = lgb.train(
        prm, dB, rounds, valid_sets=[lgb.Dataset(Xv[:, ip], yv, reference=dB, categorical_feature=cp)], callbacks=cb
    )
    mt, mv = B.predict(Xt[:, ip], raw_score=True), B.predict(Xv[:, ip], raw_score=True)
    del dB
    log(
        f'fm-fit: B {B.best_iteration} rounds, valid logloss {B.best_score["valid_0"]["binary_logloss"]:.5f} ({time.time() - t0:.0f}s)'
    )
    ca = [features.index('cat')]
    Xa = Xt[:, ia]
    del Xt
    dA = lgb.Dataset(Xa, yt, feature_name=features, categorical_feature=ca, init_score=mt)
    A = lgb.train(
        prm,
        dA,
        rounds,
        valid_sets=[lgb.Dataset(Xv[:, ia], yv, reference=dA, categorical_feature=ca, init_score=mv)],
        callbacks=cb,
    )
    log(
        f'fm-fit: A {A.best_iteration} rounds, valid logloss {A.best_score["valid_0"]["binary_logloss"]:.5f} ({time.time() - t0:.0f}s)'
    )
    del dA, Xa
    B.save_model(str(out / 'fm_B.txt'), num_iteration=B.best_iteration)
    A.save_model(str(out / 'fm_A.txt'), num_iteration=A.best_iteration)
    models = load_models(out)
    rep = report_worlds(models, cache, report)
    g = rep.pop('gain_per_feed')
    np.save(out / 'report_gain_per_feed.npy', g)
    imp = dict(zip(features, A.feature_importance('gain').round(1).tolist()))
    info = {
        'features': features,
        'worlds': list(worlds),
        'valid_worlds': list(valid_worlds),
        'report_worlds': list(report),
        'params': prm,
        'rows_train': int(len(yt)),
        'B_rounds': B.best_iteration,
        'A_rounds': A.best_iteration,
        'valid_logloss_B': B.best_score['valid_0']['binary_logloss'],
        'valid_logloss_A': A.best_score['valid_0']['binary_logloss'],
        'report': rep,
        'gain_importance_A': imp,
        'sha256': {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in ('fm_B.txt', 'fm_A.txt')},
    }
    (out / 'fm.json').write_text(json.dumps(info, indent=1))
    log(
        f'fm-fit: report worlds {list(report)}: B + adj - B pooled {rep["pooled_gain"]:+.5f} ± {rep["pooled_se"]:.5f} '
        f'({time.time() - t0:.0f}s)'
    )
    return info


FX_FOLDS = 3
FX_PAST = (2 * DAY, 4 * DAY)


def fx_input_frame(rows: pl.DataFrame, src: Source, fut_end, past_start, A) -> pl.DataFrame:
    X = feature_frame(rows, src, fut_end, past_start)
    return pl.DataFrame(
        {
            'feed_id': rows['feed_id'],
            'item_id': rows['item_id'],
            'adj': increment(A, X).astype(np.float32),
            'cov': np.isfinite(X[:, FEATURES.index('next_lgap')]).astype(np.float32),
            'obs': X[:, FEATURES.index('fut_obs_h')].astype(np.float32),
        }
    )


def store_keys(store_npz: Path, out: Path) -> int:
    """(feed_id, item_id) of every row of a feed store -> parquet (the rows the train block must cover)"""
    with np.load(store_npz) as z:
        fid, off, it = z['feed_id'].astype(np.int64), z['offsets'].astype(np.int64), z['item_id'].astype(np.int64)
    pl.DataFrame({'feed_id': np.repeat(fid, np.diff(off)), 'item_id': it}).write_parquet(out)
    return len(it)


def fx_unique_keys(d: pl.DataFrame) -> pl.DataFrame:
    """One row per (feed_id, item_id): a train feed may list a candidate twice with different features (E41, feed 1233995), the model
    then scores the copies differently and the store matches rows by key - the copies get their mean (order kept)."""
    if not d.select(pl.struct('feed_id', 'item_id').is_duplicated().any()).item():
        return d
    return d.group_by('feed_id', 'item_id', maintain_order=True).agg(pl.all().mean().cast(pl.Float32))


def _fx_world(args) -> tuple[int, int, float]:
    import os

    os.environ.setdefault('OMP_NUM_THREADS', '2')
    files, w, rate, model_dir, hz, seed, keys_path, data_end, out = args
    t0 = time.time()
    rows = read_split_rows(files, pl.col('feed_id') % rate == w)
    src = make_source(rows)
    rng = np.random.default_rng([seed, w, 991])
    feeds = rows.select('feed_id', 'timestamp').unique().sort('feed_id')
    ft = feeds['timestamp'].to_numpy().astype(np.int64)
    h = rng.choice(np.asarray(hz, np.int64), feeds.height, replace=True)
    p = rng.uniform(FX_PAST[0], FX_PAST[1], feeds.height).astype(np.int64)
    hzf = pl.DataFrame({'feed_id': feeds['feed_id'], 'fut_end': np.minimum(ft + h, data_end), 'past_start': ft - p})
    r = rows.with_row_index('_r').join(hzf, on='feed_id', how='left').sort('_r').drop('_r')
    if keys_path is not None:
        keys = pl.scan_parquet(keys_path).filter(pl.col('feed_id') % rate == w).collect()
        r = r.join(keys, on=['feed_id', 'item_id'], how='semi')
    _, A = load_models(Path(model_dir))
    d = fx_unique_keys(fx_input_frame(r, src, r['fut_end'].to_numpy(), r['past_start'].to_numpy(), A))
    d.write_parquet(Path(out) / f'world_{w:02d}.parquet')
    return w, d.height, time.time() - t0


def fx_inputs(
    train_files: list[Path],
    val_files: list[Path],
    test_files: list[Path],
    model_dirs: list[Path],
    out: Path,
    keys_path: Path | None = None,
    rate: int = RATE,
    workers: int = 4,
    seed: int = 0,
    log=print,
) -> dict:
    """Extra-block sources for stage FX: out/train/world_XX.parquet (every world, rows of the store when keys_path is given),
    out/val/fm.parquet, out/test/fm.parquet; columns feed_id, item_id, adj, cov, obs. model_dirs[k] = the FM model of fold k (fitted on
    worlds with w % 3 != k)."""
    import multiprocessing as mp

    if len(model_dirs) != FX_FOLDS:
        raise ValueError(f'need {FX_FOLDS} fold models, got {len(model_dirs)}')
    t0 = time.time()
    for s in ('train', 'val', 'test'):
        (out / s).mkdir(parents=True, exist_ok=True)
    tr = read_split_rows(test_files)
    test_end = int(tr['timestamp'].max())
    hz = test_horizons(tr.select('feed_id', 'timestamp').unique()['timestamp'].to_numpy(), test_end)
    data_end = int(pl.scan_parquet(train_files).select(pl.col('timestamp').max()).collect().item())
    jobs = [
        (train_files, w, rate, str(model_dirs[w % FX_FOLDS]), hz['test'], seed, keys_path, data_end, str(out / 'train'))
        for w in range(rate)
        if not (out / 'train' / f'world_{w:02d}.parquet').exists()
    ]
    info = {'rate': rate, 'folds': FX_FOLDS, 'models': [str(m) for m in model_dirs], 'worlds': {}}
    with mp.get_context('spawn').Pool(workers) as pool:
        for w, n, sec in pool.imap_unordered(_fx_world, jobs):
            info['worlds'][w] = n
            log(f'   fx train world {w}: {n:,} rows ({sec:.0f}s; {time.time() - t0:.0f}s)')

    vr = read_split_rows(val_files)
    src = make_source(pl.concat([vr, tr.select(vr.columns)]))
    vfeeds = vr.select('feed_id', 'timestamp').unique().sort('feed_id')
    hv = np.random.default_rng([12345, 0]).choice(hz['test'], vfeeds.height, replace=True)
    vend = pl.DataFrame({'feed_id': vfeeds['feed_id'], 'fut_end': vfeeds['timestamp'].to_numpy() + hv})
    vr = vr.with_row_index('_r').join(vend, on='feed_id', how='left').sort('_r').drop('_r')
    tr = tr.with_columns(pl.lit(test_end, pl.Int64).alias('fut_end'))
    models = [load_models(Path(m))[1] for m in model_dirs]
    for name, rows in (('val', vr), ('test', tr)):
        parts = []
        for k in range(FX_FOLDS):
            r = rows.filter(pl.col('feed_id') % FX_FOLDS == k)
            parts.append(
                fx_input_frame(r, src, r['fut_end'].to_numpy(), np.full(r.height, -(1 << 40), np.int64), models[k])
            )
        d = pl.concat(parts)
        d.write_parquet(out / name / 'fm.parquet')
        info[name] = {'rows': d.height, 'covered': float(d['cov'].mean()), 'adj_sd': float(d['adj'].std())}
        log(
            f'   fx {name}: {d.height:,} rows, later show readable {d["cov"].mean():.1%}, adj sd {d["adj"].std():.3f} '
            f'({time.time() - t0:.0f}s)'
        )
    tr_cov = (
        pl.scan_parquet(sorted((out / 'train').glob('*.parquet')))
        .select(pl.col('cov').mean(), pl.col('adj').std(), pl.len())
        .collect()
    )
    info['train'] = {'rows': int(tr_cov[0, 2]), 'covered': float(tr_cov[0, 0]), 'adj_sd': float(tr_cov[0, 1])}
    log(
        f'   fx train: {info["train"]["rows"]:,} rows, later show readable {info["train"]["covered"]:.1%}, adj sd '
        f'{info["train"]["adj_sd"]:.3f}'
    )
    (out / 'fx.json').write_text(json.dumps(info, indent=1))
    return info
