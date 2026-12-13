from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import polars as pl

from ..data import msk_day

COLUMNS = ('n50', 'n20', 'n5', 'n20t', 'n20f', 'n20o1', 'rn20', 'rn8', 'l20')
FORMS = ('v0', 'v10')
WINDOW = 50


def train_meta(train_files: list[Path]) -> pl.DataFrame:
    who = pl.when(pl.col('user_id') == 0).then(-pl.col('feed_id')).otherwise(pl.col('user_id'))
    return (
        pl.scan_parquet([str(f) for f in train_files])
        .select(
            pl.col('feed_id').cast(pl.Int64),
            pl.col('user_id').cast(pl.Int64),
            'timestamp',
            msk_day(pl.col('timestamp')).alias('day'),
        )
        .collect()
        .with_columns(who.alias('who'))
    )


def snapshots(
    meta: pl.DataFrame,
    cutoff_day: int,
    exclude_persons: pl.Series | np.ndarray | None = None,
    exclude_feeds: pl.Series | np.ndarray | None = None,
) -> pl.DataFrame:
    m = meta.filter(pl.col('day') <= cutoff_day)
    if exclude_persons is not None and len(exclude_persons):
        ex = (
            pl.DataFrame({'user_id': np.asarray(exclude_persons, dtype=np.int64)})
            .filter(pl.col('user_id') != 0)
            .unique()
        )
        m = m.join(ex, on='user_id', how='anti')
    if exclude_feeds is not None and len(exclude_feeds):
        m = m.filter(~pl.col('feed_id').is_in(pl.Series(np.asarray(exclude_feeds, dtype=np.int64))))
    return m.sort('timestamp', 'feed_id').group_by('who').agg(pl.col('feed_id').last(), pl.col('day').last())


def target_parts(imp: pl.DataFrame, cand: pl.DataFrame | None = None) -> dict:
    hist = (
        imp.select(
            pl.col('feed_id').cast(pl.Int64),
            pl.col('history__item_id').alias('a'),
            pl.col('history__event_type').alias('t'),
        )
        .with_columns(pl.int_ranges(0, pl.col('a').list.len()).alias('i'))
        .explode('a', 't', 'i')
        .drop_nulls('a')
        .with_columns(pl.col('a').cast(pl.Int64))
        .sort('i')
        .group_by('feed_id', 'a')
        .agg(pl.col('i').first(), pl.col('t').first())
        .with_columns(
            (0.5 ** (pl.col('i') / 32.0)).alias('r32'),
            (0.5 ** (pl.col('i') / 8.0)).alias('r8'),
            (pl.col('t') == 1).alias('own1'),
        )
        .select('feed_id', 'a', 'r32', 'r8', 'own1')
    )
    if cand is None:
        cand = imp.select(pl.col('feed_id').cast(pl.Int64), 'item_id').explode('item_id')
    cand = cand.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64)).unique()
    return {
        'hist': hist,
        'cand': cand,
        'A': hist.select(pl.col('a').alias('item_id')).unique(),
        'B': cand.select('item_id').unique(),
    }


def build_groups(
    groups: list[dict], train_files: list[Path], window: int = WINDOW, passes: int = 4, step: int = 32, log=print
) -> list[pl.DataFrame]:
    t0 = time.time()
    parts: list[list[pl.DataFrame]] = [[] for _ in groups]
    for p, bps, totals in _pass_totals(groups, train_files, window, passes, step):
        for gi, g in enumerate(groups):
            total = totals[gi] if totals[gi] is not None else _empty_totals()
            cp = g['cand'].rename({'item_id': 'b'}).join(bps[gi].rename({'item_id': 'b'}), on='b', how='semi')
            on20 = pl.col('c20') > 0
            parts[gi].append(
                cp.join(total, on='b', how='inner')
                .join(g['hist'], on=['feed_id', 'a'], how='inner')
                .group_by('feed_id', 'b')
                .agg(
                    pl.len().alias('n50'),
                    on20.sum().alias('n20'),
                    (pl.col('c5') > 0).sum().alias('n5'),
                    (pl.col('c20t') > 0).sum().alias('n20t'),
                    (pl.col('c20f') > 0).sum().alias('n20f'),
                    (on20 & pl.col('own1')).sum().alias('n20o1'),
                    (pl.col('r32') * on20).sum().alias('rn20'),
                    (pl.col('r8') * on20).sum().alias('rn8'),
                    pl.col('c20').log1p().sum().alias('l20'),
                )
            )
        log(
            f'  cv pass {p + 1}/{passes}: pairs {", ".join(f"{0 if t is None else t.height:,}" for t in totals)}  ({time.time() - t0:.0f}s)'
        )
        del totals, bps
    out = []
    for gi, g in enumerate(groups):
        sc = pl.concat(parts[gi]).rename({'b': 'item_id'}) if parts[gi] else None
        f = g['cand']
        f = (
            f.join(sc, on=['feed_id', 'item_id'], how='left')
            if sc is not None
            else f.with_columns(*[pl.lit(None).alias(c) for c in COLUMNS])
        )
        out.append(
            f.with_columns(pl.col(list(COLUMNS)).cast(pl.Float32).fill_null(0.0)).select('feed_id', 'item_id', *COLUMNS)
        )
    return out


PAIR_COUNTS = ('c50', 'c20', 'c5', 'c20t', 'c20f')


def _empty_totals() -> pl.DataFrame:
    return pl.DataFrame(schema={'a': pl.Int64, 'b': pl.Int64, **{c: pl.Int32 for c in PAIR_COUNTS}})


def _pass_totals(groups: list[dict], train_files: list[Path], window: int, passes: int, step: int):
    keep_all = pl.concat([g['keep'].select('feed_id') for g in groups]).unique()
    ab_all = pl.concat([pl.concat([g['A'], g['B']]) for g in groups]).unique()
    for p in range(passes):
        totals: list[pl.DataFrame | None] = [None] * len(groups)
        bps = [g['B'].filter(pl.col('item_id') % passes == p) for g in groups]
        for k in range(0, len(train_files), step):
            h_all = (
                pl.scan_parquet([str(f) for f in train_files[k : k + step]])
                .select(
                    pl.col('feed_id').cast(pl.Int64),
                    pl.col('history__item_id').alias('item_id'),
                    pl.col('history__event_type').alias('t'),
                )
                .join(keep_all.lazy(), on='feed_id', how='semi')
                .with_columns(pl.int_ranges(0, pl.col('item_id').list.len(), dtype=pl.Int32).alias('pos'))
                .explode('item_id', 't', 'pos')
                .with_columns(pl.col('item_id').cast(pl.Int64))
                .join(ab_all.lazy(), on='item_id', how='semi')
                .collect()
            )
            for gi, g in enumerate(groups):
                h = h_all.join(g['keep'].select('feed_id'), on='feed_id', how='semi')
                hb = h.join(bps[gi], on='item_id', how='semi').select(
                    'feed_id', 'pos', pl.col('item_id').alias('b'), (pl.col('t') == 1).alias('tb')
                )
                ha = h.join(g['A'], on='item_id', how='semi').select(
                    'feed_id', pl.col('pos').alias('pa'), pl.col('item_id').alias('a'), (pl.col('t') == 1).alias('ta')
                )
                x = (
                    hb.with_columns(pl.int_ranges(-window, window + 1, dtype=pl.Int32).alias('d'))
                    .explode('d')
                    .filter(pl.col('d') != 0)
                    .with_columns((pl.col('pos') + pl.col('d')).alias('pa'))
                )
                pr = x.join(ha, on=['feed_id', 'pa'], how='inner').filter(pl.col('a') != pl.col('b'))
                ad = pl.col('d').abs()
                agg = pr.group_by('a', 'b').agg(
                    pl.len().cast(pl.Int32).alias('c50'),
                    (ad <= 20).sum().cast(pl.Int32).alias('c20'),
                    (ad <= 5).sum().cast(pl.Int32).alias('c5'),
                    ((ad <= 20) & pl.col('ta') & pl.col('tb')).sum().cast(pl.Int32).alias('c20t'),
                    ((pl.col('d') > 0) & (pl.col('d') <= 20)).sum().cast(pl.Int32).alias('c20f'),
                )
                del h, hb, ha, x, pr
                totals[gi] = (
                    agg
                    if totals[gi] is None
                    else pl.concat([totals[gi], agg]).group_by('a', 'b').agg(pl.col(*PAIR_COUNTS).sum())
                )
            del h_all
        yield p, bps, totals
        del totals, bps


def hist_window(imp: pl.DataFrame, max_len: int) -> pl.DataFrame:
    if max_len < 1:
        raise ValueError('max_len must be >= 1')
    emb = 'history__item_id__embedding_idx'
    if emb in imp.columns:
        bad = imp.filter(
            pl.col('history__item_id').list.len().fill_null(0) != pl.col(emb).list.len().fill_null(0)
        ).height
        if bad:
            raise ValueError(
                f'{bad} feeds have history id and embedding lists of different lengths: columns would not match the store'
            )
    return (
        imp.select(pl.col('feed_id').cast(pl.Int64), pl.col('history__item_id').list.head(max_len).alias('a'))
        .with_columns(pl.int_ranges(0, pl.col('a').list.len(), dtype=pl.Int32).alias('j'))
        .explode('a', 'j')
        .drop_nulls('a')
        .select('feed_id', pl.col('a').cast(pl.Int64), (max_len - 1 - pl.col('j')).cast(pl.Int16).alias('col'))
    )


PAIR_SCHEMA = {
    'feed_id': pl.Int64,
    'item_id': pl.Int64,
    'col': pl.Int16,
    'c50': pl.Int32,
    'c20': pl.Int32,
    'c5': pl.Int32,
    'c20f': pl.Int32,
}


def build_pairs(
    groups: list[dict], train_files: list[Path], window: int = WINDOW, passes: int = 4, step: int = 32, log=print
) -> list[pl.DataFrame]:
    if any('win' not in g for g in groups):
        raise ValueError("every group needs its history window 'win' (hist_window)")
    t0 = time.time()
    parts: list[list[pl.DataFrame]] = [[] for _ in groups]
    for p, bps, totals in _pass_totals(groups, train_files, window, passes, step):
        for gi, g in enumerate(groups):
            if totals[gi] is None or totals[gi].height == 0:
                continue
            cp = g['cand'].rename({'item_id': 'b'}).join(bps[gi].rename({'item_id': 'b'}), on='b', how='semi')
            parts[gi].append(
                cp.join(totals[gi], on='b', how='inner')
                .join(g['win'], on=['feed_id', 'a'], how='inner')
                .select('feed_id', pl.col('b').alias('item_id'), 'col', 'c50', 'c20', 'c5', 'c20f')
            )
        log(
            f'  cvb pass {p + 1}/{passes}: linked (row, event) pairs so far {", ".join(f"{sum(x.height for x in pp):,}" for pp in parts)}  '
            f'({time.time() - t0:.0f}s)'
        )
        del totals, bps
    return [pl.concat(pp).cast(PAIR_SCHEMA) if pp else pl.DataFrame(schema=PAIR_SCHEMA) for pp in parts]


def _split_group(
    split_files: list[Path], train_files: list[Path], cutoff_day: int | None, log, window_len: int | None = None
) -> dict:
    cols = ['feed_id', 'user_id', 'item_id', 'history__item_id', 'history__event_type'] + (
        ['history__item_id__embedding_idx'] if window_len else []
    )
    imp = pl.scan_parquet([str(f) for f in split_files]).select(*cols).collect()
    meta = train_meta(train_files)
    last = int(meta['day'].max())
    cut = last if cutoff_day is None else int(cutoff_day)
    if cut > last:
        raise ValueError(f'cutoff day {cut} is after the last train day {last}')
    keep = snapshots(meta, cut, imp['user_id'].cast(pl.Int64).to_numpy())
    log(
        f'cv: {imp.height:,} feeds, matrix of {keep.height:,} train snapshots (cutoff day {cut}{"" if cutoff_day is None else f" of {last}"}, '
        f'persons of the split excluded)'
    )
    g = {**target_parts(imp), 'keep': keep}
    if window_len:
        g['win'] = hist_window(imp, window_len)
    return g


def _train_groups(
    store_keys: pl.DataFrame, train_files: list[Path], days: list[int], lag: int, log, window_len: int | None = None
) -> tuple[list[dict], list[int]]:
    if lag < 1:
        raise ValueError('lag must be >= 1 day: a snapshot of the same day may follow the feed (no event timestamps)')
    meta = train_meta(train_files)
    feeds = (
        store_keys.select('feed_id').unique().join(meta.select('feed_id', 'user_id', 'day'), on='feed_id', how='left')
    )
    if feeds['day'].null_count():
        raise ValueError('store feeds missing from the train files')
    cols = ['feed_id', 'history__item_id', 'history__event_type'] + (
        ['history__item_id__embedding_idx'] if window_len else []
    )
    groups, names = [], []
    for d in days:
        tf = feeds.filter(pl.col('day') == d)
        if tf.height == 0:
            log(f'cv train: day {d} has no store feeds - skipped')
            continue
        keep = snapshots(meta, d - lag, tf['user_id'].to_numpy(), tf['feed_id'].to_numpy())
        if keep.height == 0:
            log(f'cv train: day {d}, cutoff {d - lag}: empty matrix - the day stays missing')
            continue
        assert int(keep['day'].max()) <= d - lag
        imp = (
            pl.scan_parquet([str(f) for f in train_files])
            .with_columns(pl.col('feed_id').cast(pl.Int64))
            .filter(pl.col('feed_id').is_in(tf['feed_id']))
            .select(*cols)
            .collect()
        )
        cand = store_keys.join(tf.select('feed_id'), on='feed_id', how='semi')
        g = {**target_parts(imp, cand), 'keep': keep}
        if window_len:
            g['win'] = hist_window(imp, window_len)
        groups.append(g)
        names.append(d)
        log(
            f'cv train: day {d}: {tf.height:,} feeds, {cand.height:,} store rows, matrix of {keep.height:,} snapshots (day <= {d - lag}, '
            f'{tf.filter(pl.col("user_id") != 0)["user_id"].n_unique():,} persons of the day excluded)'
        )
        del imp
    return groups, names


def build_split(
    split_files: list[Path],
    train_files: list[Path],
    window: int = WINDOW,
    passes: int = 4,
    cutoff_day: int | None = None,
    log=print,
) -> pl.DataFrame:
    return build_groups(
        [_split_group(split_files, train_files, cutoff_day, log)], train_files, window, passes, log=log
    )[0]


def _window_items(g: dict) -> dict:
    return {**g, 'A': g['win'].select(pl.col('a').alias('item_id')).unique()}


def build_split_pairs(
    split_files: list[Path],
    train_files: list[Path],
    max_len: int,
    window: int = WINDOW,
    passes: int = 4,
    cutoff_day: int | None = None,
    log=print,
) -> pl.DataFrame:
    """val / test attention-bias pairs (build_pairs) with the matrix of build_split."""
    g = _window_items(_split_group(split_files, train_files, cutoff_day, log, window_len=max_len))
    return build_pairs([g], train_files, window, passes, log=log)[0]


def build_train_pairs(
    store_keys: pl.DataFrame,
    train_files: list[Path],
    days: list[int],
    lag: int,
    max_len: int,
    window: int = WINDOW,
    passes: int = 16,
    log=print,
) -> tuple[pl.DataFrame, list[int]]:
    groups, names = _train_groups(store_keys, train_files, days, lag, log, window_len=max_len)
    res = build_pairs([_window_items(g) for g in groups], train_files, window, passes, log=log) if groups else []
    pairs = pl.concat(res) if res else pl.DataFrame(schema=PAIR_SCHEMA)
    log(
        f'cvb train: {pairs.height:,} linked (row, event) pairs on {pairs.select("feed_id", "item_id").n_unique():,} store rows (days {names}, '
        f'lag {lag})'
    )
    return pairs, names


def build_train(
    store_keys: pl.DataFrame,
    train_files: list[Path],
    days: list[int],
    lag: int,
    window: int = WINDOW,
    passes: int = 16,
    log=print,
) -> pl.DataFrame:
    groups, names = _train_groups(store_keys, train_files, days, lag, log)
    res = build_groups(groups, train_files, window, passes, log=log) if groups else []
    done = (
        pl.concat(res)
        if res
        else pl.DataFrame(schema={'feed_id': pl.Int64, 'item_id': pl.Int64, **{c: pl.Float32 for c in COLUMNS}})
    )
    out = store_keys.unique().join(done, on=['feed_id', 'item_id'], how='left')
    log(f'cv train: {done.height:,} of {out.height:,} store rows have the block (days {names}, lag {lag})')
    return out.sort('feed_id')


def design(values: dict[str, np.ndarray] | pl.DataFrame, form: str) -> tuple[np.ndarray, np.ndarray]:
    if form not in FORMS:
        raise ValueError(f'form must be one of {FORMS}')
    v = {c: np.asarray(values[c], dtype=np.float64) for c in COLUMNS}
    ok = np.isfinite(v['n20'])
    for c in COLUMNS:
        if not np.array_equal(np.isfinite(v[c]), ok):
            raise ValueError(f'column {c} is missing on other rows than n20')
        v[c] = np.where(ok, v[c], 0.0)
    lg = np.log1p
    cols = [(v['n20'] > 0) * 1.0, lg(v['n20'])]
    if form == 'v10':
        cols += [
            (v['n50'] > 0) * 1.0,
            lg(v['n50']),
            lg(v['n5']),
            lg(v['rn20']),
            lg(v['rn8']),
            lg(v['n20t']),
            lg(v['n20f']),
            lg(v['n20o1']),
            v['l20'] / np.maximum(v['n20'], 1.0),
        ]
    return np.stack(cols, 1) * ok[:, None], ok


def fit_layer(
    offset: np.ndarray, X: np.ndarray, y: np.ndarray, offsets: np.ndarray, rows: np.ndarray, l2: float = 1e-3
) -> np.ndarray:
    from scipy.optimize import minimize

    starts = offsets[:-1]
    m = np.diff(offsets)
    feed_of_row = np.repeat(np.arange(len(m)), m)
    sel = np.asarray(rows, bool)
    fsel = np.zeros(len(m), bool)
    fsel[feed_of_row[sel]] = True
    if not np.array_equal(np.repeat(fsel, m), sel):
        raise ValueError('rows must cover whole feeds')
    o, Xr, yr = offset[sel].astype(np.float64), X[sel].astype(np.float64), y[sel].astype(np.float64)
    cnt = m[fsel]
    st = np.r_[0, np.cumsum(cnt)[:-1]]
    ny = np.repeat(np.add.reduceat(yr, st), cnt)
    ysum = yr.sum()
    if ysum <= 0:
        raise ValueError('no clicks on the fitting rows')
    del starts

    def fg(w):
        s = o + Xr @ w
        mx = np.repeat(np.maximum.reduceat(s, st), cnt)
        e = np.exp(s - mx)
        Z = np.repeat(np.add.reduceat(e, st), cnt)
        loss = -(yr * (s - mx - np.log(Z))).sum() / ysum + l2 * (w @ w)
        grad = -(yr @ Xr - (ny * e / Z) @ Xr) / ysum + 2 * l2 * w
        return loss, grad

    res = minimize(
        fg, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B', options=dict(maxiter=1000, gtol=1e-10, ftol=1e-14)
    )
    if not np.all(np.isfinite(res.x)):
        raise ValueError('layer fit diverged')
    return res.x


__all__ = [
    'COLUMNS',
    'FORMS',
    'PAIR_COUNTS',
    'PAIR_SCHEMA',
    'WINDOW',
    'build_groups',
    'build_pairs',
    'build_split',
    'build_split_pairs',
    'build_train',
    'build_train_pairs',
    'design',
    'fit_layer',
    'hist_window',
    'snapshots',
    'target_parts',
    'train_meta',
]
