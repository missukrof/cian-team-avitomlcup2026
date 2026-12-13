from __future__ import annotations

import resource
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from .covis import snapshots, target_parts, train_meta

COLUMNS_FULL = ('n50', 'n100', 'n256', 'rn256', 'l256', 'ld256')
PAIR_COUNTS_FULL = ('call', 'c100', 'c50', 'dsum')
HALF = 32.0
FORMS_FULL = ('w1', 'w2', 'w3', 'w4', 'w5')
_DECAY = -float(np.log(2.0)) / HALF


def _empty_totals() -> pl.DataFrame:
    return pl.DataFrame(
        schema={'a': pl.Int64, 'b': pl.Int64, 'call': pl.Int32, 'c100': pl.Int32, 'c50': pl.Int32, 'dsum': pl.Float64}
    )


def _sum_totals(parts: list[pl.DataFrame]) -> pl.DataFrame:
    return pl.concat(parts).group_by('a', 'b').agg(pl.col('call', 'c100', 'c50').sum(), pl.col('dsum').sum())


def pair_totals(
    a_items: pl.DataFrame, b_items: pl.DataFrame, keep: pl.DataFrame, train_files: list[Path], step: int = 32
) -> pl.DataFrame:
    """(a, b, call, c100, c50, dsum) over the snapshots `keep` (feed_id) for a in a_items and b in b_items (both: item_id), every two
    events of one snapshot at any distance. Read in chunks of `step` train files."""
    if step < 1:
        raise ValueError('step must be >= 1')
    ab = pl.concat([a_items.select('item_id'), b_items.select('item_id')]).unique()
    total, pend = _empty_totals(), []
    for k in range(0, len(train_files), step):
        h = (
            pl.scan_parquet([str(f) for f in train_files[k : k + step]])
            .select(pl.col('feed_id').cast(pl.Int64), pl.col('history__item_id').alias('item_id'))
            .join(keep.lazy().select('feed_id'), on='feed_id', how='semi')
            .with_columns(pl.int_ranges(0, pl.col('item_id').list.len(), dtype=pl.Int32).alias('pos'))
            .explode('item_id', 'pos')
            .drop_nulls('item_id')
            .with_columns(pl.col('item_id').cast(pl.Int64))
            .join(ab.lazy(), on='item_id', how='semi')
            .collect()
        )
        hb = h.join(b_items, on='item_id', how='semi').select('feed_id', 'pos', pl.col('item_id').alias('b'))
        ha = h.join(a_items, on='item_id', how='semi').select(
            'feed_id', pl.col('pos').alias('pa'), pl.col('item_id').alias('a')
        )
        del h
        if hb.height == 0 or ha.height == 0:
            continue
        d = (pl.col('pa') - pl.col('pos')).abs()
        agg = (
            hb.join(ha, on='feed_id', how='inner')
            .filter(pl.col('a') != pl.col('b'))
            .group_by('a', 'b')
            .agg(
                pl.len().cast(pl.Int32).alias('call'),
                (d <= 100).sum().cast(pl.Int32).alias('c100'),
                (d <= 50).sum().cast(pl.Int32).alias('c50'),
                (d * _DECAY).exp().sum().alias('dsum'),
            )
        )
        del hb, ha
        pend.append(agg)
        if len(pend) >= 4:
            total, pend = _sum_totals([total, *pend]), []
    return _sum_totals([total, *pend]) if pend else total


def row_features(cand: pl.DataFrame, hist: pl.DataFrame, total: pl.DataFrame) -> pl.DataFrame:
    """(feed_id, b, COLUMNS_FULL) for the rows of `cand` (feed_id, b) that have a link: cand x the feed's distinct history items
    (hist: feed_id, a, r32) x the pair table (a, b, counts). Rows without a link are absent."""
    return (
        cand.join(hist.select('feed_id', 'a', 'r32'), on='feed_id', how='inner')
        .join(total, on=['a', 'b'], how='inner')
        .group_by('feed_id', 'b')
        .agg(
            (pl.col('c50') > 0).sum().alias('n50'),
            (pl.col('c100') > 0).sum().alias('n100'),
            pl.len().alias('n256'),
            pl.col('r32').sum().alias('rn256'),
            pl.col('call').log1p().sum().alias('l256'),
            pl.col('dsum').log1p().sum().alias('ld256'),
        )
    )


def _rss_gb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**30 if sys.platform == 'darwin' else r / 2**20


def build_full(
    parts: dict, keep: pl.DataFrame, train_files: list[Path], passes: int = 16, step: int = 32, log=print
) -> pl.DataFrame:
    """Features of one target group (parts = covis.target_parts(...): hist, cand, A, B; keep = its snapshots): (feed_id, item_id,
    COLUMNS_FULL) for every row of parts["cand"], 0 where nothing links. The result does not depend on `passes` or `step`."""
    if passes < 1:
        raise ValueError('passes must be >= 1')
    t0 = time.time()
    cand = parts['cand'].rename({'item_id': 'b'})
    done = []
    for p in range(passes):
        bp = parts['B'].filter(pl.col('item_id') % passes == p)
        total = pair_totals(parts['A'], bp, keep, train_files, step)
        cp = cand.join(bp.rename({'item_id': 'b'}), on='b', how='semi')
        if total.height and cp.height:
            done.append(row_features(cp, parts['hist'], total))
        log(
            f'  cvf pass {p + 1}/{passes}: {total.height:,} distinct pairs, {cp.height:,} rows  ({time.time() - t0:.0f}s, peak RSS {_rss_gb():.1f} GB)'
        )
        del total, cp, bp
    out = parts['cand']
    if done:
        out = out.join(pl.concat(done).rename({'b': 'item_id'}), on=['feed_id', 'item_id'], how='left')
    else:
        out = out.with_columns(*[pl.lit(None, dtype=pl.Float32).alias(c) for c in COLUMNS_FULL])
    return out.with_columns(pl.col(list(COLUMNS_FULL)).cast(pl.Float32).fill_null(0.0)).select(
        'feed_id', 'item_id', *COLUMNS_FULL
    )


def build_split_full(
    split_files: list[Path],
    train_files: list[Path],
    passes: int = 16,
    step: int = 32,
    cutoff_day: int | None = None,
    log=print,
) -> pl.DataFrame:
    """val / test: the matrix of covis.build_split (every train person's latest snapshot with day <= the last train day, or
    cutoff_day; the persons of the split excluded), the whole-history pair counts."""
    imp = (
        pl.scan_parquet([str(f) for f in split_files])
        .select('feed_id', 'user_id', 'item_id', 'history__item_id', 'history__event_type')
        .collect()
    )
    meta = train_meta(train_files)
    last = int(meta['day'].max())
    cut = last if cutoff_day is None else int(cutoff_day)
    if cut > last:
        raise ValueError(f'cutoff day {cut} is after the last train day {last}')
    keep = snapshots(meta, cut, imp['user_id'].cast(pl.Int64).to_numpy())
    parts = target_parts(imp)
    log(
        f'cvf: {imp.height:,} feeds, {parts["cand"].height:,} rows, |A| {parts["A"].height:,}, |B| {parts["B"].height:,}; matrix of '
        f'{keep.height:,} train snapshots (cutoff day {cut}, persons of the split excluded); {passes} passes'
    )
    del imp, meta
    return build_full(parts, keep, train_files, passes, step, log)


def design_full(values: dict[str, np.ndarray] | pl.DataFrame, form: str) -> np.ndarray:
    """X [N, K]: the columns a whole-history form ADDS to a co-engagement layer (covis.design v0 / v10 stay as they are).
    w1 = [1(n256 > 0), log1p n256]                       the hard whole-history window (how +-50 was added to +-20 in v10)
    w2 = w1 + [log1p n100]                               + the band in between
    w3 = w1 + [log1p rn256, l256 / max(n256, 1)]         + recency and mean strength (the forms v10 uses for the window 20)
    w4 = [log1p ld256]                                   the soft window alone
    w5 = w3 + [log1p n100, log1p ld256]                  everything"""
    if form not in FORMS_FULL:
        raise ValueError(f'form must be one of {FORMS_FULL}')
    v = {c: np.asarray(values[c], dtype=np.float64) for c in COLUMNS_FULL}
    if not all(np.isfinite(x).all() and (x >= 0).all() for x in v.values()):
        raise ValueError('the whole-history columns must be finite and non-negative')
    lg = np.log1p
    w1 = [(v['n256'] > 0) * 1.0, lg(v['n256'])]
    w3 = w1 + [lg(v['rn256']), v['l256'] / np.maximum(v['n256'], 1.0)]
    cols = {
        'w1': w1,
        'w2': w1 + [lg(v['n100'])],
        'w3': w3,
        'w4': [lg(v['ld256'])],
        'w5': w3 + [lg(v['n100']), lg(v['ld256'])],
    }[form]
    return np.stack(cols, 1)


__all__ = [
    'COLUMNS_FULL',
    'FORMS_FULL',
    'HALF',
    'PAIR_COUNTS_FULL',
    'build_full',
    'build_split_full',
    'design_full',
    'pair_totals',
    'row_features',
]
