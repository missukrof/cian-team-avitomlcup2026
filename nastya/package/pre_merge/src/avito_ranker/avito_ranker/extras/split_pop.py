from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import polars as pl

from ..data import msk_day, read_feeds

COLUMNS = ['sp_c', 'sp_c24', 'sp_h', 'sp_h1', 'sp_h24']
DAY = 86400
RAW = ['feed_id', 'timestamp', 'item_id', 'history__item_id', 'history__event_type']


def feed_partition(feed_id: pl.Expr, partitions: int) -> pl.Expr:
    return ((feed_id.cast(pl.UInt64) * 2654435761) % (2**32) % partitions).cast(pl.Int32)


def explode_feeds(feeds: pl.DataFrame, group: pl.Expr) -> tuple[pl.DataFrame, pl.DataFrame]:
    f = feeds.select(
        pl.col('feed_id').cast(pl.Int64),
        pl.col('timestamp').cast(pl.Int64).alias('ts'),
        'item_id',
        'history__item_id',
        'history__event_type',
        group.alias('grp'),
    )
    cand = (
        f.select('feed_id', 'ts', 'grp', pl.col('item_id').cast(pl.List(pl.Int64)))
        .explode('item_id')
        .drop_nulls('item_id')
    )
    hist = (
        f.select(
            'feed_id',
            'ts',
            'grp',
            pl.col('history__item_id').cast(pl.List(pl.Int64)).alias('item_id'),
            pl.col('history__event_type').alias('et'),
        )
        .explode(['item_id', 'et'])
        .drop_nulls('item_id')
        .group_by('feed_id', 'ts', 'grp', 'item_id')
        .agg((pl.col('et') == 1).any().alias('t1'))
    )
    return cand, hist


def _earlier(events: pl.DataFrame, queries: pl.DataFrame, shift: int = 0) -> pl.Series:
    q = queries.select(
        'grp', 'item_id', 'ts', pl.lit(0, pl.Int8).alias('ev'), pl.int_range(pl.len(), dtype=pl.Int64).alias('qi')
    )
    e = events.select(
        'grp',
        'item_id',
        (pl.col('ts') + shift).alias('ts'),
        pl.lit(1, pl.Int8).alias('ev'),
        pl.lit(None, pl.Int64).alias('qi'),
    )
    a = pl.concat([q, e]).sort(['grp', 'item_id', 'ts', 'ev'])
    a = a.with_columns(pl.col('ev').cast(pl.Int32).cum_sum().over(['grp', 'item_id']).alias('n'))
    r = a.filter(pl.col('ev') == 0).sort('qi')
    return r['n']


def causal_counts(cand: pl.DataFrame, hist: pl.DataFrame, queries: pl.DataFrame) -> pl.DataFrame:
    out = queries.select('feed_id', 'item_id')
    c = _earlier(cand, queries)
    c24 = c - _earlier(cand, queries, DAY)
    h = _earlier(hist, queries)
    h1 = _earlier(hist.filter(pl.col('t1')), queries)
    h24 = h - _earlier(hist, queries, DAY)
    return out.with_columns(sp_c=c, sp_c24=c24, sp_h=h, sp_h1=h1, sp_h24=h24).with_columns(
        pl.col(COLUMNS).cast(pl.Int32)
    )


def split_counts(files: list[Path]) -> pl.DataFrame:
    """Causal counts for every candidate of a whole split (val / test: the split is one group)."""
    feeds = read_feeds(files, RAW)
    cand, hist = explode_feeds(feeds, pl.lit(0, pl.Int32))
    return causal_counts(cand, hist, cand).sort('feed_id', 'item_id')


def whole_split_history(files: list[Path], type1: bool = True) -> pl.DataFrame:
    feeds = read_feeds(files, RAW)
    _, hist = explode_feeds(feeds, pl.lit(0, pl.Int32))
    if type1:
        hist = hist.filter(pl.col('t1'))
    return hist.group_by('item_id').agg(pl.len().cast(pl.Int32).alias('n_hist'))


def train_counts(
    files: list[Path],
    keep: pl.DataFrame | None,
    out_dir: Path,
    partitions: int = 31,
    window_days: int = 4,
    files_per_batch: int = 32,
    log=print,
) -> list[Path]:
    out_dir = Path(out_dir)
    shards = out_dir / 'shards'
    shards.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    day0 = min(
        int(pl.read_parquet(f, columns=['timestamp'])['timestamp'].min()) for f in files[:: max(1, len(files) // 16)]
    )
    day0 = int(msk_day(np.array([day0]))[0]) - 1
    grp = feed_partition(pl.col('feed_id'), partitions) * 1000 + (
        (msk_day(pl.col('timestamp')) - day0) // window_days
    ).cast(pl.Int32)
    for b in range(0, len(files), files_per_batch):
        feeds = read_feeds(files[b : b + files_per_batch], RAW)
        cand, hist = explode_feeds(feeds, grp)
        for p in range(partitions):
            sel = lambda d: d.filter((pl.col('grp') // 1000) == p)
            sel(cand).write_parquet(shards / f'c_{p:02d}_{b // files_per_batch:03d}.parquet')
            sel(hist).write_parquet(shards / f'h_{p:02d}_{b // files_per_batch:03d}.parquet')
        log(f'split-pop shards: files {min(b + files_per_batch, len(files))}/{len(files)} | {time.time() - t0:.0f}s')
        del feeds, cand, hist
    parts = []
    if keep is not None:
        keep = keep.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64))
    for p in range(partitions):
        cand = pl.read_parquet(sorted(shards.glob(f'c_{p:02d}_*.parquet')))
        hist = pl.read_parquet(sorted(shards.glob(f'h_{p:02d}_*.parquet')))
        queries = cand if keep is None else cand.join(keep, on=['feed_id', 'item_id'], how='semi')
        res = causal_counts(cand, hist, queries).sort('feed_id', 'item_id')
        path = out_dir / f'part-{p:02d}.parquet'
        res.write_parquet(path)
        parts.append(path)
        log(
            f'split-pop partition {p + 1}/{partitions}: {cand.height:,} impressions, {hist.height:,} history items, {res.height:,} rows '
            f'| {time.time() - t0:.0f}s'
        )
        del cand, hist, queries, res
    for f in shards.glob('*.parquet'):
        f.unlink()
    shards.rmdir()
    return parts


def split_pop_layer(
    keys: pl.DataFrame, logit: np.ndarray, counts: pl.DataFrame, lam: float
) -> tuple[np.ndarray, float]:
    n = (
        keys.select(pl.col('item_id').cast(pl.Int64))
        .with_row_index('r')
        .join(counts.with_columns(pl.col('item_id').cast(pl.Int64)), on='item_id', how='left')
        .sort('r')['n_hist']
        .fill_null(0)
        .to_numpy()
    )
    x = np.log1p(n.astype(np.float64))
    feed = keys['feed_id'].to_numpy()
    centred = x - pl.DataFrame({'f': feed, 'x': x}).select(pl.col('x').mean().over('f'))['x'].to_numpy()
    return np.asarray(logit, np.float64) + lam * centred, float((n > 0).mean())
