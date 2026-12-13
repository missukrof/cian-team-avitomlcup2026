from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from .data import impression_files, msk_day

STAT_FEATURES = [
    'it_n',
    'it_clicks',
    'it_ctr',
    'it_ctr_exp',
    'it_mean_pos',
    'it_days',
    'it_age_first',
    'it_age_last',
    'it_seen',
    'it_n_total',
    'cat_n',
    'cat_ctr',
    'it_ctr_vs_cat',
    'it_n_pct',
    'it_ctr_pct',
]
UNSEEN_AGE = 30.0


def scan_item_day(split_dir: Path, needed_items: np.ndarray, curve: np.ndarray, out_dir: Path) -> dict:
    """One pass over the split: (item, day) sums for the needed items and (category, day) sums for all items."""
    t = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    bucket = len(curve)
    prop_of_bucket = {i: float(v) for i, v in enumerate(curve / curve[0])}
    needed = pl.DataFrame({'item_id': np.asarray(needed_items, np.int32)}).lazy()
    rows = (
        pl.scan_parquet(impression_files(split_dir))
        .select('timestamp', 'item_id', 'category_id', 'target', 'pos')
        .with_columns(msk_day(pl.col('timestamp')).cast(pl.Int16).alias('day'))
        .drop('timestamp')
        .explode(['item_id', 'category_id', 'target', 'pos'])
        .with_columns(
            pl.col('target').cast(pl.Float32),
            pl.col('pos').cast(pl.Float32),
            pl.col('pos').cast(pl.Int32).floordiv(10).clip(0, bucket - 1).alias('bucket'),
        )
        .with_columns(pl.col('bucket').replace_strict(prop_of_bucket, return_dtype=pl.Float32).alias('prop'))
    )
    agg = [
        pl.len().alias('n'),
        pl.col('target').sum().alias('clicks'),
        pl.col('prop').sum().alias('expected'),
        pl.col('pos').sum().alias('pos_sum'),
    ]
    item_day = (
        rows.join(needed, on='item_id', how='semi')
        .group_by('item_id', 'day')
        .agg(*agg, pl.col('category_id').first().alias('category_id'))
        .collect(streaming=True)
        .sort('item_id', 'day')
    )
    cat_day = rows.group_by('category_id', 'day').agg(*agg).collect(streaming=True).sort('category_id', 'day')
    item_day.write_parquet(out_dir / 'item_day.parquet', compression='zstd')
    cat_day.write_parquet(out_dir / 'cat_day.parquet', compression='zstd')
    info = {
        'item_day_rows': item_day.height,
        'items': item_day['item_id'].n_unique(),
        'cat_day_rows': cat_day.height,
        'global_ctr': float(cat_day['clicks'].sum() / cat_day['n'].sum()),
        'seconds': round(time.time() - t),
    }
    (out_dir / 'scan.json').write_text(json.dumps(info, indent=1))
    return info


def needed_items(feature_files: list[Path]) -> np.ndarray:
    ids = [pl.scan_parquet(f).select('item_id').unique().collect()['item_id'] for f in feature_files]
    return pl.concat(ids).unique().sort().to_numpy().astype(np.int32)


def _decayed(
    pairs: pl.DataFrame, table: pl.DataFrame, key: str, lag_days: int, half_life_days: float, prefix: str
) -> pl.DataFrame:
    """For each (key, day) pair: decayed sums over table days <= day - lag, plus first/last day and day count."""
    joined = pairs.join(table, on=key, how='inner').filter(pl.col('day_right') <= pl.col('day') - lag_days)
    gap = (pl.col('day') - pl.col('day_right')).cast(pl.Float32)
    w = (0.5 ** (gap / half_life_days)).alias('w')
    return (
        joined.with_columns(w)
        .group_by(key, 'day')
        .agg(
            (pl.col('n') * pl.col('w')).sum().alias(f'{prefix}_n_dec'),
            (pl.col('clicks') * pl.col('w')).sum().alias(f'{prefix}_clicks_dec'),
            (pl.col('expected') * pl.col('w')).sum().alias(f'{prefix}_expected_dec'),
            (pl.col('pos_sum') * pl.col('w')).sum().alias(f'{prefix}_pos_dec'),
            pl.col('n').sum().alias(f'{prefix}_n_total'),
            pl.len().alias(f'{prefix}_days'),
            pl.col('day_right').min().alias(f'{prefix}_first_day'),
            pl.col('day_right').max().alias(f'{prefix}_last_day'),
        )
    )


DIRECTIONS = ('past', 'future', 'both')


def _decayed_future(
    pairs: pl.DataFrame, table: pl.DataFrame, key: str, lag_days: int, half_life_days: float, prefix: str
) -> pl.DataFrame:
    """The mirror image of _decayed: sums over table days >= day + lag, decayed by the distance in days - _decayed itself on negated
    days. The first / last day come back REFLECTED about the pair's day (day - distance): the farthest statistics day as the first,
    the nearest as the last, so `day - first / last day` are distances in days exactly as on the past side."""
    neg = lambda f, c: f.with_columns((-pl.col(c)).cast(pl.Int16).alias(c))
    out = _decayed(neg(pairs, 'day'), neg(table, 'day_right'), key, lag_days, half_life_days, prefix)
    day = -pl.col('day').cast(pl.Int32)
    return out.with_columns(
        (2 * day + pl.col(f'{prefix}_first_day')).alias(f'{prefix}_first_day'),
        (2 * day + pl.col(f'{prefix}_last_day')).alias(f'{prefix}_last_day'),
        day.cast(pl.Int16).alias('day'),
    )


def _windowed(
    pairs: pl.DataFrame,
    table: pl.DataFrame,
    key: str,
    lag_days: int,
    half_life_days: float,
    prefix: str,
    direction: str,
) -> pl.DataFrame:
    """_decayed over the past window (days <= day - lag; the original statistics), the future window (days >= day + lag) or both
    together: the decayed sums, totals and day counts of the two sides add, the first day is the farther of their farthest days and the
    last day the nearer of their nearest ones (the future side's days are reflected); a side without the key adds nothing."""
    if direction == 'past':
        return _decayed(pairs, table, key, lag_days, half_life_days, prefix)
    future = _decayed_future(pairs, table, key, lag_days, half_life_days, prefix)
    if direction == 'future':
        return future
    past = _decayed(pairs, table, key, lag_days, half_life_days, prefix)
    sums = [f'{prefix}_{c}' for c in ('n_dec', 'clicks_dec', 'expected_dec', 'pos_dec', 'n_total', 'days')]
    return (
        pl.concat([past, future.select(past.columns)], how='vertical_relaxed')
        .group_by(key, 'day')
        .agg(pl.col(sums).sum(), pl.col(f'{prefix}_first_day').min(), pl.col(f'{prefix}_last_day').max())
    )


def attach_stats(
    frame: pl.DataFrame,
    stats_dir: Path,
    lag_days: int,
    half_life_days: float,
    smoothing: float,
    direction: str = 'past',
) -> pl.DataFrame:
    """Add STAT_FEATURES to a feature table (needs item_id, category_id, feed_id, day).
    direction: which train days a row sees - past (days <= day - lag; the default, the leakage rule above), future (days >= day + lag) or
    both (extras/stale_stats.py block s2: a train feed in the middle of train then sees a window about as long as a test feed's). The
    future side is only honest for TRAIN rows as an emulation of the amount of statistics test has; val / test days lie after train, so
    their future window is empty and `both` equals `past` there."""
    if direction not in DIRECTIONS:
        raise ValueError(f'direction must be one of {DIRECTIONS}, got {direction!r}')
    item_day = pl.read_parquet(stats_dir / 'item_day.parquet').rename({'day': 'day_right'}).drop('category_id')
    cat_day = pl.read_parquet(stats_dir / 'cat_day.parquet').rename({'day': 'day_right'})
    g = json.loads((stats_dir / 'scan.json').read_text())['global_ctr']

    pairs = frame.select(pl.col('item_id').cast(pl.Int32), pl.col('day').cast(pl.Int16)).unique()
    it = _windowed(pairs, item_day, 'item_id', lag_days, half_life_days, 'it', direction)
    cpairs = frame.select(pl.col('category_id').cast(pl.Int8), pl.col('day').cast(pl.Int16)).unique()
    ct = _windowed(cpairs, cat_day, 'category_id', lag_days, half_life_days, 'cat', direction)

    out = (
        frame.with_columns(
            pl.col('item_id').cast(pl.Int32), pl.col('category_id').cast(pl.Int8), pl.col('day').cast(pl.Int16)
        )
        .join(it, on=['item_id', 'day'], how='left')
        .join(ct, on=['category_id', 'day'], how='left')
    )
    a = float(smoothing)
    n, c, e = (
        pl.col('it_n_dec').fill_null(0.0),
        pl.col('it_clicks_dec').fill_null(0.0),
        pl.col('it_expected_dec').fill_null(0.0),
    )
    cn, cc = pl.col('cat_n_dec').fill_null(0.0), pl.col('cat_clicks_dec').fill_null(0.0)
    day = pl.col('day').cast(pl.Float32)
    out = out.with_columns(
        n.log1p().cast(pl.Float32).alias('it_n'),
        c.log1p().cast(pl.Float32).alias('it_clicks'),
        ((c + a * g) / (n + a)).cast(pl.Float32).alias('it_ctr'),
        ((c + a * g) / (e + a)).cast(pl.Float32).alias('it_ctr_exp'),
        pl.when(n > 0)
        .then(pl.col('it_pos_dec').fill_null(0.0) / n)
        .otherwise(150.0)
        .cast(pl.Float32)
        .alias('it_mean_pos'),
        pl.col('it_days').fill_null(0).cast(pl.Float32).alias('it_days'),
        pl.when(pl.col('it_first_day').is_null())
        .then(UNSEEN_AGE)
        .otherwise(day - pl.col('it_first_day').cast(pl.Float32))
        .cast(pl.Float32)
        .alias('it_age_first'),
        pl.when(pl.col('it_last_day').is_null())
        .then(UNSEEN_AGE)
        .otherwise(day - pl.col('it_last_day').cast(pl.Float32))
        .cast(pl.Float32)
        .alias('it_age_last'),
        (n > 0).cast(pl.Float32).alias('it_seen'),
        pl.col('it_n_total').fill_null(0).cast(pl.Float32).log1p().alias('it_n_total'),
        cn.log1p().cast(pl.Float32).alias('cat_n'),
        ((cc + a * g) / (cn + a)).cast(pl.Float32).alias('cat_ctr'),
    ).with_columns(
        (pl.col('it_ctr') - pl.col('cat_ctr')).cast(pl.Float32).alias('it_ctr_vs_cat'),
        _pct_in_feed('it_n').alias('it_n_pct'),
        _pct_in_feed('it_ctr').alias('it_ctr_pct'),
    )
    drop = [
        c for c in out.columns if c.endswith(('_dec', '_first_day', '_last_day')) or c in ('cat_days', 'cat_n_total')
    ]
    return out.drop(drop)


def _pct_in_feed(col: str) -> pl.Expr:
    """Average-rank percentile of a column inside the feed (0 = lowest, 1 = highest)."""
    r = pl.col(col).rank(method='average').over('feed_id') - 1
    m = (pl.len().over('feed_id') - 1).clip(1)
    return (r / m).cast(pl.Float32)
