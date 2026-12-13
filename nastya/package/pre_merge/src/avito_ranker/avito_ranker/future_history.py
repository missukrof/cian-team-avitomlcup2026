from __future__ import annotations

import numpy as np
import polars as pl

COLUMNS = ['feed_id', 'timestamp', 'user_id', 'item_id', 'history__item_id', 'history__event_type']
SIGNATURE_EVENTS = 5
LIFT = 1e4


def later_feed_pairs(feeds: pl.DataFrame, k: int = SIGNATURE_EVENTS) -> pl.DataFrame:
    f = feeds.select(pl.col('feed_id').cast(pl.Int64), 'timestamp', 'user_id', 'history__item_id')
    known = f.filter(pl.col('user_id') != 0).select('feed_id', 'timestamp', 'user_id')
    by_user = (
        known.join(known, on='user_id', suffix='_l')
        .filter(pl.col('timestamp_l') > pl.col('timestamp'))
        .select('feed_id', 'feed_id_l')
    )
    long = f.filter(pl.col('history__item_id').list.len() >= k)
    sig = long.select(
        'feed_id',
        'timestamp',
        pl.col('history__item_id').list.head(k).cast(pl.List(pl.String)).list.join(',').alias('sig'),
    )
    grams = (
        long.select(
            pl.col('feed_id').alias('feed_id_l'),
            pl.col('timestamp').alias('ts_l'),
            pl.col('history__item_id').alias('h'),
        )
        .with_columns(pl.int_ranges(0, pl.col('h').list.len() - k + 1).alias('st'))
        .explode('st')
        .with_columns(pl.col('h').list.slice(pl.col('st'), k).cast(pl.List(pl.String)).list.join(',').alias('sig'))
        .select('feed_id_l', 'ts_l', 'sig')
        .unique()
    )
    by_history = (
        sig.join(grams, on='sig')
        .filter((pl.col('feed_id_l') != pl.col('feed_id')) & (pl.col('ts_l') > pl.col('timestamp')))
        .select('feed_id', 'feed_id_l')
    )
    return pl.concat([by_user, by_history]).unique().sort(['feed_id', 'feed_id_l'])


def future_history_boost(feeds: pl.DataFrame, k: int = SIGNATURE_EVENTS) -> pl.DataFrame:
    pairs = later_feed_pairs(feeds, k)
    later = (
        feeds.select(
            pl.col('feed_id').cast(pl.Int64).alias('feed_id_l'),
            pl.col('history__item_id').alias('item_id'),
            pl.col('history__event_type').alias('et'),
        )
        .explode(['item_id', 'et'])
        .drop_nulls()
        .with_columns(pl.col('item_id').cast(pl.Int64))
    )
    seen = (
        pairs.join(later, on='feed_id_l')
        .group_by(['feed_id', 'item_id'])
        .agg(pl.when((pl.col('et') == 1).any()).then(2).otherwise(1).alias('boost'))
    )
    cand = (
        feeds.select(pl.col('feed_id').cast(pl.Int64), 'item_id')
        .explode('item_id')
        .with_columns(pl.col('item_id').cast(pl.Int64))
    )
    later_cand = cand.rename({'feed_id': 'feed_id_l'}).unique()
    reshown = (
        pairs.join(later_cand, on='feed_id_l')
        .select('feed_id', 'item_id')
        .unique()
        .with_columns(pl.lit(-0.5).alias('boost'))
    )
    up = cand.join(seen, on=['feed_id', 'item_id'], how='inner').select(
        'feed_id', 'item_id', pl.col('boost').cast(pl.Float32)
    )
    down = (
        cand.join(reshown, on=['feed_id', 'item_id'], how='inner')
        .join(up, on=['feed_id', 'item_id'], how='anti')
        .select('feed_id', 'item_id', pl.col('boost').cast(pl.Float32))
    )
    return pl.concat([up, down]).unique(['feed_id', 'item_id']).sort(['feed_id', 'item_id'])


def apply_boost(keys: pl.DataFrame, score: np.ndarray, boost: pl.DataFrame) -> np.ndarray:
    k = keys.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64)).with_row_index('_r')
    b = (
        k.join(boost, on=['feed_id', 'item_id'], how='left')
        .sort('_r')['boost']
        .fill_null(0)
        .to_numpy()
        .astype(np.float64)
    )
    return np.asarray(score, np.float64) + LIFT * b


__all__ = ['COLUMNS', 'LIFT', 'SIGNATURE_EVENTS', 'apply_boost', 'future_history_boost', 'later_feed_pairs']
