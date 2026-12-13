from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl


def tie_free_ranks(
    frame: pl.DataFrame, score: np.ndarray, secondary: list[str] = ('cos_ui', 'item_norm', 'item_id')
) -> np.ndarray:
    feed = frame['feed_id'].to_numpy()
    secondary = [c for c in secondary if c in frame.columns]
    keys = [frame[c].to_numpy().astype(np.float64) for c in reversed(secondary)] + [np.asarray(score, np.float64), feed]
    order = np.lexsort(keys)
    fs = feed[order]
    start = np.r_[0, np.flatnonzero(fs[1:] != fs[:-1]) + 1]
    counts = np.diff(np.r_[start, len(fs)])
    rank = np.empty(len(feed), np.float32)
    rank[order] = np.arange(len(feed)) - np.repeat(start, counts) + 1
    return rank


BLENDS = ('rank', 'rrf')


def blend_scores(feed: np.ndarray, scores: list[np.ndarray], method: str = 'rank', rrf_k: float = 5.0) -> np.ndarray:
    if method not in BLENDS:
        raise ValueError(f'blend {method!r}: one of {BLENDS}')
    if method == 'rrf' and not rrf_k > 0:
        raise ValueError('rrf_k must be > 0')
    frame = pl.DataFrame(
        {'feed_id': np.asarray(feed), **{f's{i}': np.asarray(s, np.float64) for i, s in enumerate(scores)}}
    )
    ranks = [
        frame.select(pl.col(f's{i}').rank('average').over('feed_id'))[f's{i}'].to_numpy() for i in range(len(scores))
    ]
    blend = np.zeros(frame.height)
    if method == 'rank':
        for i, r in enumerate(ranks):
            blend += r / len(ranks)
            if i == 0:
                blend += 1e-4 * r
        return blend
    m = frame.select(pl.len().over('feed_id').alias('m'))['m'].to_numpy().astype(np.float64)
    for r in ranks:
        blend += 1.0 / (rrf_k + m + 1 - r)
    return blend + 1e-12 * ranks[0]


def validate(sub: pl.DataFrame, template: pl.DataFrame) -> dict:
    if sub.schema != template.schema:
        raise ValueError(f'schema mismatch: {sub.schema} vs {template.schema}')
    if len(sub) != len(template):
        raise ValueError('row count differs from template')
    joined = template.select('feed_id', 'item_id').join(sub, on=['feed_id', 'item_id'], how='left', validate='1:1')
    if joined['score'].null_count():
        raise ValueError('missing pairs')
    if not sub['score'].is_finite().all():
        raise ValueError('non-finite scores')
    ties = sub.group_by('feed_id').agg((pl.col('score').n_unique() < pl.len()).alias('t'))['t'].sum()
    return {'rows': len(sub), 'feeds': sub['feed_id'].n_unique(), 'feeds_with_ties': int(ties)}


def write_submission(frame: pl.DataFrame, score: np.ndarray, template_path: Path, out_path: Path) -> dict:
    template = pl.read_parquet(template_path)
    ranks = tie_free_ranks(frame, score)
    sub = frame.select('feed_id', 'item_id').with_columns(pl.Series('score', ranks, dtype=pl.Float32))
    sub = sub.cast({'feed_id': template.schema['feed_id'], 'item_id': template.schema['item_id']})
    sub = template.select('feed_id', 'item_id').join(sub, on=['feed_id', 'item_id'], how='left', validate='1:1')
    sub = sub.with_columns(
        pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').cast(pl.Float32)
    )
    report = validate(sub, template)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.write_parquet(out_path, compression='zstd')
    return report
