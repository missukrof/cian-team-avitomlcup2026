from __future__ import annotations

import numpy as np
import polars as pl

_DISCOUNT = 1.0 / np.log2(np.arange(1, 10_001) + 1)


def _as_arrays(feed, target, score):
    return (
        np.asarray(feed),
        np.asarray(target, dtype=np.float64),
        np.asarray(score, dtype=np.float64),
    )


def ndcg_reference(feed, target, score, ties: str = 'pessimistic', seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return (feed_ids, per-feed NDCG). ties: 'pessimistic' (negatives first) or 'random'."""
    feed, target, score = _as_arrays(feed, target, score)
    order = np.argsort(feed, kind='stable')
    feed, target, score = feed[order], target[order], score[order]
    bounds = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1, len(feed)]
    rng = np.random.default_rng(seed)
    out = np.empty(len(bounds) - 1)
    for i, (s, e) in enumerate(zip(bounds[:-1], bounds[1:])):
        t, sc = target[s:e], score[s:e]
        secondary = t if ties == 'pessimistic' else rng.random(e - s)
        ranked = t[np.lexsort((secondary, -sc))]
        ideal = np.sort(t)[::-1]
        d = _DISCOUNT[: e - s]
        denom = ideal @ d
        out[i] = (ranked @ d) / denom if denom > 0 else 1.0
    return feed[bounds[:-1]], out


def ndcg_fast(feed, target, score, seed: int = 0) -> float:
    """Mean per-feed NDCG, random tie-breaking, fully vectorized."""
    return per_feed_ndcg_fast(feed, target, score, seed)[1].mean()


def per_feed_ndcg_fast(feed, target, score, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    feed, target, score = _as_arrays(feed, target, score)
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(feed)), -score, feed))
    f, t = feed[order], target[order]
    uniq, start, counts = np.unique(f, return_index=True, return_counts=True)
    pos = np.arange(len(f)) - np.repeat(start, counts)
    disc = _DISCOUNT[pos]
    gid = np.repeat(np.arange(len(uniq)), counts)
    dcg = np.bincount(gid, t * disc, len(uniq))
    ideal_order = np.lexsort((-target, feed))
    idcg = np.bincount(gid, target[ideal_order] * disc, len(uniq))
    return uniq, np.where(idcg > 0, dcg / np.maximum(idcg, 1e-12), 1.0)


def evaluate(frame: pl.DataFrame, score: np.ndarray, day_col: str = 'day') -> dict[str, float]:
    """NDCG overall and per day. `frame` needs feed_id, target and (optionally) a day column."""
    feed = frame['feed_id'].to_numpy()
    target = frame['target'].to_numpy()
    feeds, per = per_feed_ndcg_fast(feed, target, score)
    result = {'ndcg': float(per.mean()), 'feeds': int(len(per)), 'se': float(per.std() / np.sqrt(len(per)))}
    if day_col in frame.columns:
        days = frame.group_by('feed_id').agg(pl.col(day_col).first()).sort('feed_id')
        day_of_feed = dict(zip(days['feed_id'].to_list(), days[day_col].to_list()))
        d = np.array([day_of_feed[f] for f in feeds])
        for day in np.unique(d):
            result[f'ndcg_day{int(day)}'] = float(per[d == day].mean())
    return result
