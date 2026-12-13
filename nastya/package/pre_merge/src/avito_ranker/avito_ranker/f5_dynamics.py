from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

COLUMNS = ['feed_id', 'timestamp', 'item_id', 'f5']
WINDOWS = (1800, 6 * 3600, 24 * 3600)
N_BUCKETS = 3 * (len(WINDOWS) - 1)
PRIOR = 5.0
WEIGHT = 0.75


MSK_OFFSET = 3 * 3600


def buckets(feeds: pl.DataFrame, skip_overnight: bool = False) -> pl.DataFrame:
    rows = (
        feeds.select(pl.col('feed_id').cast(pl.Int64), pl.col('timestamp').cast(pl.Int64), 'item_id', 'f5')
        .explode(['item_id', 'f5'])
        .with_columns(pl.col('item_id').cast(pl.Int64), pl.col('f5').cast(pl.Float64))
        .sort(['item_id', 'timestamp', 'feed_id'])
    )
    nxt = pl.col('timestamp').shift(-1).over('item_id')
    gap = nxt - pl.col('timestamp')
    window = (
        pl.when((gap >= WINDOWS[0]) & (gap < WINDOWS[1])).then(0).when((gap >= WINDOWS[1]) & (gap < WINDOWS[2])).then(1)
    )
    if skip_overnight:
        window = pl.when(((pl.col('timestamp') + MSK_OFFSET) // 86400) == ((nxt + MSK_OFFSET) // 86400)).then(window)
    change = (pl.col('f5').shift(-1).over('item_id') - pl.col('f5')).sign().cast(pl.Int64)
    return rows.select('feed_id', 'item_id', (window * 3 + change + 1).fill_null(-1).alias('bucket'))


def bucket_rows(keys: pl.DataFrame, b: pl.DataFrame) -> np.ndarray:
    """bucket of each (feed_id, item_id) row of `keys`, in its order (-1 for rows `b` does not have)"""
    k = keys.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64)).with_row_index('_r')
    return (
        k.join(b, on=['feed_id', 'item_id'], how='left').sort('_r')['bucket'].fill_null(-1).to_numpy().astype(np.int64)
    )


def logit_in_order(feed: np.ndarray, order: np.ndarray, logit: np.ndarray) -> np.ndarray:
    feed, order, logit = np.asarray(feed), np.asarray(order, np.float64), np.asarray(logit, np.float64)
    out = np.empty(len(feed))
    out[np.lexsort((-order, feed))] = logit[np.lexsort((-logit, feed))]
    return out


def log_softmax(feed: np.ndarray, score: np.ndarray) -> np.ndarray:
    s = pl.DataFrame({'f': np.asarray(feed), 's': np.asarray(score, np.float64)}).select(
        pl.col('s') - pl.col('s').max().over('f')
    )['s']
    z = pl.DataFrame({'f': np.asarray(feed), 's': s})
    return z.select(pl.col('s') - pl.col('s').exp().sum().over('f').log())['s'].to_numpy()


def sigmoid(v: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(v, -30, 30)))


def calibrate(x: np.ndarray, y: np.ndarray, iters: int = 50) -> tuple[float, float]:
    """(a, c) of y ~ sigmoid(a * x + c) by damped Newton (x standardised inside)."""
    mu, sd = x.mean(), x.std() + 1e-12
    u = (x - mu) / sd

    def nll(w):
        e = np.clip(w[0] * u + w[1], -30, 30)
        return np.sum(np.logaddexp(0, e) - y * e)

    rate = np.clip(y.mean(), 1e-6, 1 - 1e-6)
    w = np.array([1.0, np.log(rate / (1 - rate))])
    for _ in range(iters):
        p = sigmoid(w[0] * u + w[1])
        h = p * (1 - p)
        step = np.linalg.solve(
            np.array([[np.sum(h * u * u), np.sum(h * u)], [np.sum(h * u), np.sum(h)]]) + 1e-9 * np.eye(2),
            np.array([np.sum((p - y) * u), np.sum(p - y)]),
        )
        lam, f0 = 1.0, nll(w)
        while nll(w - lam * step) > f0 and lam > 1e-4:
            lam /= 2
        w = w - lam * step
        if np.abs(lam * step).max() < 1e-8:
            break
    return float(w[0] / sd), float(w[1] - w[0] * mu / sd)


@dataclass(frozen=True)
class F5Fit:
    a: float
    c: float
    lifts: np.ndarray
    clicks: np.ndarray
    expected: np.ndarray
    weight: float = WEIGHT


def fit(feed: np.ndarray, key: np.ndarray, target: np.ndarray, bucket: np.ndarray, weight: float = WEIGHT) -> F5Fit:
    """Calibrate the blend on labelled rows (val) and the shrunk lift of each bucket against it."""
    target = np.asarray(target, np.float64)
    ls = log_softmax(feed, key)
    a, c = calibrate(ls, target)
    if not a > 0:
        raise ValueError(f'calibration slope {a:.3f} <= 0: the blend does not rank the labelled rows')
    p = sigmoid(a * ls + c)
    ok = bucket >= 0
    clicks = np.bincount(bucket[ok], target[ok], N_BUCKETS)
    expected = np.bincount(bucket[ok], p[ok], N_BUCKETS)
    return F5Fit(a, c, np.log((clicks + PRIOR) / (expected + PRIOR)), clicks, expected, weight)


def adjustment(f: F5Fit, bucket: np.ndarray) -> np.ndarray:
    """addition to the logit-scale blend: weight * lift / a for rows with a bucket, 0 otherwise"""
    return np.where(bucket >= 0, f.lifts[np.maximum(bucket, 0)], 0.0) * f.weight / f.a


__all__ = [
    'COLUMNS',
    'F5Fit',
    'N_BUCKETS',
    'PRIOR',
    'WEIGHT',
    'WINDOWS',
    'adjustment',
    'bucket_rows',
    'buckets',
    'calibrate',
    'fit',
    'log_softmax',
    'logit_in_order',
]
