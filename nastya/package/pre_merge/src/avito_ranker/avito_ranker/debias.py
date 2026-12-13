from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

BUCKET = 10


def ctr_curve(train_files: list[Path]) -> pl.DataFrame:
    """CTR per position bucket of width 10 over the given train files (pos, target columns only)."""
    lf = pl.scan_parquet(train_files).select('pos', 'target').explode(['pos', 'target'])
    return (
        lf.with_columns((pl.col('pos') // BUCKET).alias('bucket'))
        .group_by('bucket')
        .agg(pl.col('target').mean().alias('ctr'), pl.len().alias('n'))
        .sort('bucket')
        .collect()
    )


def save_curve(curve: pl.DataFrame, path: Path) -> None:
    path.write_text(json.dumps(curve.to_dict(as_series=False)))


def load_curve(path: Path) -> np.ndarray:
    d = json.loads(path.read_text())
    arr = np.zeros(max(d['bucket']) + 1)
    arr[np.array(d['bucket'])] = np.array(d['ctr'])
    return arr


def propensity(pos: np.ndarray, curve: np.ndarray, power: float = 1.0) -> np.ndarray:
    """Examination probability relative to the top bucket, damped by `power`."""
    bucket = np.clip(np.asarray(pos, np.int64) // BUCKET, 0, len(curve) - 1)
    p = curve[bucket] / curve[0]
    return np.power(np.clip(p, 1e-6, 1.0), power)


def ips_weights(pos: np.ndarray, target: np.ndarray, curve: np.ndarray, clip: float, power: float) -> np.ndarray:
    """Inverse-propensity weights for positives (negatives keep weight 1), clipped at `clip`."""
    w = np.ones(len(pos), np.float32)
    pos_mask = np.asarray(target) == 1
    w[pos_mask] = np.minimum(1.0 / propensity(pos[pos_mask], curve, power), clip)
    return w
