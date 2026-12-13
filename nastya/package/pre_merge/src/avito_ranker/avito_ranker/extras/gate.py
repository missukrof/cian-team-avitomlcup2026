from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from ..experiments import split_val
from ..metrics import per_feed_ndcg_fast


def val_frame(out: Path) -> dict:
    with np.load(Path(out) / 'feeds_val.npz') as z:
        fid, off, iid, tgt, day = (z[k] for k in ('feed_id', 'offsets', 'item_id', 'target', 'day'))
    return {'feed_id': fid.astype(np.int64), 'offsets': off, 'item_id': iid.astype(np.int64), 'target': tgt, 'day': day}


def per_feed(v: dict, path: Path) -> np.ndarray:
    fr = np.repeat(v['feed_id'], np.diff(v['offsets']))
    ref = pl.DataFrame({'feed_id': fr, 'item_id': v['item_id']}).with_row_index('r')
    s = pl.read_parquet(path).select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), 'score')
    j = ref.join(s, on=['feed_id', 'item_id'], how='left').sort('r')
    if j['score'].null_count():
        raise ValueError(f'{path}: does not cover the val store')
    return per_feed_ndcg_fast(fr, v['target'], j['score'].to_numpy())[1]


def paired_gain(out: Path, treat: list[Path], control: list[Path], validation) -> list[tuple[float, float]]:
    """(val-A-ft, val-B) mean NDCG gain of each treatment over its control (lists paired by position)."""
    v = val_frame(out)
    ft, _, vb = split_val(pl.DataFrame({'feed_id': v['feed_id'], 'day': v['day']}), validation)
    ia, ib = np.isin(v['feed_id'], ft['feed_id'].to_numpy()), np.isin(v['feed_id'], vb['feed_id'].to_numpy())
    res = []
    for t, c in zip(treat, control):
        d = per_feed(v, t) - per_feed(v, c)
        res.append((float(d[ia].mean()), float(d[ib].mean())))
    return res


def verdict(
    pairs: list[tuple[float, float]], min_gain: float, halves: str = 'both'
) -> tuple[bool, float, float, float]:
    if halves not in ('both', 'B'):
        raise ValueError(f"halves must be 'both' or 'B', got {halves!r}")
    a, b = float(np.mean([p[0] for p in pairs])), float(np.mean([p[1] for p in pairs]))
    m = (a + b) / 2
    if halves == 'B':
        return (b >= min_gain and min(p[1] for p in pairs) >= 0), a, b, m
    return (m >= min_gain and min(a, b) >= 0), a, b, m
