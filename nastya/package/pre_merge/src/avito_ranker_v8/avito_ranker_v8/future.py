from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from avito_ranker_v2 import common as C

COLUMNS = ('adj', 'cov', 'obs_log', 'present')
FILE = 'future.npy'


def store_keys(path: Path) -> pl.DataFrame:
    with np.load(path / 'feeds.npz') as f, np.load(path / 'cand.npz') as c:
        fid = np.repeat(f['feed_id'].astype(np.int64), np.diff(f['c_off']))
        item = c['item'].astype(np.int64)
    return pl.DataFrame({'feed_id': fid, 'item_id': item}).with_row_index('_row')


def block(keys: pl.DataFrame, src: pl.LazyFrame) -> np.ndarray:
    """future block of the store rows `keys` (feed_id, item_id, _row) from the source rows"""
    feeds = keys.select(pl.col('feed_id').unique())
    s = (
        src.select(pl.col('feed_id', 'item_id').cast(pl.Int64), pl.col('adj', 'cov', 'obs').cast(pl.Float32))
        .join(feeds.lazy(), on='feed_id', how='semi')
        .group_by('feed_id', 'item_id')
        .agg(pl.col('adj', 'cov', 'obs').mean())
        .collect()
    )
    d = keys.join(s, on=['feed_id', 'item_id'], how='left').sort('_row')
    present = d['adj'].is_not_null().to_numpy()
    out = np.zeros((d.height, len(COLUMNS)), np.float32)
    out[:, 0] = np.clip(d['adj'].fill_null(0.0).fill_nan(0.0).to_numpy(), -8, 8)
    out[:, 1] = d['cov'].fill_null(0.0).fill_nan(0.0).to_numpy()
    out[:, 2] = np.log1p(np.clip(d['obs'].fill_null(0.0).fill_nan(0.0).to_numpy(), 0, None))
    out[:, 3] = present
    if not np.isfinite(out).all():
        raise ValueError('non-finite future block')
    return out.astype(np.float16)


def write(path: Path, src: pl.LazyFrame) -> float:
    keys = store_keys(path)
    b = block(keys, src)
    np.save(path / FILE, b)
    return float(b[:, 3].astype(np.float32).mean())


def build(src: Path, min_present: float = 0.98) -> None:
    stores = sorted(p for p in C.STORE.glob('train_*') if (p / 'cand.npz').exists())
    train_src = pl.scan_parquet(sorted((src / 'train').glob('world_*.parquet')))
    jobs = [(p, train_src) for p in stores] + [
        (C.STORE / s, pl.scan_parquet(src / s / 'fm.parquet')) for s in ('val', 'test')
    ]
    for path, frame in jobs:
        share = write(path, frame)
        print(f'future: {path.name}: present {share:.4f}', flush=True)
        if share < min_present:
            raise SystemExit(
                f'future: {path.name} covers only {share:.4f} of its rows (< {min_present}); run fm-inputs without --store-keys'
            )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--src', type=Path, required=True, help='fm-inputs output directory (train/, val/, test/)')
    p.add_argument('--min_present', type=float, default=0.98)
    a = p.parse_args()
    build(a.src, a.min_present)
