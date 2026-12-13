from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import polars as pl

from avito_ranker_v2 import common as C
from avito_ranker_v2.teacher import feed_log_softmax

from .crosspop import half


def fold_of_rows(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(feed_id per row, fold per row, c_off) of a store"""
    with np.load(path / 'feeds.npz') as f:
        fid, users, c_off = f['feed_id'].astype(np.int64), f['user_id'].astype(np.int64), f['c_off'].astype(np.int64)
    fold = np.where(users == 0, half(fid), half(users)).astype(np.uint8)
    reps = np.diff(c_off)
    return np.repeat(fid, reps), np.repeat(fold, reps), c_off


def eval_offset(path: Path, h0: Path, h1: Path) -> np.ndarray:
    fid, fold, c_off = fold_of_rows(path)
    with np.load(path / 'cand.npz') as c:
        item = c['item'].astype(np.int64)
    keys = pl.DataFrame({'feed_id': fid, 'item_id': item, 'fold': fold}).with_row_index('_row')

    def read(p):
        return (
            pl.read_parquet(p, columns=['feed_id', 'item_id', 'score'])
            .select(pl.col('feed_id', 'item_id').cast(pl.Int64), pl.col('score').cast(pl.Float64))
            .unique(['feed_id', 'item_id'], keep='first')
        )

    d = (
        keys.join(read(h1).rename({'score': 's1'}), on=['feed_id', 'item_id'], how='left')
        .join(read(h0).rename({'score': 's0'}), on=['feed_id', 'item_id'], how='left')
        .sort('_row')
    )
    if d['s0'].null_count() or d['s1'].null_count():
        raise ValueError(f'{path.name}: half-model scores miss {d["s0"].null_count()} / {d["s1"].null_count()} rows')
    s = np.where(d['fold'].to_numpy() == 0, d['s1'].to_numpy(), d['s0'].to_numpy())
    lp = feed_log_softmax(s.astype(np.float32), c_off).astype(np.float16)
    if not np.isfinite(lp).all():
        raise ValueError('non-finite offset')
    return lp


def build(name: str, teacher: str, h0: str, h1: str) -> None:
    for path in sorted(p for p in C.STORE.glob('train_*') if (p / 'cand.npz').exists()):
        src, dst = path / f'teacher_{teacher}.npy', path / f'offset_{name}.npy'
        if not src.exists():
            raise FileNotFoundError(f'{src} missing (make_teacher_e4oof.py)')
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(src.name, dst)
        print(f'offset: {path.name} -> {src.name}', flush=True)
    for split in ('val', 'test'):
        lp = eval_offset(C.STORE / split, Path(f'{h0}_{split}.parquet'), Path(f'{h1}_{split}.parquet'))
        np.save(C.STORE / split / f'offset_{name}.npy', lp)
        print(f'offset: {split}: {len(lp):,} rows', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name', required=True)
    p.add_argument('--teacher', required=True)
    p.add_argument(
        '--h0', required=True, help='path prefix of the h0 score files (<prefix>_val.parquet, <prefix>_test.parquet)'
    )
    p.add_argument('--h1', required=True)
    a = p.parse_args()
    build(a.name, a.teacher, a.h0, a.h1)
