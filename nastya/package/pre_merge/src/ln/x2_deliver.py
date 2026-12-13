from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl


def zfeed(s: np.ndarray, fid: np.ndarray) -> np.ndarray:
    cut = np.flatnonzero(np.r_[True, fid[1:] != fid[:-1]])
    n = np.diff(np.r_[cut, len(fid)])
    mu = np.add.reduceat(s, cut) / n
    sd = np.sqrt(np.maximum(np.add.reduceat(s * s, cut) / n - mu * mu, 0))
    return (s - np.repeat(mu, n)) / np.where(np.repeat(sd, n) > 0, np.repeat(sd, n), 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--name', default='x2')
    ap.add_argument(
        '--allow-dup-keys',
        action='store_true',
        help='synthetic test data only: the real val / test have unique (feed, item) keys',
    )
    a = ap.parse_args()
    runs = [Path(r) for r in a.runs.split(',')]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for suf, stem in (('val', 'val_fresh'), ('val_k4', 'val_k4'), ('val_k7', 'val_k7'), ('test', 'test')):
        part = 'test' if suf == 'test' else 'val'
        rows = np.load(runs[0].parent / f'rows_{part}.npz')
        for r in runs[1:]:
            k = np.load(r.parent / f'rows_{part}.npz')
            assert np.array_equal(k['feed_id'], rows['feed_id']) and np.array_equal(k['item_id'], rows['item_id']), (
                f'{r}: other row order'
            )
        fid = rows['feed_id'].astype(np.int64)
        assert (np.diff(fid[np.r_[True, fid[1:] != fid[:-1]]]) != 0).all(), 'rows are not grouped by feed'
        on = [np.load(r / f'{stem}.npy').astype(np.float64) for r in runs]
        off = [np.load(r / f'{stem}_x2off.npy').astype(np.float64) for r in runs]
        adj = np.mean([x - y for x, y in zip(on, off)], 0)
        grp = np.mean([zfeed(x, fid) for x in on], 0)
        for kind, s in (('adj', adj), ('ln', grp)):
            d = pl.DataFrame(
                {'feed_id': fid, 'item_id': rows['item_id'].astype(np.int64), 'score': s.astype(np.float32)}
            )
            assert d['score'].is_finite().all(), f'{kind} {suf}: non-finite scores'
            dup = d.height - d.select(pl.struct('feed_id', 'item_id').n_unique()).item()
            assert dup == 0 or a.allow_dup_keys, f'{kind} {suf}: {dup} duplicate (feed_id, item_id) keys'
            d.write_parquet(out / f'{a.name}{kind}_{suf}.parquet', compression='zstd')
        print(
            f'{suf}: {len(fid)} rows, adj non-zero on {np.mean(adj != 0):.4f}, adj sd {adj.std():.4f}, runs {len(runs)}'
        )
    print('written to', out)


if __name__ == '__main__':
    main()
