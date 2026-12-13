from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl

from avito_ranker_v2 import common as C


def weights_for(feed_ids: np.ndarray, table: pl.DataFrame) -> tuple[np.ndarray, int]:
    q = pl.DataFrame({'feed_id': np.asarray(feed_ids).astype(np.int64), '_i': np.arange(len(feed_ids))})
    j = q.join(
        table.select(pl.col('feed_id').cast(pl.Int64), pl.col('w').cast(pl.Float32)), on='feed_id', how='left'
    ).sort('_i')
    w = j['w'].to_numpy()
    missing = int(np.isnan(w).sum()) if w.dtype.kind == 'f' else int(j['w'].null_count())
    w = np.where(np.isnan(w), 1.0, w).astype(np.float32)
    if (w < 0).any() or (w > 1).any():
        raise ValueError('weights must lie in [0, 1]')
    return w, missing


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('name')
    ap.add_argument('table')
    ap.add_argument('--train', action='append', default=None)
    ap.add_argument('--max_missing', type=float, default=0.001)
    a = ap.parse_args(argv)
    table = pl.read_parquet(a.table, columns=['feed_id', 'w'])
    if table['feed_id'].n_unique() != table.height:
        raise SystemExit('duplicate feed ids in the table')
    stores = a.train or [f'train_{i}_{i + 32}' for i in range(0, 512, 32)]
    for name in stores:
        fe = np.load(C.STORE / name / 'feeds.npz')
        w, missing = weights_for(fe['feed_id'], table)
        if missing > a.max_missing * len(w):
            raise SystemExit(f'{name}: {missing} of {len(w)} feeds are not in the table - wrong table?')
        np.save(C.STORE / name / f'order_w_{a.name}.npy', w)
        (C.STORE / name / f'order_w_{a.name}.json').write_text(
            json.dumps(
                {
                    'table': str(a.table),
                    'feeds': len(w),
                    'missing': missing,
                    'mean_w': round(float(w.mean()), 5),
                    'share_w_below_0.5': round(float((w < 0.5).mean()), 5),
                }
            )
        )
        print(
            f'{name}: order_w_{a.name}.npy {len(w)} feeds, missing {missing}, mean w {w.mean():.4f}, w < 0.5 {(w < 0.5).mean():.4f}',
            flush=True,
        )


if __name__ == '__main__':
    main()
