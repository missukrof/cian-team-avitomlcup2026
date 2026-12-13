import os
import glob, sys, time

sys.path.insert(0, os.path.join(os.environ.get('WORK_ROOT', '.'), 're'))
import numpy as np, polars as pl
from f5feat import footprint, ALLF

D = sys.argv[1]
DOM = sys.argv[2]
OUT = sys.argv[3]
t0 = time.time()
keep = pl.read_parquet(DOM).filter(pl.col('pc') > 0.5)['feed_id'].cast(pl.Int64)
parts = []
for f in sorted(glob.glob(D + '/train/impressions/*.parquet')):
    v = pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'f4', 'f5', 'target']).filter(
        pl.col('feed_id').cast(pl.Int64).is_in(keep)
    )
    if v.height:
        parts.append(v.explode('item_id', 'f4', 'f5', 'target'))
e0 = (
    pl.concat(parts)
    .with_columns(
        pl.col('timestamp').cast(pl.Int64).alias('ts'),
        pl.col('user_id').cast(pl.Int64),
        pl.col('feed_id').cast(pl.Int64),
    )
    .drop('timestamp')
)
del parts
e0 = e0.with_columns(((((pl.col('ts') + 10800) // 86400) - 20702) // 4).alias('win'))
print(
    'test-domain-like train rows',
    e0.height,
    'feeds',
    e0['feed_id'].n_unique(),
    f'[{time.time() - t0:.0f}s]',
    flush=True,
)
outs = []
for seed in (0, 1):
    e = e0.with_columns(((pl.col('feed_id') * (2654435761 + 97 * seed) + 12345 * seed) % 1000003 % 4).alias('world'))
    s = footprint(e, 'world')
    cov = s.filter(pl.col('dnA').is_not_null())
    print(
        f'split {seed}: feeds per world {e.group_by("world").agg(pl.col("feed_id").n_unique()).sort("world")["feed_id"].to_list()} | rows {s.height}, covered {cov.height} ({cov.height / s.height:.3f}), CTR covered {cov["target"].mean():.4f} vs all {s["target"].mean():.4f} [{time.time() - t0:.0f}s]',
        flush=True,
    )
    outs.append(
        cov.select(
            [pl.col(c).cast(pl.Float32) for c in ALLF]
            + [
                pl.col('target').cast(pl.Int8),
                pl.col('world').cast(pl.Int8),
                pl.lit(seed).cast(pl.Int8).alias('seed'),
                'feed_id',
                'item_id',
            ]
        )
    )
pl.concat(outs).write_parquet(OUT, compression='zstd')
print('saved', OUT, f'[{time.time() - t0:.0f}s]')
