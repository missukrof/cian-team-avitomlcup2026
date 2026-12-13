import os
import glob, sys, time

sys.path.insert(0, os.path.join(os.environ.get('WORK_ROOT', '.'), 're'))
import polars as pl
from f5feat import footprint, ALLF

D, OUT = sys.argv[1], sys.argv[2]
t0 = time.time()
tf = sorted(glob.glob(f'{D}/train/impressions/*.parquet'))
outs = []


def frame(files, part):
    e = (
        pl.concat(
            [pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'f4', 'f5']) for f in files]
        )
        .explode('item_id', 'f4', 'f5')
        .with_columns(pl.col('timestamp').cast(pl.Int64).alias('ts'), pl.col('user_id').cast(pl.Int64))
    )
    return e.with_columns(
        (((pl.col('ts') + 10800) // 86400 - 20702) // 4 if part == 'train' else pl.lit(0)).alias('win')
    )


for nm, files, part in [
    ('train world 0', tf[0::32], 'train'),
    ('train world 1', tf[16::32], 'train'),
    ('val', sorted(glob.glob(f'{D}/val/impressions/*.parquet')), 'val'),
    ('test', sorted(glob.glob(f'{D}/test/impressions/*.parquet')), 'test'),
]:
    s = footprint(frame(files, part))
    c = s.filter(pl.col('dnA').is_not_null() | pl.col('dp1').is_not_null())
    print(
        f'{nm}: rows {s.height}, with a later appearance {s["dnA"].is_not_null().mean():.3f}, stored {c.height} [{time.time() - t0:.0f}s]',
        flush=True,
    )
    outs.append(
        c.select(
            [pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64)]
            + [pl.col(k).cast(pl.Float32) for k in ALLF if k not in ('f5', 'f4')]
        )
    )
pl.concat(outs).write_parquet(OUT, compression='zstd')
print('saved', OUT, f'[{time.time() - t0:.0f}s]')
