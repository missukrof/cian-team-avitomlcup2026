import os
import sys
import numpy as np, polars as pl

H = os.environ.get('MAIN_DATA_ROOT', '.') + '/'
out = sys.argv[1]
SRC = {
    'b96': 'interface/base96_{}.parquet',
    'lay': 'deliveries/f5t2/f5t2_{}.parquet',
    'e10j': H + 'e10_results/x/e5j_e10_s80_{}.parquet',
    'e11j': H + 'e11_results/x/e5j_e11_s82_{}.parquet',
}


def read(p, name):
    return pl.read_parquet(p).select(
        pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col('score').cast(pl.Float64).alias(name)
    )


for part, sufs in (('val', {'fresh': 'val', 'k4': 'val_k4', 'k7': 'val_k7'}), ('test', {'test': 'test'})):
    d = None
    for c, p in SRC.items():
        for r, s in sufs.items():
            x = read(p.format(s), f'{c}_{r}')
            d = x if d is None else d.join(x, on=['feed_id', 'item_id'], how='full', coalesce=True)
    assert d.null_count().sum_horizontal().item() == 0, f'{part}: missing rows'
    d.sort('feed_id', 'item_id').write_parquet(f'{out}/alt10_parts_{part}.parquet', compression='zstd')
    print(part, d.height, d.columns)

d = pl.read_parquet(f'{out}/alt10_parts_test.parquet')


def z(c):
    return (pl.col(c) - pl.col(c).mean().over('feed_id')) / pl.col(c).std(ddof=0).over('feed_id').fill_null(
        1.0
    ).replace(0.0, 1.0)


d = d.with_columns(pl.len().over('feed_id').alias('M')).with_columns(
    (
        z('b96_test')
        + 0.3 * pl.col('lay_test').clip(lower_bound=0)
        + 0.05 * z('e10j_test')
        + 0.2 * (pl.col('M') > 120).cast(pl.Float64) * z('e11j_test')
    ).alias('alt')
)
sub = read(H + 'submissions/alt10_alt09_e11jlong20.parquet', 'sub')
j = d.join(sub, on=['feed_id', 'item_id'], how='inner')
assert j.height == d.height == sub.height
j = j.with_columns(pl.col('alt').rank().over('feed_id').alias('ra'), pl.col('sub').rank().over('feed_id').alias('rs'))
sp = j.group_by('feed_id').agg(pl.corr('ra', 'rs').alias('s')).filter(pl.col('s').is_not_nan())['s']
print(
    f'rebuilt test alt10 vs submitted file: mean within-feed Spearman {sp.mean():.6f}, min {sp.min():.4f}, feeds < 0.999: {(sp < 0.999).sum()} of {len(sp)}'
)
