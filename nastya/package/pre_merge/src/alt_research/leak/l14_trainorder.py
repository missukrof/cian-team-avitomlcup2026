import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import polars as pl

DATA = '/ephemeral/avito_v3/competition/train/impressions'
OUT = os.path.join(os.environ.get('LEAK_CACHE', 'cache'), 'l14_parts')


def one(path):
    out = os.path.join(OUT, os.path.basename(path).split('-')[1] + '.parquet')
    if os.path.exists(out):
        return out
    df = pl.read_parquet(
        path,
        columns=[
            'feed_id',
            'timestamp',
            'user_id',
            'category_id',
            'f1',
            'f2',
            'f3',
            'f4',
            'f5',
            'pos',
            'target',
            'history__category_id',
        ],
    )
    df = df.with_row_index('fi')
    hc = df.select('fi', pl.col('history__category_id').list.head(20).alias('hc'))
    C = df.select('fi', 'category_id', 'f1', 'f2', 'f3', 'f4', 'f5', 'pos', 'target').explode(
        ['category_id', 'f1', 'f2', 'f3', 'f4', 'f5', 'pos', 'target']
    )

    hx = hc.explode('hc').drop_nulls('hc').unique()
    C = C.join(
        hx.with_columns(pl.lit(1).alias('hm')), left_on=['fi', 'category_id'], right_on=['fi', 'hc'], how='left'
    ).with_columns(pl.col('hm').fill_null(0))
    C = C.sort(['fi', 'pos'])
    rk = lambda c: pl.col(c).rank('average').over('fi')
    C = C.with_columns([rk(c).alias('r_' + c) for c in ('pos', 'f1', 'f2', 'f3', 'f4', 'f5', 'hm')])
    C = C.with_columns((pl.col('category_id') == pl.col('category_id').shift(1).over('fi')).cast(pl.Int8).alias('adj'))
    aggs = [
        pl.len().alias('M'),
        pl.col('target').sum().alias('npos'),
        pl.col('pos').max().alias('maxpos'),
        ((pl.col('pos') * pl.col('target')).sum() / pl.col('target').sum().clip(1) / pl.col('pos').max().clip(1)).alias(
            'posrel_mean'
        ),
        pl.col('adj').mean().alias('adj'),
        (
            pl.col('category_id').value_counts().struct.field('count') if False else pl.col('category_id').n_unique()
        ).alias('ncat'),
    ]
    for c in ('f1', 'f2', 'f3', 'f4', 'f5', 'hm'):
        aggs.append(pl.corr('r_pos', 'r_' + c).alias('sp_' + c))
    F = C.group_by('fi').agg(aggs)

    cc = (
        C.group_by(['fi', 'category_id'])
        .len()
        .with_columns((pl.col('len') * (pl.col('len') - 1)).alias('nn'))
        .group_by('fi')
        .agg(pl.col('nn').sum())
    )
    F = (
        F.join(cc, on='fi')
        .with_columns((pl.col('nn') / (pl.col('M') * (pl.col('M') - 1)).clip(1)).alias('adj_exp'))
        .drop('nn')
    )
    F = F.join(df.select('fi', 'feed_id', 'timestamp', 'user_id'), on='fi').drop('fi')
    F.write_parquet(out)
    return out


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(f'{DATA}/*.parquet'))
    if len(sys.argv) > 1:
        files = files[: int(sys.argv[1])]
    os.environ['POLARS_MAX_THREADS'] = '1'
    with Pool(6) as p:
        for k, r in enumerate(p.imap_unordered(one, files)):
            if k % 32 == 0:
                print(k, r, flush=True)
    F = pl.concat([pl.read_parquet(f) for f in sorted(glob.glob(f'{OUT}/*.parquet'))])
    F.write_parquet(os.path.join(os.environ.get('LEAK_CACHE', 'cache'), 'l14_train_feeds.parquet'))
    print('done', F.height, flush=True)
