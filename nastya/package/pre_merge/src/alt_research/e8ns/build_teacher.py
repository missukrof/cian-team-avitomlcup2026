import os
import glob, os, numpy as np, polars as pl

H = os.environ.get('MAIN_DATA_ROOT', '.') + '/'
OUT = 'e8ns/teacher'
os.makedirs(OUT, exist_ok=True)
MEM = {
    'e7v3': 'h100_2026-11-21/e7v3/e5_e7v3_s29_{}.parquet',
    'e7v3j': 'h100_2026-11-21/e7v3/e5j_e7v3_s29_{}.parquet',
    's9': 's9_results_2026-11-21/x/e4_s9_s60_{}.parquet',
    'dro': 'm3_results_2026-11-22/x/e4_e7_dro_s52_{}.parquet',
    'e9j': 'e9_results_2026-11-24/x/e5j_e9_s29_{}.parquet',
}
E8 = 'e8_results_2026-11-24/x/e5_e8_s80_{}.parquet'
FM = {'val': 'fm_val_test.parquet', 'test': 'fm_test.parquet'}
W0, W1, W2 = -0.0112, 0.696, -0.0614


def frame(split):
    d = pl.read_parquet(H + E8.format(split)).select(
        pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col('score').cast(pl.Float64).alias('e8')
    )
    assert d.select(pl.struct('feed_id', 'item_id').n_unique()).item() == d.height, 'duplicate (feed, item) rows'
    for k, p in MEM.items():
        d = d.join(
            pl.read_parquet(H + p.format(split)).select(
                pl.col('feed_id').cast(pl.Int64),
                pl.col('item_id').cast(pl.Int64),
                pl.col('score').cast(pl.Float64).alias(k),
            ),
            on=['feed_id', 'item_id'],
            how='left',
        )
    d = d.join(
        pl.read_parquet(H + 'avito-ranker/artifacts/future_model/' + FM[split]).select(
            pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), 'adj', 'covered'
        ),
        on=['feed_id', 'item_id'],
        how='left',
    )
    d = d.join(
        pl.read_parquet(f'deliveries/f5t2/f5t2_{split}.parquet').select(
            pl.col('feed_id').cast(pl.Int64),
            pl.col('item_id').cast(pl.Int64),
            pl.col('score').cast(pl.Float64).alias('f5'),
        ),
        on=['feed_id', 'item_id'],
        how='left',
    )
    assert all(d[c].null_count() == 0 for c in d.columns), {c: d[c].null_count() for c in d.columns}
    z = lambda c: (
        (pl.col(c) - pl.col(c).mean().over('feed_id'))
        / pl.when(pl.col(c).std(ddof=0).over('feed_id') > 0).then(pl.col(c).std(ddof=0).over('feed_id')).otherwise(1.0)
    )
    d = d.with_columns(
        (sum(z(k) for k in MEM) / len(MEM)).alias('t0'), pl.col('e8').std(ddof=0).over('feed_id').alias('sd8')
    )
    d = d.with_columns(
        (
            (1 + W0) * pl.col('t0') + W1 * pl.col('adj') * pl.col('covered') + W2 * pl.col('adj') * (~pl.col('covered'))
        ).alias('m')
    )
    d = d.with_columns((z('m') + 0.3 * pl.max_horizontal(pl.col('f5'), 0.0)).alias('t1'))
    sd = pl.when(pl.col('sd8') > 0).then(pl.col('sd8')).otherwise(1.0)
    return d.with_columns((z('t0') * sd).alias('T0'), (z('t1') * sd).alias('T1'))


for split in ('val', 'test'):
    d = frame(split)
    for t in ('T0', 'T1'):
        d.select('feed_id', 'item_id', pl.col(t).cast(pl.Float32).alias('score')).write_parquet(
            f'{OUT}/{t}_{split}.parquet'
        )
    print(
        f'{split}: {d.height} rows, {d["feed_id"].n_unique()} feeds; within-feed std of the targets: median {d.group_by("feed_id").agg(pl.col("T1").std())["T1"].median():.3f}; rank corr e8~T1 {d.select(pl.corr("e8", "T1", method="spearman")).item():.3f}',
        flush=True,
    )
    if split == 'val':
        v = pl.concat(
            [
                pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'target'])
                for f in sorted(glob.glob('data/val/impressions/*.parquet'))
            ]
        )
        keep = (
            v.select('feed_id', 'user_id', 'timestamp')
            .sort('timestamp', 'feed_id')
            .with_columns(
                ((pl.col('user_id') == 0) | (pl.col('feed_id') == pl.col('feed_id').last().over('user_id'))).alias(
                    'keep'
                )
            )
            .select(pl.col('feed_id').cast(pl.Int64), 'keep')
        )
        lab = (
            v.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id'), 'target')
            .explode('item_id', 'target')
            .with_columns(pl.col('item_id').cast(pl.Int64))
        )
        j = d.join(lab, on=['feed_id', 'item_id'], how='left').join(keep, on='feed_id', how='left')
        assert j['target'].null_count() == 0
        for c in ('e8', 'T0', 'T1'):
            q = (
                j.with_columns((pl.col(c).rank('ordinal', descending=True).over('feed_id')).alias('r'))
                .group_by('feed_id')
                .agg(
                    (pl.col('target') / (pl.col('r') + 1).log(2)).sum().alias('dcg'),
                    pl.col('target').sum().alias('np'),
                    pl.col('keep').first(),
                )
            )
            q = q.with_columns(
                pl.col('np')
                .map_elements(lambda k: float(sum(1 / np.log2(i + 2) for i in range(int(k)))), return_dtype=pl.Float64)
                .alias('idcg')
            )
            q = q.with_columns(
                pl.when(pl.col('np') > 0).then(pl.col('dcg') / pl.col('idcg')).otherwise(1.0).alias('ndcg')
            ).filter(pl.col('keep'))
            print(f'   val NDCG {c}: {q["ndcg"].mean():.5f} on {q.height} scored feeds', flush=True)
