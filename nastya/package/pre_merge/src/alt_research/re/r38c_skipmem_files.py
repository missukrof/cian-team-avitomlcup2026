import glob, polars as pl

tr = (
    pl.read_parquet('analysis/cache/train_feeds_valtest_users.parquet')
    .select('user_id', pl.col('timestamp').alias('ts_tr'), 'item_id', 'target')
    .explode(['item_id', 'target'])
)
past = tr.group_by('user_id', 'item_id').agg(
    pl.col('target').sum().alias('n_clk'), pl.col('ts_tr').max().alias('last_ts')
)
for split in ('val', 'test'):
    d = pl.concat(
        [
            pl.read_parquet(x, columns=['feed_id', 'user_id', 'timestamp', 'item_id'])
            for x in sorted(glob.glob(f'data/{split}/impressions/*.parquet'))
        ]
    ).explode('item_id')
    d = d.with_columns(pl.col('user_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32)).join(
        past, on=['user_id', 'item_id'], how='left'
    )
    flag = (
        (pl.col('user_id') != 0)
        & (pl.col('last_ts').fill_null(2**31 - 1) < pl.col('timestamp'))
        & (pl.col('n_clk').fill_null(1) == 0)
    )
    o = d.select(
        pl.col('feed_id').cast(pl.Int64),
        pl.col('item_id').cast(pl.Int64),
        pl.when(flag).then(-1.0).otherwise(0.0).alias('score'),
    )
    assert o.select(pl.struct('feed_id', 'item_id').n_unique()).item() == o.height
    names = ['val', 'val_k4', 'val_k7'] if split == 'val' else ['test']
    for nm in names:
        o.write_parquet(f'deliveries/skipmem/skipmem_{nm}.parquet')
    print(split, o.height, 'rows, flagged', int((o['score'] < 0).sum()))
