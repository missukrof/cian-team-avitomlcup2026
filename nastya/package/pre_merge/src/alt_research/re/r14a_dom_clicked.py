import glob, sys, polars as pl

D, I, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
keep = pl.read_parquet(f'{I}/train_dom.parquet').filter(pl.col('pc') > 0.5)['feed_id'].cast(pl.Int64)
parts = []
for f in sorted(glob.glob(D + '/train/impressions/*.parquet')):
    x = (
        pl.read_parquet(f, columns=['feed_id', 'item_id', 'target'])
        .filter(pl.col('feed_id').cast(pl.Int64).is_in(keep))
        .explode('item_id', 'target')
    )
    parts.append(x.group_by('item_id').agg(pl.len().alias('n'), pl.col('target').sum().alias('c')))
a = pl.concat(parts).group_by('item_id').agg(pl.col('n').sum(), pl.col('c').sum()).filter(pl.col('c') > 0)
a.write_parquet(OUT, compression='zstd')
print('items clicked in random-display train:', a.height)
