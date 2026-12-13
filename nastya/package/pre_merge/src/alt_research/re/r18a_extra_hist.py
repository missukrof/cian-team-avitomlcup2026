import glob, sys, time, numpy as np, polars as pl

D, I, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
t0 = time.time()
R = 128
tf = sorted(glob.glob(f'{D}/train/impressions/*.parquet'))
HC = ['history__item_id', 'history__item_id__embedding_idx', 'history__category_id', 'history__event_type']
meta = pl.concat(
    [
        pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp']).with_columns(pl.lit(i).alias('fi'))
        for i, f in enumerate(tf)
    ]
).with_columns(pl.col('feed_id').cast(pl.Int64), pl.col('timestamp').cast(pl.Int64).alias('ts'))
dom = pl.read_parquet(f'{I}/train_dom.parquet').filter(pl.col('pc') > 0.5)['feed_id'].cast(pl.Int64)
tgt = [
    meta.filter((pl.col('fi') % 16 == 0) | ((pl.col('fi') % 2 == 1) & pl.col('feed_id').is_in(dom))).select(
        'feed_id', 'user_id', 'ts'
    )
]
vt = {}
for p in ('val', 'test'):
    x = pl.concat(
        [
            pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp', 'history__item_id'])
            for f in sorted(glob.glob(f'{D}/{p}/impressions/*.parquet'))
        ]
    ).with_columns(pl.col('feed_id').cast(pl.Int64), pl.col('timestamp').cast(pl.Int64).alias('ts'))
    vt[p] = x
    tgt.append(x.select('feed_id', 'user_id', 'ts'))
T = pl.concat(tgt).filter(pl.col('user_id') > 0)
S = meta.select(pl.col('feed_id').alias('fs'), 'user_id', pl.col('ts').alias('tss'))
pairs = (
    T.join(S, on='user_id', how='inner')
    .filter(pl.col('tss') < pl.col('ts'))
    .with_columns(pl.col('tss').rank('ordinal', descending=True).over('feed_id').alias('rk'))
    .filter(pl.col('rk') <= 3)
    .select('feed_id', 'fs', 'rk')
)
print(
    f'targets {T.height}, with an earlier train feed {pairs["feed_id"].n_unique()}, pairs {pairs.height} [{time.time() - t0:.0f}s]',
    flush=True,
)
src_ids = pairs['fs'].unique()
tg_train = T['feed_id'].unique()
ev = []
own = []
for f in tf:
    x = pl.read_parquet(f, columns=['feed_id'] + HC).with_columns(pl.col('feed_id').cast(pl.Int64))
    a = x.filter(pl.col('feed_id').is_in(src_ids))
    if a.height:
        ev.append(
            a.explode(HC)
            .drop_nulls(HC[0])
            .with_columns(pl.int_range(pl.len()).over('feed_id').cast(pl.Int16).alias('k'))
            .filter(pl.col(HC[1]) >= 0)
        )
    b = x.filter(pl.col('feed_id').is_in(tg_train))
    if b.height:
        own.append(b.select('feed_id', pl.col(HC[0]).alias('i')).explode('i').drop_nulls('i'))
for p in ('val', 'test'):
    own.append(vt[p].select('feed_id', pl.col('history__item_id').alias('i')).explode('i').drop_nulls('i'))
ev = pl.concat(ev).rename({'feed_id': 'fs', HC[0]: 'i', HC[1]: 'e', HC[2]: 'c', HC[3]: 't'})
own = pl.concat(own).unique().with_columns(pl.lit(1).cast(pl.Int8).alias('own'))
print(f'source events {ev.height}, own history pairs {own.height} [{time.time() - t0:.0f}s]', flush=True)
outs = []
for ch in range(8):
    pc_ = pairs.filter(pl.col('feed_id') % 8 == ch)
    j = pc_.join(ev, on='fs', how='inner').join(own, on=['feed_id', 'i'], how='left').filter(pl.col('own').is_null())
    j = (
        j.sort('feed_id', 'rk', 'k')
        .unique(subset=['feed_id', 'i'], keep='first', maintain_order=True)
        .with_columns(pl.int_range(pl.len()).over('feed_id').alias('o'))
        .filter(pl.col('o') < R)
    )
    outs.append(
        j.sort('feed_id', 'o', descending=[False, True])
        .group_by('feed_id', maintain_order=True)
        .agg(
            pl.col('e').cast(pl.Int32).alias('xi'),
            pl.col('c').cast(pl.Int8).alias('xc'),
            pl.col('t').cast(pl.Int8).alias('xt'),
        )
    )
    print(f'chunk {ch}: feeds {outs[-1].height} [{time.time() - t0:.0f}s]', flush=True)
o = pl.concat(outs)
o.write_parquet(OUT, compression='zstd')
n = o['xi'].list.len()
print(
    f'saved {OUT}: feeds {o.height}, extra events mean {n.mean():.1f}, median {n.median()}, share at the cap {float((n == R).mean()):.3f} | val feeds covered {o.join(vt["val"].select("feed_id"), on="feed_id", how="inner").height}, test {o.join(vt["test"].select("feed_id"), on="feed_id", how="inner").height} [{time.time() - t0:.0f}s]'
)
