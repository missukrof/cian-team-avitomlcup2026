import glob, sys, numpy as np, polars as pl

D = sys.argv[1]


def part(p):
    return pl.concat(
        [
            pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp', 'history__item_id', 'history__event_type'])
            for f in sorted(glob.glob(f'{D}/{p}/impressions/*.parquet'))
        ]
    )


va, te = part('val'), part('test')
users = (
    pl.concat([va['user_id'], te['user_id']]).unique().filter(lambda s: s > 0)
    if False
    else pl.concat([va['user_id'], te['user_id']]).unique()
)
users = users.filter(users > 0)
tr = []
for f in sorted(glob.glob(f'{D}/train/impressions/*.parquet')):
    x = pl.read_parquet(f, columns=['user_id', 'timestamp', 'history__item_id', 'history__event_type']).filter(
        pl.col('user_id').is_in(users)
    )
    if x.height:
        tr.append(x)
tr = pl.concat(tr)
print('train feeds of val/test named users:', tr.height, 'users:', tr['user_id'].n_unique(), flush=True)
pool = (
    tr.explode('history__item_id', 'history__event_type')
    .drop_nulls('history__item_id')
    .group_by('user_id', 'history__item_id')
    .agg(pl.col('history__event_type').min().alias('t0'))
)
for nm, d in [('val', va), ('test', te)]:
    last = d.filter(pl.col('user_id') > 0).sort('timestamp').group_by('user_id', maintain_order=True).last()
    n_named = last.height
    cur = (
        last.select('user_id', pl.col('history__item_id').alias('i'))
        .explode('i')
        .drop_nulls('i')
        .unique()
        .with_columns(pl.lit(1).alias('vis'))
    )
    j = pool.join(cur, left_on=['user_id', 'history__item_id'], right_on=['user_id', 'i'], how='left')
    extra = j.filter(pl.col('vis').is_null())
    per = extra.group_by('user_id').agg(pl.len().alias('extra'), (pl.col('t0') == 1).sum().alias('extra_views'))
    H = (
        last.select(
            'user_id',
            pl.col('history__item_id').list.len().alias('H'),
            pl.col('history__item_id').list.n_unique().alias('Hu'),
        )
        .join(per, on='user_id', how='left')
        .with_columns(pl.col('extra').fill_null(0), pl.col('extra_views').fill_null(0))
    )
    has = H.filter(pl.col('extra') > 0)
    print(
        f'{nm}: scored named feeds {n_named} | with a train feed {H.join(tr.select("user_id").unique(), on="user_id", how="inner").height} ({H.join(tr.select("user_id").unique(), on="user_id", how="inner").height / n_named:.3f}) | with recoverable extra items {has.height} ({has.height / n_named:.3f}) | among them: visible distinct items median {has["Hu"].median()}, extra items median {has["extra"].median()}, mean {has["extra"].mean():.1f}, 90% {has["extra"].quantile(0.9)}; share of extras that are views {has["extra_views"].sum() / has["extra"].sum():.3f} | for users with a full window (H=256): {has.filter(pl.col("H") == 256).height} users, extra median {has.filter(pl.col("H") == 256)["extra"].median()}'
    )
