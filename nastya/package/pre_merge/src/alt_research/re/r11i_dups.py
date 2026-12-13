import glob, sys, numpy as np, polars as pl

D = sys.argv[1]


def load(p, step=1):
    fs = sorted(glob.glob(f'{D}/{p}/impressions/*.parquet'))[::step]
    return pl.concat(
        [pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'history__item_id']) for f in fs]
    ).with_columns(pl.lit(p).alias('part'))


va, te = load('val'), load('test')
for nm, d in [('val', va), ('test', te)]:
    print(
        f'{nm}: candidates with item_id 0: {int((d["item_id"].explode() == 0).sum())} | history events with item_id 0: {int((d["history__item_id"].explode().drop_nulls() == 0).sum())}'
    )
tr = load('train', 1).select('feed_id', 'user_id', 'timestamp', 'item_id', 'part')
al = pl.concat(
    [
        va.select('feed_id', 'user_id', 'timestamp', 'item_id', 'part'),
        te.select('feed_id', 'user_id', 'timestamp', 'item_id', 'part'),
        tr,
    ]
).with_columns(pl.col('item_id').list.sort().hash().alias('h'), pl.col('item_id').list.len().alias('M'))
g = (
    al.filter(pl.col('M') >= 5)
    .group_by('h')
    .agg(
        pl.len().alias('n'),
        pl.col('part').n_unique().alias('np'),
        pl.col('user_id').n_unique().alias('nu'),
        pl.col('part').first().alias('p0'),
    )
    .filter(pl.col('n') > 1)
)
print(
    'identical candidate sets (M >= 5) shared by several feeds: groups',
    g.height,
    '| across parts:',
    int((g['np'] > 1).sum()),
    '| by different users:',
    int((g['nu'] > 1).sum()),
)

last = (
    pl.concat([va, te])
    .filter(pl.col('user_id') > 0)
    .select('feed_id', 'user_id', 'timestamp', 'item_id', 'part')
    .sort('timestamp')
    .group_by('user_id', 'part', maintain_order=True)
    .last()
)
ex = last.select(
    pl.col('feed_id').alias('fl'), 'user_id', pl.col('timestamp').alias('tl'), pl.col('part').alias('pl_'), 'item_id'
).explode('item_id')
ev = al.filter(pl.col('user_id') > 0).select('feed_id', 'user_id', 'timestamp', 'part', 'item_id').explode('item_id')
j = ex.join(ev, on=['user_id', 'item_id'], how='inner').filter(pl.col('timestamp') < pl.col('tl'))
print(
    'scored named feeds:',
    last.height,
    '| candidate rows of them:',
    ex.height,
    '| rows whose item was ALREADY a candidate in an earlier feed of the same user:',
    j.select('fl', 'item_id').unique().height,
    '| earlier part of that exposure:',
    dict(j.group_by('part').len().iter_rows()),
)
anon = pl.concat([va, te]).filter(pl.col('user_id') == 0)
print(
    'anonymous feeds:',
    anon.height,
    '| identical history arrays shared by >= 2 anonymous feeds (H >= 5):',
    anon.filter(pl.col('history__item_id').list.len() >= 5)
    .with_columns(pl.col('history__item_id').hash().alias('hh'))
    .group_by('hh')
    .len()
    .filter(pl.col('len') > 1)
    .height,
)
