import numpy as np, polars as pl, sys, time

D = sys.argv[1]
a = np.load(sys.argv[2])
NB = 64
t0 = time.time()


def age_expr(x):
    u = np.clip(x.astype(np.float64) * NB, 1, NB - 1 - 1e-9)
    k = np.floor(u).astype(int)
    return a[k - 1] + (u - k) * (a[k] - a[k - 1])


its = []
for p in ['train', 'val', 'test']:
    e = (
        pl.scan_parquet(f'{D}/{p}/impressions/*.parquet')
        .select('timestamp', 'item_id', 'f4')
        .explode(['item_id', 'f4'])
        .filter((pl.col('f4') > 1 / NB) & (pl.col('f4') < (NB - 1) / NB))
        .collect()
    )
    c = e['timestamp'].to_numpy() - age_expr(e['f4'].to_numpy())
    its.append(pl.DataFrame({'item_id': e['item_id'], 'c': c}))
    print(p, e.height, f'[{time.time() - t0:.0f}s]', flush=True)
    del e
it = pl.concat(its).group_by('item_id').agg(pl.col('c').median(), pl.col('c').std().alias('sd'), pl.len().alias('n'))
del its
print(
    'items with creation time:',
    it.height,
    '| spread over sightings (n>=2): median sd %.2f s, q95 %.1f s'
    % (it.filter(pl.col('n') >= 2)['sd'].median(), it.filter(pl.col('n') >= 2)['sd'].quantile(0.95)),
    flush=True,
)
v = pl.read_parquet(
    f'{D}/val/impressions/*.parquet',
    columns=['feed_id', 'timestamp', 'item_id', 'target', 'history__item_id', 'history__event_type'],
)
h = (
    v.select(
        'feed_id', 'timestamp', pl.col('history__item_id').alias('item_id'), pl.col('history__event_type').alias('ty')
    )
    .explode(['item_id', 'ty'])
    .drop_nulls()
)
hj = h.join(it.select('item_id', 'c'), on='item_id')
print('val history events with known creation time: %.3f' % (hj.height / h.height))
d = (hj['c'] - hj['timestamp']).to_numpy()
for thr in [0, 600, 3600, 86400]:
    print(f'   history items created > feed_ts + {thr}s: {(d > thr).sum()} events')
cnd = (
    v.select('feed_id', 'item_id', 'target')
    .explode(['item_id', 'target'])
    .join(it.select('item_id', 'c'), on='item_id')
    .sort('c')
)
j = cnd.join_asof(
    hj.select('feed_id', pl.col('c').alias('ch'), pl.col('item_id').alias('hitem')).sort('ch'),
    left_on='c',
    right_on='ch',
    by='feed_id',
    strategy='nearest',
).with_columns((pl.col('c') - pl.col('ch')).abs().alias('hgap'))
base = v['target'].explode().mean()
tot = v['target'].explode().len()
print('val base CTR %.5f' % base)
prev = 0
for ed in [2, 60, 600, 3600, 86400]:
    m = j.filter((pl.col('hgap') >= prev) & (pl.col('hgap') < ed))
    print(
        f'   candidate created within [{prev},{ed}) s of a history item: rows {m.height} ({m.height / tot:.5f}) CTR {m["target"].mean() if m.height else float("nan"):.4f} lift {(m["target"].mean() / base) if m.height else float("nan"):.2f}'
    )
    prev = ed
print(f'done [{time.time() - t0:.0f}s]')
