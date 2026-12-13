import glob, sys, numpy as np, polars as pl

D = sys.argv[1]
tf = sorted(glob.glob(D + '/train/impressions/*.parquet'))[::4]
e = pl.concat(
    [
        pl.read_parquet(f, columns=['user_id', 'timestamp', 'item_id', 'f4', 'f5', 'target']).explode(
            'item_id', 'f4', 'f5', 'target'
        )
        for f in tf
    ]
).with_columns(pl.col('timestamp').cast(pl.Int64).alias('ts'))
print(
    'train sample rows',
    e.height,
    '| f5 floor value share',
    round(float((e['f5'] == e['f5'].min()).mean()), 4),
    '| distinct f5 values (sample of 5M):',
    e['f5'].head(5_000_000).n_unique(),
    flush=True,
)
s = e.sort('item_id', 'ts').with_columns(
    pl.col('f5').shift(-1).over('item_id').alias('f5n'),
    pl.col('ts').shift(-1).over('item_id').alias('tsn'),
    pl.col('user_id').shift(-1).over('item_id').alias('un'),
)
p = s.filter(
    pl.col('tsn').is_not_null()
    & (pl.col('tsn') > pl.col('ts'))
    & ((pl.col('un') != pl.col('user_id')) | (pl.col('user_id') == 0))
).with_columns((pl.col('tsn') - pl.col('ts')).alias('dt'), (pl.col('f5n') - pl.col('f5')).alias('d'))
print("pairs (next appearance in another user's feed, later time):", p.height, flush=True)


def tab(x, nm):
    c = x.filter(pl.col('target') > 0)
    o = x.filter(pl.col('target') == 0)
    if c.height < 200:
        return
    f = lambda y: (float((y['d'] > 0).mean()), float((y['d'] < 0).mean()), float(y['d'].mean()))
    a, b = f(c), f(o)
    print(
        f'   {nm:28s} clicks {c.height:8d} | after click: up {a[0]:.3f} down {a[1]:.3f} mean {a[2]:+.5f} | no click: up {b[0]:.3f} down {b[1]:.3f} mean {b[2]:+.5f} | lift of P(up) {a[0] / max(b[0], 1e-9):.2f}, difference of means {a[2] - b[2]:+.5f}',
        flush=True,
    )


print('(1a) by gap to the next appearance:')
for lo, hi in [
    (128, 129),
    (256, 600),
    (600, 1800),
    (1800, 3600),
    (3600, 7200),
    (7200, 21600),
    (21600, 86400),
    (86400, 3 * 86400),
    (3 * 86400, 10**9),
]:
    tab(
        p.filter((pl.col('dt') >= lo) & (pl.col('dt') < hi)),
        f'gap {lo / 60:.0f}-{hi / 60 if hi < 10**8 else float("inf"):.0f} min',
    )
q = p.filter((pl.col('dt') >= 600) & (pl.col('dt') < 7200))
lo5 = e['f5'].min()
print('(1b) gap 10-120 min, by f5 level now:')
qs = q['f5'].quantile(0.5)
tab(q.filter(pl.col('f5') == lo5), 'f5 at the floor')
tab(q.filter((pl.col('f5') > lo5) & (pl.col('f5') <= qs)), 'f5 low (above floor)')
tab(q.filter(pl.col('f5') > qs), 'f5 high')
print('(1c) gap 10-120 min, by item age (f4):')
for lo, hi in [(0, 0.15), (0.15, 0.4), (0.4, 0.7), (0.7, 1.01)]:
    tab(q.filter((pl.col('f4') >= lo) & (pl.col('f4') < hi)), f'f4 {lo}-{hi}')
print(
    '(1d) same timestamp, different users: f5 identical share',
    round(
        float(
            s.filter((pl.col('tsn') == pl.col('ts')) & (pl.col('un') != pl.col('user_id')))
            .select((pl.col('f5n') == pl.col('f5')).mean())
            .item()
        ),
        4,
    ),
)
del e, s, p, q

import json

mp = (
    pl.concat(
        [
            pl.read_parquet(f, columns=['item_id', 'item_id__embedding_idx'])
            .explode('item_id', 'item_id__embedding_idx')
            .unique()
            for f in sorted(glob.glob(D + '/train/impressions/*.parquet'))
        ]
    )
    .unique()
    .rename({'item_id__embedding_idx': 'te'})
)
v = (
    pl.concat(
        [
            pl.read_parquet(f, columns=['feed_id', 'item_id', 'item_id__embedding_idx', 'target'])
            for f in sorted(glob.glob(D + '/val/impressions/*.parquet'))
        ]
    )
    .explode('item_id', 'item_id__embedding_idx', 'target')
    .rename({'item_id__embedding_idx': 've'})
)
j = v.join(mp, on='item_id', how='left')
both = j.filter(pl.col('te').is_not_null() & (pl.col('te') >= 0) & (pl.col('ve') >= 0))
print(
    '\n(2) val candidate rows',
    v.height,
    '| item also a train candidate with vectors in both tables:',
    both.height,
    flush=True,
)
nt = json.loads(open(D + '/train/item_embeddings/data.meta').read())['shape'][0]
nv = json.loads(open(D + '/val/item_embeddings/data.meta').read())['shape'][0]
Et = np.memmap(D + '/train/item_embeddings/data.memmap', dtype=np.int8, mode='r', shape=(nt, 128))
Ev = np.fromfile(D + '/val/item_embeddings/data.memmap', dtype=np.int8).reshape(nv, 128)
ti = both['te'].to_numpy().astype(np.int64)
o = np.argsort(ti)
a = np.empty((len(ti), 128), np.int8)
a[o] = Et[ti[o]]
b = Ev[both['ve'].to_numpy().astype(np.int64)]
same = (a == b).all(1)
cos = (a.astype(np.float32) * b.astype(np.float32)).sum(1) / 65536.0
mx = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(1)
t = both['target'].to_numpy()
print(
    f'   identical bytes {same.mean():.3f} | changed by at most 1 unit per coordinate {((~same) & (mx <= 1)).mean():.3f} | larger change {(mx > 1).mean():.3f} | cosine < 0.98: {(cos < 0.98).mean():.4f}, < 0.9: {(cos < 0.9).mean():.4f}'
)
for nm, m in [
    ('identical', same),
    ('jitter (<= 1 unit)', (~same) & (mx <= 1)),
    ('moderate change, cos >= 0.98', (mx > 1) & (cos >= 0.98)),
    ('edit, cos < 0.98', cos < 0.98),
    ('strong edit, cos < 0.9', cos < 0.9),
]:
    print(f'   {nm:30s} rows {int(m.sum()):8d} CTR {t[m].mean():.4f}')
print(
    f'   val candidates not seen as train candidates: CTR {j.filter(pl.col("te").is_null())["target"].mean():.4f} (rows {j.filter(pl.col("te").is_null()).height}); seen: {both["target"].mean():.4f}'
)
