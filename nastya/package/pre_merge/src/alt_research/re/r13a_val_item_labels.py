import glob, numpy as np, polars as pl

D = 'data'
v = pl.concat(
    [
        pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'target', 'f5'])
        for f in sorted(glob.glob(D + '/val/impressions/*.parquet'))
    ]
).sort('feed_id')
f = (
    v.select('feed_id', 'user_id', 'timestamp')
    .sort('timestamp', 'feed_id')
    .with_columns(
        ((pl.col('user_id') == 0) | (pl.col('feed_id') == pl.col('feed_id').last().over('user_id'))).alias('keep'),
        ((pl.col('timestamp').cast(pl.Int64) + 10800) // 86400).alias('day'),
    )
    .sort('feed_id')
)
e = (
    v.select('feed_id', 'user_id', 'item_id', 'target', 'f5')
    .explode('item_id', 'target', 'f5')
    .join(f.select('feed_id', 'day'), on='feed_id', how='left')
)
A = (
    e.filter(pl.col('day') <= 20719)
    .group_by('item_id')
    .agg(pl.len().alias('shA'), pl.col('target').sum().alias('clA'), pl.col('user_id').first().alias('uA'))
)
te = pl.concat([pl.read_parquet(x, columns=['item_id']) for x in sorted(glob.glob(D + '/test/impressions/*.parquet'))])[
    'item_id'
].explode()
vi = e['item_id'].unique()
print(
    f'test candidate rows whose item was a val candidate: {float(te.is_in(vi).mean()):.4f} | whose item was CLICKED in val: {float(te.is_in(e.filter(pl.col("target") > 0)["item_id"].unique()).mean()):.4f}'
)
B = e.filter(pl.col('day') >= 20720).join(A, on='item_id', how='left')
t = B['target'].to_numpy()
sh = B['shA'].fill_null(0).to_numpy()
cl = B['clA'].fill_null(0).to_numpy()
print(
    f'day-B rows {B.height} | item shown on day A: {np.mean(sh > 0):.4f} | CTR: not shown before {t[sh == 0].mean():.4f}, shown not clicked {t[(sh > 0) & (cl == 0)].mean():.4f} (n={int(((sh > 0) & (cl == 0)).sum())}), clicked on day A {t[cl > 0].mean():.4f} (n={int((cl > 0).sum())}, clicks {int(t[cl > 0].sum())})'
)
f5 = B['f5'].to_numpy()
m = sh > 0
q = np.quantile(f5[m], [1 / 3, 2 / 3])
band = np.digitize(f5, q)
print(
    '   same, inside f5 terciles of shown-before rows (clicked on A vs not):',
    [
        (
            round(float(t[m & (band == k) & (cl > 0)].mean()), 4),
            round(float(t[m & (band == k) & (cl == 0)].mean()), 4),
            int((m & (band == k) & (cl > 0)).sum()),
        )
        for k in range(3)
    ],
)

fidB = np.sort(B['feed_id'].unique().to_numpy())
Bs = B.sort('feed_id')
code = np.searchsorted(fidB, Bs['feed_id'].to_numpy())
n = len(fidB)
t = Bs['target'].to_numpy().astype(float)
cnt = np.bincount(code, minlength=n)
start = np.r_[0, np.cumsum(cnt)[:-1]]
npos = np.bincount(code, t, minlength=n).astype(int)
cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(400) + 2))]
keep = f.filter(pl.col('feed_id').is_in(fidB)).sort('feed_id')['keep'].to_numpy()
uk = (
    f.filter(pl.col('feed_id').is_in(fidB))
    .sort('feed_id')
    .select(
        pl.when(pl.col('user_id') == 0)
        .then(-pl.col('feed_id').cast(pl.Int64))
        .otherwise(pl.col('user_id').cast(pl.Int64))
    )[:, 0]
    .to_numpy()
)


def ndcg(s):
    o = np.lexsort((np.random.default_rng(0).random(len(code)), -s, code))
    r = np.arange(len(code)) - start[code[o]]
    return np.bincount(code[o], t[o] / np.log2(r + 2), minlength=n) / np.maximum(cs[npos], 1e-9)


def zf(s):
    mu = np.bincount(code, s, minlength=n) / cnt
    sd = np.sqrt(np.maximum(np.bincount(code, (s - mu[code]) ** 2, minlength=n) / cnt, 0))
    return (s - mu[code]) / np.where(sd[code] > 0, sd[code], 1)


x_cl = (Bs['clA'].fill_null(0).to_numpy() > 0).astype(float)
x_nc = ((Bs['shA'].fill_null(0).to_numpy() > 0) & (Bs['clA'].fill_null(0).to_numpy() == 0)).astype(float)
halves = []
for s_ in range(3):
    uu = np.unique(uk)
    side = dict(zip(uu, np.random.default_rng(100 + s_).random(len(uu)) < 0.5))
    halves.append(np.array([side[u] for u in uk]))
G = (-0.5, -0.3, -0.15, -0.05, 0.05, 0.15, 0.3, 0.5, 0.8)
for rg, suf in [('fresh', 'val'), ('pub', 'val_k4'), ('priv', 'val_k7')]:
    b = pl.read_parquet(f'interface/base96_{suf}.parquet').select(
        pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').alias('b')
    )
    zb = zf(
        Bs.select('feed_id', 'item_id')
        .with_row_index('_r')
        .join(b, on=['feed_id', 'item_id'], how='left')
        .sort('_r')['b']
        .to_numpy()
        .astype(float)
    )
    nb = ndcg(zb)
    out = []
    for nm, x in [('clicked on day A: +w', x_cl), ('shown, not clicked on day A: +w', x_nc)]:
        g = {w: ndcg(zb + w * x) - nb for w in G}
        reads = []
        for h in halves:
            for sd_ in (h, ~h):
                w = max(G + (0.0,), key=lambda w_: g[w_][keep & sd_].mean() if w_ else 0.0)
                reads.append(g[w][keep & ~sd_].mean() if w else 0.0)
        bw = max(G, key=lambda w_: g[w_][keep].mean())
        out.append(
            f'{nm}: HONEST {np.mean(reads):+.5f} ({sum(r_ > 0 for r_ in reads)}/6), best w {bw}: {g[bw][keep].mean():+.5f}'
        )
    print(f'{rg} (day-B feeds {int(keep.sum())}): ' + ' | '.join(out))
