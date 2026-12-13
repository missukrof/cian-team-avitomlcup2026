import glob, sys, json, numpy as np, polars as pl

D, I = sys.argv[1], sys.argv[2]
v = pl.concat(
    [
        pl.read_parquet(
            f,
            columns=[
                'feed_id',
                'user_id',
                'timestamp',
                'item_id',
                'item_id__embedding_idx',
                'category_id',
                'target',
                'history__item_id',
            ],
        )
        for f in sorted(glob.glob(f'{D}/val/impressions/*.parquet'))
    ]
).sort('feed_id')
f = (
    v.select('feed_id', 'user_id', 'timestamp')
    .sort('timestamp', 'feed_id')
    .with_columns(
        ((pl.col('user_id') == 0) | (pl.col('feed_id') == pl.col('feed_id').last().over('user_id'))).alias('keep')
    )
    .sort('feed_id')
)
users = v.filter(pl.col('user_id') > 0)['user_id'].unique()
tr = []
for p in sorted(glob.glob(f'{D}/train/impressions/*.parquet')):
    x = pl.read_parquet(
        p,
        columns=[
            'user_id',
            'history__item_id',
            'history__item_id__embedding_idx',
            'history__category_id',
            'history__event_type',
        ],
    ).filter(pl.col('user_id').is_in(users))
    if x.height:
        tr.append(
            x.explode(
                'history__item_id', 'history__item_id__embedding_idx', 'history__category_id', 'history__event_type'
            ).drop_nulls('history__item_id')
        )
pool = (
    pl.concat(tr)
    .group_by('user_id', 'history__item_id')
    .agg(
        pl.col('history__item_id__embedding_idx').max().alias('e'),
        pl.col('history__category_id').first().alias('c'),
        pl.col('history__event_type').min().alias('t'),
    )
)
vis = (
    v.filter(pl.col('user_id') > 0)
    .select('user_id', pl.col('history__item_id').alias('history__item_id'))
    .explode('history__item_id')
    .drop_nulls()
    .unique()
    .with_columns(pl.lit(1).alias('vis'))
)
ext = pool.join(vis, on=['user_id', 'history__item_id'], how='left').filter(
    pl.col('vis').is_null() & (pl.col('e') >= 0)
)
print('recovered (user, item) pairs with a vector:', ext.height, 'users:', ext['user_id'].n_unique(), flush=True)
nt = json.loads(open(f'{D}/train/item_embeddings/data.meta').read())['shape'][0]
Et = np.memmap(f'{D}/train/item_embeddings/data.memmap', dtype=np.int8, mode='r', shape=(nt, 128))
Ev = np.fromfile(f'{D}/val/item_embeddings/data.memmap', dtype=np.int8).reshape(-1, 128)
ei = ext['e'].to_numpy().astype(np.int64)
o = np.argsort(ei)
X = np.empty((len(ei), 128), np.int8)
X[o] = Et[ei[o]]
eu = ext['user_id'].to_numpy()
ec = ext['c'].to_numpy()
so = np.argsort(eu, kind='stable')
eu_s = eu[so]
ub, us = np.unique(eu_s, return_index=True)
ue = np.r_[us[1:], len(eu_s)]
loc = {int(u): (a, b) for u, a, b in zip(ub, us, ue)}
e = v.select('feed_id', 'user_id', 'item_id', 'item_id__embedding_idx', 'category_id', 'target').explode(
    'item_id', 'item_id__embedding_idx', 'category_id', 'target'
)
fid = f['feed_id'].to_numpy()
code = np.searchsorted(fid, e['feed_id'].to_numpy())
n = len(fid)
t = e['target'].to_numpy().astype(float)
keep = f['keep'].to_numpy()
cnt = np.bincount(code, minlength=n)
start = np.r_[0, np.cumsum(cnt)[:-1]]
npos = np.bincount(code, t, minlength=n).astype(int)
cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(400) + 2))]
fu = f['user_id'].to_numpy()
ci = e['item_id__embedding_idx'].to_numpy().astype(np.int64)
cc = e['category_id'].to_numpy()
mx = np.zeros(len(code))
t3 = np.zeros(len(code))
sc_ = np.zeros(len(code))
n9 = np.zeros(len(code))
cov = np.zeros(n, bool)
for i in range(n):
    if not keep[i] or int(fu[i]) not in loc:
        continue
    a, b = loc[int(fu[i])]
    rows = so[a:b]
    if len(rows) < 3:
        continue
    sl = slice(start[i], start[i] + cnt[i])
    C = Ev[np.maximum(ci[sl], 0)].astype(np.float32) / 256.0
    S = C @ (X[rows].astype(np.float32).T / 256.0)
    S[ci[sl] < 0] = 0
    mx[sl] = S.max(1)
    t3[sl] = np.sort(S, 1)[:, -3:].mean(1)
    n9[sl] = (S > 0.9).sum(1)
    sc_[sl] = (cc[sl][:, None] == ec[rows][None, :]).mean(1)
    cov[i] = True
print(f'covered scored feeds: {cov.sum()} of {keep.sum()} ({cov.sum() / keep.sum():.3f})', flush=True)
uid = fu.astype(np.int64)
ukey = np.where(uid == 0, -fid.astype(np.int64), uid)


def ndcg(x):
    o_ = np.lexsort((np.random.default_rng(0).random(len(code)), -x, code))
    r = np.arange(len(code)) - start[code[o_]]
    return np.bincount(code[o_], t[o_] / np.log2(r + 2), minlength=n) / cs[npos]


def zf(x):
    mu = np.bincount(code, x, minlength=n) / cnt
    sd = np.sqrt(np.maximum(np.bincount(code, (x - mu[code]) ** 2, minlength=n) / cnt, 0))
    return (x - mu[code]) / np.where(sd[code] > 0, sd[code], 1)


def col(path):
    b = pl.read_parquet(path).select(
        pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').alias('x')
    )
    return (
        e.select('feed_id', 'item_id')
        .with_row_index('_r')
        .join(b, on=['feed_id', 'item_id'], how='left')
        .sort('_r')['x']
        .to_numpy()
        .astype(float)
    )


def auc(x):
    m = cov[code]
    d = (
        pl.DataFrame({'c': code[m], 'x': x[m], 't': t[m]})
        .with_columns(
            pl.col('x').rank().over('c').alias('r'),
            pl.len().over('c').alias('n'),
            pl.col('t').sum().over('c').alias('p'),
        )
        .filter((pl.col('p') > 0) & (pl.col('p') < pl.col('n')))
    )
    g = d.group_by('c').agg(
        ((pl.col('r') * pl.col('t')).sum() - pl.col('p').first() * (pl.col('p').first() + 1) / 2)
        / (pl.col('p').first() * (pl.col('n').first() - pl.col('p').first()))
    )
    return float(g[:, 1].mean())


F = {
    'max cosine to recovered items': mx,
    'mean of 3 nearest recovered': t3,
    'share of recovered in the same category': sc_,
    'count of recovered with cosine > 0.9': n9,
}
print('within-feed AUC on covered feeds: ' + ' | '.join(f'{k}: {auc(x):.4f}' for k, x in F.items()), flush=True)
lay = np.maximum(col(f'{I}/f5t2_val.parquet'), 0)
halves = []
for s_ in range(3):
    uu = np.unique(ukey)
    side = dict(zip(uu, np.random.default_rng(100 + s_).random(len(uu)) < 0.5))
    halves.append(np.array([side[u] for u in ukey]))
G = (-0.1, -0.05, -0.03, 0.03, 0.05, 0.1, 0.15, 0.2)
for rg, suf in [('fresh', 'val'), ('pub', 'val_k4'), ('priv', 'val_k7')]:
    z0 = zf(col(f'{I}/base96_{suf}.parquet')) + 0.3 * lay
    n0 = ndcg(z0)
    print(
        f'== {rg}: recipe {n0[keep].mean():.5f}; on covered feeds {n0[keep & cov].mean():.5f}, on the rest {n0[keep & ~cov].mean():.5f}'
    )
    for k, x in F.items():
        zx = zf(x) * cov[code]
        g = {w: ndcg(z0 + w * zx) - n0 for w in G}
        reads = []
        for h in halves:
            for sd_ in (h, ~h):
                w = max(G + (0.0,), key=lambda w_: g[w_][keep & sd_].mean() if w_ else 0.0)
                reads.append(g[w][keep & ~sd_].mean() if w else 0.0)
        bw = max(G, key=lambda w_: g[w_][keep].mean())
        print(
            f'   {k:42s} HONEST {np.mean(reads):+.5f} ({sum(r_ > 0 for r_ in reads)}/6) | best w {bw}: {g[bw][keep].mean():+.5f} (on covered feeds {g[bw][keep & cov].mean():+.5f})',
            flush=True,
        )
