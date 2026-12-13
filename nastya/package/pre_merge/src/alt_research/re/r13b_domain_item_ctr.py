import glob, sys, numpy as np, polars as pl

D, I = sys.argv[1], sys.argv[2]
dom = pl.read_parquet(f'{I}/train_dom.parquet').select(pl.col('feed_id').cast(pl.Int64), 'pc')
parts = {'dom': [], 'all': []}
for fpath in sorted(glob.glob(D + '/train/impressions/*.parquet')):
    x = (
        pl.read_parquet(fpath, columns=['feed_id', 'timestamp', 'item_id', 'target'])
        .with_columns(
            pl.col('feed_id').cast(pl.Int64), ((pl.col('timestamp').cast(pl.Int64) + 10800) // 86400).alias('day')
        )
        .join(dom, on='feed_id', how='left')
    )
    ex = x.explode('item_id', 'target')
    for nm, fr in (('dom', ex.filter(pl.col('pc') > 0.5)), ('all', ex)):
        parts[nm].append(fr.group_by('item_id', 'day').agg(pl.len().alias('n'), pl.col('target').sum().alias('c')))
S = {nm: pl.concat(v).group_by('item_id', 'day').agg(pl.col('n').sum(), pl.col('c').sum()) for nm, v in parts.items()}
del parts
print(
    'random-display train: item-days',
    S['dom'].height,
    'shows',
    int(S['dom']['n'].sum()),
    'clicks',
    int(S['dom']['c'].sum()),
    '| all train clicks',
    int(S['all']['c'].sum()),
    flush=True,
)
v = pl.read_parquet(
    str(D + '/val/impressions/*.parquet'), columns=['feed_id', 'timestamp', 'user_id', 'item_id', 'target']
).sort('feed_id')
f = (
    v.select('feed_id', 'user_id', 'timestamp')
    .sort('timestamp', 'feed_id')
    .with_columns(
        ((pl.col('user_id') == 0) | (pl.col('feed_id') == pl.col('feed_id').last().over('user_id'))).alias('keep')
    )
    .sort('feed_id')
)
e = v.explode('item_id', 'target').with_columns(
    pl.col('timestamp').cast(pl.Int64).alias('ts'), pl.int_range(pl.len()).alias('r')
)
s = (
    e.sort('item_id', 'ts', 'feed_id')
    .with_columns(
        (pl.col('target').cum_sum().over('item_id') - pl.col('target')).alias('vc'),
        pl.int_range(pl.len()).over('item_id').alias('vn'),
        pl.col('ts').shift(1).over('item_id').alias('tp'),
    )
    .sort('r')
)
okp = (s['tp'] < s['ts']).fill_null(False).to_numpy()
vc = np.where(okp, s['vc'].to_numpy(), 0).astype(float)
vn = np.where(okp, s['vn'].to_numpy(), 0).astype(float)
fid = f['feed_id'].to_numpy()
code = np.searchsorted(fid, e['feed_id'].to_numpy())
n = len(fid)
t = e['target'].to_numpy().astype(float)
keep = f['keep'].to_numpy()
cnt = np.bincount(code, minlength=n)
start = np.r_[0, np.cumsum(cnt)[:-1]]
npos = np.bincount(code, t, minlength=n).astype(int)
cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(400) + 2))]
uid = f['user_id'].to_numpy().astype(np.int64)
ukey = np.where(uid == 0, -fid.astype(np.int64), uid)


def ndcg(x):
    o = np.lexsort((np.random.default_rng(0).random(len(code)), -x, code))
    r = np.arange(len(code)) - start[code[o]]
    return np.bincount(code[o], t[o] / np.log2(r + 2), minlength=n) / cs[npos]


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


def stats(nm, lastday):
    a = S[nm].filter(pl.col('day') <= lastday).group_by('item_id').agg(pl.col('n').sum(), pl.col('c').sum())
    j = e.select('item_id').with_row_index('_r').join(a, on='item_id', how='left').sort('_r')
    return j['n'].fill_null(0).to_numpy().astype(float), j['c'].fill_null(0).to_numpy().astype(float)


lay = col(f'{I}/f5t2_val.parquet')
halves = []
for s_ in range(3):
    uu = np.unique(ukey)
    side = dict(zip(uu, np.random.default_rng(100 + s_).random(len(uu)) < 0.5))
    halves.append(np.array([side[u] for u in ukey]))
G = (0.05, 0.1, 0.2, 0.3, 0.5, 0.8)


def honest(zb, x):
    nb = ndcg(zb)
    g = {w: ndcg(zb + w * x) - nb for w in G}
    reads = []
    for h in halves:
        for sd_ in (h, ~h):
            w = max(G + (0.0,), key=lambda w_: g[w_][keep & sd_].mean() if w_ else 0.0)
            reads.append(g[w][keep & ~sd_].mean() if w else 0.0)
    bw = max(G, key=lambda w_: g[w_][keep].mean())
    return f'HONEST {np.mean(reads):+.5f} ({sum(r_ > 0 for r_ in reads)}/6) best w {bw}: {g[bw][keep].mean():+.5f} ± {g[bw][keep].std() / np.sqrt(keep.sum()):.5f}'


A = 20.0
for rg, suf, lastday in [('fresh', 'val', 20715), ('pub', 'val_k4', 20711), ('priv', 'val_k7', 20708)]:
    zb = zf(col(f'{I}/base96_{suf}.parquet'))
    zl = zb + 0.2 * lay
    nd, cd = stats('dom', lastday)
    na, ca = stats('all', lastday)
    p0d = cd.sum() / max(nd.sum(), 1)
    p0a = ca.sum() / max(na.sum(), 1)
    sm = lambda c, n_, p0: np.log((c + A * p0) / (n_ + A)) - np.log(p0)
    print(
        f'\n== {rg} (train days <= {lastday}): val rows with random-display train shows {np.mean(nd > 0):.3f}, with a click there {np.mean(cd > 0):.4f} | CTR on val: clicked there {t[cd > 0].mean():.4f}, shown not clicked {t[(nd > 0) & (cd == 0)].mean():.4f}, never shown {t[nd == 0].mean():.4f}',
        flush=True,
    )
    for nm, x in [
        ('1 flag: clicked in random-display train', (cd > 0).astype(float)),
        ('2 smoothed log-odds, random-display train', sm(cd, nd, p0d)),
        ('3 smoothed log-odds, random-display train + earlier val', sm(cd + vc, nd + vn, p0d)),
        ('4 smoothed log-odds, ALL train feeds (control)', sm(ca, na, p0a)),
        ('5 flag: clicked earlier in val', (vc > 0).astype(float)),
    ]:
        print(f'   {nm:56s} over base: {honest(zb, x)} | over base + f5 layer: {honest(zl, x)}', flush=True)
