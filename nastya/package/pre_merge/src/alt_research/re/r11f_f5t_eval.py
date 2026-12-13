import glob, sys, numpy as np, polars as pl

D = 'data'
LAYER = sys.argv[1] if len(sys.argv) > 1 else 'analysis/cache/f5t_val.parquet'
v = pl.concat(
    [
        pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'target'])
        for f in sorted(glob.glob(D + '/val/impressions/*.parquet'))
    ]
).sort('feed_id')
f = (
    v.select('feed_id', 'user_id', 'timestamp', pl.col('item_id').list.len().alias('M'))
    .sort('timestamp', 'feed_id')
    .with_columns(
        ((pl.col('user_id') == 0) | (pl.col('feed_id') == pl.col('feed_id').last().over('user_id'))).alias('keep')
    )
    .sort('feed_id')
)
e = (
    v.select('feed_id', 'item_id', 'target')
    .explode('item_id', 'target')
    .with_columns(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64))
)
fid = f['feed_id'].to_numpy().astype(np.int64)
code = np.searchsorted(fid, e['feed_id'].to_numpy())
n = len(fid)
t = e['target'].to_numpy().astype(np.float64)
keep = f['keep'].to_numpy()
M = f['M'].to_numpy()
cnt = np.bincount(code, minlength=n)
start = np.r_[0, np.cumsum(cnt)[:-1]]
npos = np.bincount(code, t, minlength=n).astype(int)
cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(400) + 2))]
uid = f['user_id'].to_numpy().astype(np.int64)
ukey = np.where(uid == 0, -fid, uid)
fts = f['timestamp'].to_numpy().astype(np.int64)


def ndcg(s):
    o = np.lexsort((np.random.default_rng(0).random(len(code)), -s, code))
    r = np.arange(len(code)) - start[code[o]]
    return np.bincount(code[o], t[o] / np.log2(r + 2), minlength=n) / cs[npos]


def zf(s):
    mu = np.bincount(code, s, minlength=n) / cnt
    sd = np.sqrt(np.maximum(np.bincount(code, (s - mu[code]) ** 2, minlength=n) / cnt, 0))
    return (s - mu[code]) / np.where(sd[code] > 0, sd[code], 1)


def col(path, name):
    b = pl.read_parquet(path).select(
        pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col(name).alias('x')
    )
    j = e.select('feed_id', 'item_id').with_row_index('_r').join(b, on=['feed_id', 'item_id'], how='left').sort('_r')
    assert j['x'].null_count() == 0
    return j['x'].to_numpy().astype(np.float64)


x = col(LAYER, 'score')
cn_ = col(LAYER, 'cov_next') > 0
cp_ = col(LAYER, 'cov_prev') > 0
print(
    f'layer: rows covered by a later appearance {cn_.mean():.3f}, by an earlier one {cp_.mean():.3f} | score sd on covered {x[cn_ | cp_].std():.3f} | CTR by layer score tercile among rows with a later appearance:',
    [
        round(float(t[cn_ & (x > a) & (x <= b)].mean()), 4)
        for a, b in zip([-9, *np.quantile(x[cn_], [1 / 3, 2 / 3])], [*np.quantile(x[cn_], [1 / 3, 2 / 3]), 9])
    ],
)
halves = []
for sd_ in range(3):
    uu = np.unique(ukey)
    side = dict(zip(uu, np.random.default_rng(100 + sd_).random(len(uu)) < 0.5))
    halves.append(np.array([side[u] for u in ukey]))
GRID = (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)
q = np.quantile(fts[keep], [1 / 3, 2 / 3])
third = np.digitize(fts, q)
day = (fts + 10800) // 86400
V = {
    'full layer': x,
    'only rows with a later appearance': x * cn_,
    'only rows without a later appearance (past only)': x * (~cn_),
}
for rg, suf in [('fresh', 'val'), ('pub', 'val_k4'), ('priv', 'val_k7')]:
    zb = zf(col(f'interface/base96_{suf}.parquet', 'score'))
    nb = ndcg(zb)
    print(f'\n== regime {rg}: base {nb[keep].mean():.5f}')
    for nm, xx in V.items():
        g = {w: ndcg(zb + w * xx) - nb for w in GRID}
        reads = []
        picks = []
        for h in halves:
            for sd_ in (h, ~h):
                w = max(GRID, key=lambda w_: g[w_][keep & sd_].mean())
                picks.append(w)
                reads.append(g[w][keep & ~sd_].mean())
        bw = max(GRID, key=lambda w_: g[w_][keep].mean())
        gd = g[bw]
        se = gd[keep].std() / np.sqrt(keep.sum())
        print(
            f'   {nm:48s} HONEST {np.mean(reads):+.5f} ({sum(r_ > 0 for r_ in reads)}/6; picks {picks}) | best w {bw}: {gd[keep].mean():+.5f} ± {se:.5f} | thirds of the period: '
            + ' '.join(f'{gd[keep & (third == k)].mean():+.5f}' for k in range(3))
            + ' | M<=40 / 41-120 / >120: '
            + ' '.join(f'{gd[keep & m_].mean():+.5f}' for m_ in (M <= 40, (M > 40) & (M <= 120), M > 120))
        )
    if rg == 'pub':
        print(
            '   all weights (pub, full layer): '
            + ' '.join(f'w{w}:{(ndcg(zb + w * x) - nb)[keep].mean():+.5f}' for w in GRID)
        )
