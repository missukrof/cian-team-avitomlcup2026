import os
import glob, sys, numpy as np, polars as pl

PRE = sys.argv[1]
H = os.environ.get('MAIN_DATA_ROOT', '.') + '/'
SUF = ('val', 'val_k4', 'val_k7')
RG = ('fresh', 'pub', 'priv')
v = pl.concat(
    [
        pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'target'])
        for f in sorted(glob.glob('data/val/impressions/*.parquet'))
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
e = v.select('feed_id', 'item_id', 'target').explode('item_id', 'target')
fid = f['feed_id'].to_numpy()
code = np.searchsorted(fid, e['feed_id'].to_numpy())
n = len(fid)
t = e['target'].to_numpy().astype(float)
keep = f['keep'].to_numpy()
cnt = np.bincount(code, minlength=n)
start = np.r_[0, np.cumsum(cnt)[:-1]]
dayA = f['day'].to_numpy() == f['day'].min()
npos = np.bincount(code, t, minlength=n).astype(int)
cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(400) + 2))]
tie = np.random.default_rng(0).random(len(code))
uid = f['user_id'].to_numpy().astype(np.int64)
ukey = np.where(uid == 0, -fid.astype(np.int64), uid)


def ndcg(x):
    o = np.lexsort((tie, -x, code))
    r = np.arange(len(code)) - start[code[o]]
    return np.bincount(code[o], t[o] / np.log2(r + 2), minlength=n) / cs[npos]


def zf(x):
    mu = np.bincount(code, x, minlength=n) / cnt
    sd = np.sqrt(np.maximum(np.bincount(code, (x - mu[code]) ** 2, minlength=n) / cnt, 0))
    return (x - mu[code]) / np.where(sd[code] > 0, sd[code], 1)


K = e.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64)).with_row_index('_r')


def col(path):
    b = pl.read_parquet(path).select(
        pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col('score').alias('x')
    )
    j = K.join(b, on=['feed_id', 'item_id'], how='left').sort('_r')
    assert j['x'].null_count() == 0, path
    return j['x'].to_numpy().astype(float)


lay = 0.3 * np.maximum(col('deliveries/f5t2/f5t2_val.parquet'), 0)
halves = []
for s_ in range(3):
    uu = np.unique(ukey)
    side = dict(zip(uu, np.random.default_rng(100 + s_).random(len(uu)) < 0.5))
    halves.append(np.array([side[u] for u in ukey]))
G = (0.03, 0.05, 0.1, 0.15, 0.2, 0.3)
ok = True
for rg, suf in zip(RG, SUF):
    zs = zf(col(f'{PRE}_{suf}.parquet'))
    z8 = zf(col(H + f'e8_results_2026-11-24/x/e5_e8_s80_{suf}.parquet'))
    zb = zf(col(f'interface/base96_{suf}.parquet')) + lay
    qs, q8, qb = ndcg(zs), ndcg(z8), ndcg(zb)
    d = (qs - q8)[keep]
    g = {w: ndcg(zb + w * zs) - qb for w in G}
    reads = []
    for h in halves:
        for sd_ in (h, ~h):
            w = max(G, key=lambda w_: g[w_][keep & sd_].mean())
            reads.append(g[w][keep & ~sd_].mean())
    a, b = (qs - q8)[keep & dayA].mean(), (qs - q8)[keep & ~dayA].mean()
    ok = ok and d.mean() >= 0.0005 and a >= 0 and b >= 0 and (rg != 'fresh' or qs[keep].mean() >= 0.3990)
    print(
        f'{rg:5s}: student {qs[keep].mean():.5f} | e8 {q8[keep].mean():.5f} | student - e8 {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f} (day A {a:+.5f} / B {b:+.5f}) | as a member over alt05 {np.mean(reads):+.5f} ({sum(r > 0 for r in reads)}/6)'
    )
print(
    'RULE R1 (single >= 0.3990 on fresh val, gain over e8 >= +0.0005 in every regime, both days >= 0):',
    'PASS' if ok else 'FAIL',
)
