import argparse, numpy as np, polars as pl
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('runs', nargs='+')
ap.add_argument('--data', required=True)
ap.add_argument('--iface', required=True)
ap.add_argument('--layer', required=True)
a = ap.parse_args()
D = Path(a.data)
I = Path(a.iface)
v = pl.read_parquet(
    str(D / 'val/impressions/*.parquet'), columns=['feed_id', 'timestamp', 'user_id', 'item_id', 'target']
).sort('feed_id')
f = (
    v.select('feed_id', 'user_id', 'timestamp')
    .sort('timestamp', 'feed_id')
    .with_columns(
        ((pl.col('user_id') == 0) | (pl.col('feed_id') == pl.col('feed_id').last().over('user_id'))).alias('keep')
    )
    .sort('feed_id')
)
e = v.select('feed_id', 'item_id', 'target').explode('item_id', 'target')
fid = f['feed_id'].to_numpy()
code = np.searchsorted(fid, e['feed_id'].to_numpy())
n = len(fid)
t = e['target'].to_numpy().astype(np.float64)
keep = f['keep'].to_numpy()
cnt = np.bincount(code, minlength=n)
start = np.r_[0, np.cumsum(cnt)[:-1]]
npos = np.bincount(code, t, minlength=n).astype(int)
cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(400) + 2))]
uid = f['user_id'].to_numpy().astype(np.int64)
ukey = np.where(uid == 0, -fid.astype(np.int64), uid)


def ndcg(s):
    o = np.lexsort((np.random.default_rng(0).random(len(code)), -s, code))
    r = np.arange(len(code)) - start[code[o]]
    return np.bincount(code[o], t[o] / np.log2(r + 2), minlength=n) / cs[npos]


def zf(s):
    mu = np.bincount(code, s, minlength=n) / cnt
    sd = np.sqrt(np.maximum(np.bincount(code, (s - mu[code]) ** 2, minlength=n) / cnt, 0))
    return (s - mu[code]) / np.where(sd[code] > 0, sd[code], 1)


def col(path):
    b = pl.read_parquet(path).select(
        pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').alias('x')
    )
    j = e.select('feed_id', 'item_id').with_row_index('_r').join(b, on=['feed_id', 'item_id'], how='left').sort('_r')
    assert j['x'].null_count() == 0
    return j['x'].to_numpy().astype(np.float64)


Z = {}
for r in a.runs:
    z = np.load(Path(r) / 'val_scores.npz')
    assert (z['feed_id'] == e['feed_id'].to_numpy()).all()
    Z[Path(r).name] = zf(z['score'].astype(np.float64))
names = list(Z)
ens = zf(np.mean([Z[k] for k in names], 0))
lay = col(a.layer)
print('members:', {k: round(float(ndcg(Z[k])[keep].mean()), 5) for k in names})
print(f'ensemble of {len(names)} alone: {ndcg(ens)[keep].mean():.5f}')
halves = []
for s_ in range(3):
    uu = np.unique(ukey)
    side = dict(zip(uu, np.random.default_rng(100 + s_).random(len(uu)) < 0.5))
    halves.append(np.array([side[u] for u in ukey]))
GRID = (0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3)


def honest(zb, d):
    nb = ndcg(zb)
    g = {w: ndcg(zb + w * d) - nb for w in GRID}
    reads = []
    picks = []
    for h in halves:
        for sd_ in (h, ~h):
            w = max(GRID, key=lambda w_: g[w_][keep & sd_].mean())
            picks.append(w)
            reads.append(g[w][keep & ~sd_].mean())
    bw = max(GRID, key=lambda w_: g[w_][keep].mean())
    return (
        f'HONEST {np.mean(reads):+.5f} ({sum(r_ > 0 for r_ in reads)}/6) picks {picks} | '
        + ' '.join(f'w{w}:{g[w][keep].mean():+.5f}' for w in GRID)
        + f' | se at best {g[bw][keep].std() / np.sqrt(keep.sum()):.5f}'
    )


for rg, suf in [('fresh', 'val'), ('pub', 'val_k4'), ('priv', 'val_k7')]:
    zb = zf(col(I / f'base96_{suf}.parquet'))
    zl = zb + 0.2 * lay
    print(f'\n== {rg}: base {ndcg(zb)[keep].mean():.5f} | base + f5 layer {ndcg(zl)[keep].mean():.5f}')
    print('   ensemble over base:            ', honest(zb, ens))
    print('   ensemble over base + f5 layer: ', honest(zl, ens))
    if len(names) > 1:
        print('   best single member over base:  ', honest(zb, Z[max(names, key=lambda k: ndcg(Z[k])[keep].mean())]))
