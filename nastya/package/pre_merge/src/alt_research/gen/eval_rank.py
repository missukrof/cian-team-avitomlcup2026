import argparse, numpy as np, polars as pl
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('run')
ap.add_argument('--data', required=True)
ap.add_argument('--iface', required=True)
ap.add_argument('--key', default='score')
ap.add_argument('--file', default='val_scores.npz')
a = ap.parse_args()
z = np.load(Path(a.run) / a.file)
D = Path(a.data)
v = pl.read_parquet(
    str(D / 'val/impressions/*.parquet'),
    columns=['feed_id', 'timestamp', 'user_id', 'item_id', 'target', 'history__item_id'],
).sort('feed_id')
f = (
    v.select(
        'feed_id',
        'user_id',
        'timestamp',
        pl.col('history__item_id').list.len().alias('H'),
        pl.col('item_id').list.len().alias('M'),
    )
    .sort('timestamp', 'feed_id')
    .with_columns(
        ((pl.col('user_id') == 0) | (pl.col('feed_id') == pl.col('feed_id').last().over('user_id'))).alias('keep')
    )
    .sort('feed_id')
)
e = v.select('feed_id', 'item_id', 'target').explode('item_id', 'target')
assert (e['feed_id'].to_numpy() == z['feed_id']).all(), 'row order mismatch'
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


def base(suf):
    b = pl.read_parquet(Path(a.iface) / f'base96_{suf}.parquet').select(
        pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').alias('b')
    )
    j = e.with_row_index('_r').join(b, on=['feed_id', 'item_id'], how='left').sort('_r')
    assert j['b'].null_count() == 0
    return j['b'].to_numpy().astype(np.float64)


halves = []
for s in range(3):
    uu = np.unique(ukey)
    side = dict(zip(uu, np.random.default_rng(100 + s).random(len(uu)) < 0.5))
    halves.append(np.array([side[u] for u in ukey]))
m = z[a.key].astype(np.float64)
zm = zf(m)
nm = ndcg(m)
GRID = (0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)
cp = Path(a.iface) / 'train_items.npy'
if not cp.exists():
    np.save(
        cp,
        pl.scan_parquet(str(D / 'train/impressions/*.parquet'))
        .select(pl.col('item_id').explode().unique())
        .collect()['item_id']
        .to_numpy(),
    )
cold = ~np.isin(e['item_id'].to_numpy(), np.load(cp))
cshare = np.bincount(code, cold, minlength=n) / cnt
poscold = np.bincount(code, cold * t, minlength=n) > 0
M = f['M'].to_numpy()
H = f['H'].to_numpy()
seg = {
    'all': np.ones(n, bool),
    'M<=40': M <= 40,
    'M41-120': (M > 40) & (M <= 120),
    'M>120': M > 120,
    'H<=20': H <= 20,
    'H21-255': (H > 20) & (H < 256),
    'H=256': H == 256,
    'anon': uid == 0,
    'cold<20%': cshare < 0.2,
    'cold20-45%': (cshare >= 0.2) & (cshare < 0.45),
    'cold>=45%': cshare >= 0.45,
    'click on cold item': poscold,
    'click on warm only': ~poscold,
}
for rg, suf in [('fresh', 'val'), ('pub', 'val_k4'), ('priv', 'val_k7')]:
    zb = zf(base(suf))
    nb = ndcg(zb)
    g = {w: ndcg(zb + w * zm) - nb for w in GRID}
    reads = []
    for h in halves:
        for sd in (h, ~h):
            w = max(GRID, key=lambda w_: g[w_][keep & sd].mean())
            reads.append(g[w][keep & ~sd].mean())
    bw = max(GRID, key=lambda w_: g[w_][keep].mean())
    if rg == 'fresh':
        df = pl.DataFrame({'c': code, 'x': zm, 'y': zb}).with_columns(
            pl.col('x').rank().over('c'), pl.col('y').rank().over('c')
        )
        rho = df.group_by('c').agg(pl.corr('x', 'y')).drop_nulls()['x'].mean()
        print(
            f'model alone {nm[keep].mean():.5f} | base {nb[keep].mean():.5f} | per-feed rank corr with base {rho:.3f}'
        )
    print(
        f'== {rg}: '
        + ' '.join(f'w{w}:{g[w][keep].mean():+.5f}' for w in GRID)
        + f' | HONEST {np.mean(reads):+.5f} ({sum(r > 0 for r in reads)}/6)'
    )
    if rg in ('fresh', 'priv'):
        print(
            f'   segments ({rg}; share | model alone | base | gain at w={bw}): '
            + ' | '.join(
                f'{k} {(keep & s_).sum() / keep.sum():.0%} {nm[keep & s_].mean():.3f} {nb[keep & s_].mean():.3f} {g[bw][keep & s_].mean():+.4f}'
                for k, s_ in seg.items()
            )
        )
