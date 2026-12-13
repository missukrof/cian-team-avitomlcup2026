import argparse, numpy as np, polars as pl
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--iface', required=True)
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
ts = f['timestamp'].to_numpy()
fday = (ts.astype(np.int64) + 10800) // 86400


def ndcg(s):
    o = np.lexsort((np.random.default_rng(0).random(len(code)), -s, code))
    r = np.arange(len(code)) - start[code[o]]
    return np.bincount(code[o], t[o] / np.log2(r + 2), minlength=n) / cs[npos]


def zf(s):
    mu = np.bincount(code, s, minlength=n) / cnt
    sd = np.sqrt(np.maximum(np.bincount(code, (s - mu[code]) ** 2, minlength=n) / cnt, 0))
    return (s - mu[code]) / np.where(sd[code] > 0, sd[code], 1)


def base(suf):
    b = pl.read_parquet(I / f'base96_{suf}.parquet').select(
        pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').alias('b')
    )
    j = e.with_row_index('_r').join(b, on=['feed_id', 'item_id'], how='left').sort('_r')
    return j['b'].to_numpy().astype(np.float64)


j = (
    e.with_row_index('_r')
    .join(
        pl.read_parquet(I / 'train_item_firstday.parquet')
        .with_columns(((pl.col('timestamp').cast(pl.Int64) + 10800) // 86400).alias('day'))
        .select('item_id', 'day'),
        on='item_id',
        how='left',
    )
    .sort('_r')
)
day = j['day'].fill_null(99999).to_numpy()
halves = []
for s in range(3):
    uu = np.unique(ukey)
    side = dict(zip(uu, np.random.default_rng(100 + s).random(len(uu)) < 0.5))
    halves.append(np.array([side[u] for u in ukey]))
GRID = (-0.3, -0.2, -0.1, -0.05, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
for rg, suf, lastday in [('fresh', 'val', 20715), ('pub', 'val_k4', 20711), ('priv', 'val_k7', 20708)]:
    cold = (day > lastday).astype(np.float64)
    zb = zf(base(suf))
    nb = ndcg(zb)
    g = {c: ndcg(zb + c * cold) - nb for c in GRID}
    reads = []
    picks = []
    for h in halves:
        for sd in (h, ~h):
            c = max(GRID + (0.0,), key=lambda c_: g[c_][keep & sd].mean() if c_ else 0.0)
            picks.append(c)
            reads.append(g[c][keep & ~sd].mean() if c else 0.0)
    ctr_c = (t * cold).sum() / cold.sum()
    ctr_w = (t * (1 - cold)).sum() / (1 - cold).sum()
    print(
        f'== {rg}: cold share {cold.mean():.3f}, CTR cold {ctr_c:.4f} warm {ctr_w:.4f} | '
        + ' '.join(f'c{c:+.2f}:{g[c][keep].mean():+.5f}' for c in GRID)
        + f' | HONEST {np.mean(reads):+.5f} ({sum(r > 0 for r in reads)}/6) picks {picks}'
    )
    for d in sorted(set(fday[keep])):
        print(
            f'     day {d}: ' + ' '.join(f'c{c:+.2f}:{g[c][keep & (fday == d)].mean():+.5f}' for c in (0.1, 0.2, 0.3))
        )
