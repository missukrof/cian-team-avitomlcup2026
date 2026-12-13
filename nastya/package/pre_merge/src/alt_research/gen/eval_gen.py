import argparse, numpy as np, polars as pl
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('run')
ap.add_argument('--data', default=str(Path(__file__).resolve().parents[1] / 'data'))
ap.add_argument('--base', default=str(Path(__file__).resolve().parents[1] / 'interface/base96_val.parquet'))
a = ap.parse_args()
z = np.load(Path(a.run) / 'val_scores.npz')
v = pl.read_parquet(
    str(Path(a.data) / 'val/impressions/*.parquet'), columns=['feed_id', 'timestamp', 'user_id', 'item_id', 'target']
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
assert (e['feed_id'].to_numpy() == z['feed_id']).all(), 'row order mismatch'
b = pl.read_parquet(a.base).select(
    pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').alias('b')
)
j = e.with_row_index('_r').join(b, on=['feed_id', 'item_id'], how='left').sort('_r')
assert j['b'].null_count() == 0
base = j['b'].to_numpy().astype(np.float64)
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


nb = ndcg(base)
zb = zf(base)
nd = lambda s: ndcg(s)[keep].mean()
TG = z['tgrid']


def honest(vv, grid=(0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3)):
    g = {w: ndcg(zb + w * vv) - nb for w in grid}
    reads = []
    for s in range(3):
        uu = np.unique(ukey)
        side = dict(zip(uu, np.random.default_rng(100 + s).random(len(uu)) < 0.5))
        h = np.array([side[u] for u in ukey])
        for sd in (h, ~h):
            w = max(grid, key=lambda w_: g[w_][keep & sd].mean())
            reads.append(g[w][keep & ~sd].mean())
    bw = max(grid, key=lambda w_: g[w_][keep].mean())
    return np.mean(reads), sum(r > 0 for r in reads), bw, g[bw][keep].mean()


Lc, Le, Lt, Ld = (z['L_' + m].astype(np.float64) for m in ['click11', 'exp_rand', 'exp_train', 'deep20'])
print('base', round(nb[keep].mean(), 5))
print('t                      : ' + '  '.join(f'{x:6.2f}' for x in TG))
for nm, s in [
    ('-L_click', -Lc),
    ('-L_exp_rand', -Le),
    ('ratio L_exp-L_click', Le - Lc),
    ('deep L_exp-L_deep', Le - Ld),
    ('prod L_expR-L_expT', Le - Lt),
]:
    print(f'{nm:22s} ' + '  '.join(f'{nd(s[:, k]):.4f}' for k in range(len(TG))))
K = len(TG)
for nm, s in {
    'ratio_all_t': sum(zf(Le[:, k] - Lc[:, k]) for k in range(K)),
    'ratio_low_t': sum(zf(Le[:, k] - Lc[:, k]) for k in range(4)),
    'click_all_t': sum(zf(-Lc[:, k]) for k in range(K)),
    'deep_all_t': sum(zf(Le[:, k] - Ld[:, k]) for k in range(K)),
    'ratio+deep+prod_low_t': sum(
        zf(Le[:, k] - Lc[:, k]) + zf(Le[:, k] - Ld[:, k]) + zf(Le[:, k] - Lt[:, k]) for k in range(4)
    ),
}.items():
    zs = zf(s)
    m, pos, bw, bg = honest(zs)
    print(
        f'{nm:22s} alone {nd(s):.5f} | corr-with-base {np.corrcoef(zs, zb)[0, 1]:.3f} | blend in-sample w {bw} {bg:+.5f} | HONEST {m:+.5f} ({pos}/6)',
        flush=True,
    )
