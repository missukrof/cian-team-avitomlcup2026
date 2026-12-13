import sys, numpy as np, polars as pl
from pathlib import Path

run, D = sys.argv[1], Path(sys.argv[2])
z = np.load(Path(run) / 'val_scores.npz')
v = pl.read_parquet(
    str(D / 'val/impressions/*.parquet'),
    columns=['feed_id', 'timestamp', 'user_id', 'item_id', 'target', 'history__item_id'],
).sort('feed_id')
f = (
    v.select('feed_id', 'user_id', 'timestamp', pl.col('history__item_id').list.len().alias('H'))
    .sort('timestamp', 'feed_id')
    .with_columns(
        ((pl.col('user_id') == 0) | (pl.col('feed_id') == pl.col('feed_id').last().over('user_id'))).alias('keep')
    )
    .sort('feed_id')
)
e = v.select('feed_id', 'target').explode('target')
fid = f['feed_id'].to_numpy()
code = np.searchsorted(fid, e['feed_id'].to_numpy())
n = len(fid)
t = e['target'].to_numpy().astype(float)
keep = f['keep'].to_numpy()
H = f['H'].to_numpy()
cnt = np.bincount(code, minlength=n)
start = np.r_[0, np.cumsum(cnt)[:-1]]
npos = np.bincount(code, t, minlength=n).astype(int)
cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(400) + 2))]


def ndcg(s):
    o = np.lexsort((np.random.default_rng(0).random(len(code)), -s, code))
    r = np.arange(len(code)) - start[code[o]]
    return np.bincount(code[o], t[o] / np.log2(r + 2), minlength=n) / cs[npos]


def zf(s):
    mu = np.bincount(code, s, minlength=n) / cnt
    sd = np.sqrt(np.maximum(np.bincount(code, (s - mu[code]) ** 2, minlength=n) / cnt, 0))
    return (s - mu[code]) / np.where(sd[code] > 0, sd[code], 1)


L = {k[2:]: z[k].astype(np.float64) for k in z.files if k.startswith('L_')}


def ratio(a, b):
    return sum(zf(L[a][:, k] - L[b][:, k]) for k in range(4))


for nm, s in [
    ('no TTT: exp - click', ratio('exp_rand', 'click11')),
    ('TTT on click only', ratio('exp_rand', 'click11_ttt')),
    ('TTT on both', ratio('exp_rand_ttt', 'click11_ttt')),
    ('TTT deep', ratio('exp_rand', 'deep20_ttt')),
]:
    nd = ndcg(s)
    print(
        f'{nm:22s} NDCG {nd[keep].mean():.5f} | H<=20 {nd[keep & (H <= 20)].mean():.4f} | H 21-255 {nd[keep & (H > 20) & (H < 256)].mean():.4f} | H=256 {nd[keep & (H == 256)].mean():.4f}'
    )
