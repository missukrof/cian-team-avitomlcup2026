"""Forecast of public/private NDCG for a blend: val per-feed NDCG reweighted to the feed-size (M) distribution of the
early 30% / late 70% of test feeds by time.  usage: python forecast.py <blend.val.parquet>"""

import sys, numpy as np, polars as pl

try:
    from cup import load_part, ndcg_flat
except ImportError:  # machine without torch
    from cupnp import load_part, ndcg_flat
D = './tmp/cup2/data'
v = load_part(D, 'val')
t = load_part(D, 'test')
off = v['c_off']
y = np.asarray(v['c_target'])
s = pl.read_parquet(sys.argv[1])['score'].to_numpy()
nd = ndcg_flat(s, y, off)
M = np.diff(off)
tM = np.diff(t['c_off'])
o = np.argsort(t['ts'], kind='stable')
pub = np.zeros(len(tM), bool)
pub[o[: int(0.3 * len(tM))]] = True
bins = np.array([5, 8, 11, 16, 21, 31, 41, 51, 71, 91, 111, 131, 161, 191, 221, 251, 281, 301])
hv = np.histogram(M, bins)[0] / len(M)
day = (v['ts'].astype(np.int64) + 3 * 3600) // 86400
early = day <= day.min() + 1
print(
    f'val: all {nd.mean():.5f}  early day {nd[early].mean():.5f}  late day {nd[~early].mean():.5f}  se {nd.std() / np.sqrt(len(nd)):.4f}'
)
rng = np.random.default_rng(0)
for name, m in [('public (early 30% of test)', pub), ('private (late 70%)', ~pub)]:
    ht = np.histogram(tM[m], bins)[0] / m.sum()
    w = (ht / np.maximum(hv, 1e-9))[np.clip(np.digitize(M, bins) - 1, 0, len(bins) - 2)]
    est = (nd * w).sum() / w.sum()
    bs = []
    for _ in range(300):
        i = rng.integers(0, len(nd), len(nd))
        bs.append((nd[i] * w[i]).sum() / w[i].sum())
    n_eff = m.sum()
    se = np.std(bs) * np.sqrt(1 + len(nd) / n_eff)  # val sampling noise + test sampling noise
    print(
        f'{name}: mean M {tM[m].mean():.1f} (val {M.mean():.1f}) -> forecast {est:.4f} +- {se:.4f} (1 sigma, same NDCG-given-M assumed)'
    )
