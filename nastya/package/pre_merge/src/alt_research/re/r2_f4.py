import numpy as np, polars as pl, scipy.sparse as sp, scipy.sparse.linalg as spl
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / 'analysis/cache'
cols = ['feed_id', 'timestamp', 'item_id', 'f4']
v = pl.concat([pl.read_parquet(str(ROOT / f'data/{p}/impressions/*.parquet'), columns=cols) for p in ['val', 'test']])
e = v.explode(['item_id', 'f4']).sort('item_id', 'timestamp', 'feed_id')
e = e.with_columns(
    pl.col('f4').shift(1).over('item_id').alias('xa'),
    pl.col('timestamp').shift(1).over('item_id').alias('ta'),
    pl.col('feed_id').shift(1).over('item_id').alias('fa'),
)
p = e.filter(pl.col('xa').is_not_null())
print(
    'pairs',
    p.height,
    ' f4 decreased share',
    (p['f4'] < p['xa']).mean(),
    ' equal share',
    (p['f4'] == p['xa']).mean(),
    ' dt==0 share',
    (p['timestamp'] == p['ta']).mean(),
)
xa, xb = p['xa'].to_numpy().astype(np.float64), p['f4'].to_numpy().astype(np.float64)
dt = (p['timestamp'].to_numpy() - p['ta'].to_numpy()).astype(np.float64)
NB = 64
lo, hi = 1 / NB, (NB - 1) / NB
ok = (xa > lo) & (xb < hi) & (xa < hi) & (xb > lo)
print('pairs strictly inside range', ok.sum())


def basis(x):
    u = np.clip(x * NB, 1, NB - 1 - 1e-9)
    k = np.floor(u).astype(int)
    fr = u - k
    n = len(x)
    r = np.arange(n)
    return sp.csr_matrix((np.r_[1 - fr, fr], (np.r_[r, r], np.r_[k - 1, k])), shape=(n, NB - 1))


A = (basis(xb) - basis(xa))[ok]
y = dt[ok]
w = np.ones(len(y))
for it in range(6):
    W = sp.diags(w)
    sol = spl.lsqr(W @ A[:, 1:], w * y, atol=1e-12, btol=1e-12, iter_lim=5000)[0]
    a = np.r_[0, sol]
    res = A @ a - y
    mad = np.median(np.abs(res))
    w = (np.abs(res) < max(6 * mad, 1.0)).astype(float)
    print(
        f'iter {it}: median |res| {mad:.3f} s, kept {w.mean():.3f}, q10/q90 res {np.quantile(res, 0.1):.2f}/{np.quantile(res, 0.9):.2f}'
    )
print('knot ages (days):', np.round(a / 86400, 3)[[0, 1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 60, 61, 62]])
print(
    'monotone knots:',
    (np.diff(a) > 0).all(),
    '| residual quantiles s:',
    np.quantile(res, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).round(2),
)
for nm, m in [('dt<1h', y < 3600), ('1h-1d', (y >= 3600) & (y < 86400)), ('>1d', y >= 86400)]:
    print(
        f'   {nm}: n {m.sum()} median|res| {np.median(np.abs(res[m])):.2f} q95 {np.quantile(np.abs(res[m]), 0.95):.1f}'
    )
ua = np.clip(xa[ok] * NB, 1, NB - 1 - 1e-9).astype(int)
for lo_, hi_ in [(1, 8), (8, 24), (24, 40), (40, 56), (56, 63)]:
    m = (ua >= lo_) & (ua < hi_)
    print(f'   knots {lo_}-{hi_}: n {m.sum()} median|res| {np.median(np.abs(res[m])):.2f}')
np.save(C / 'f4_knots_age_s.npy', a)

pp = p.filter(pl.Series(ok)).with_columns(pl.Series('res', res)).filter(pl.Series(np.abs(res) < 300))
g = (
    pp.group_by('fa', 'feed_id')
    .agg(pl.len().alias('n'), pl.col('res').mean().alias('m'), pl.col('res').std().alias('sd'))
    .filter(pl.col('n') >= 3)
)
print(
    'feed pairs sharing >=3 items:',
    g.height,
    '| median within-pair sd of residual',
    g['sd'].median(),
    '| sd of pair means',
    g['m'].std(),
    '| median |pair mean|',
    g['m'].abs().median(),
)
