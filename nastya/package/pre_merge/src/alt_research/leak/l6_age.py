import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl

from lib import load

V = load('val')
T = load('test')
offT = len(V['M'])
C = pl.DataFrame(
    {
        'g': np.r_[V['code'], T['code'] + offT],
        'it': np.r_[V['item'], T['item']].astype(np.int64),
        'ts': np.r_[np.repeat(V['ts'], V['M']), np.repeat(T['ts'], T['M'])].astype(np.int64),
        'f4': np.r_[V['f'][:, 3], T['f'][:, 3]].astype(np.float64),
    }
)
print('f4 range', C['f4'].min(), C['f4'].max(), 'distinct', C['f4'].n_unique())
q = np.quantile(C['f4'].to_numpy(), np.linspace(0, 1, 11))
print('f4 deciles', np.round(q, 4))

S = (
    C.sort(['it', 'ts'])
    .with_columns(pl.col('ts').shift(-1).over('it').alias('ts2'), pl.col('f4').shift(-1).over('it').alias('f42'))
    .drop_nulls('ts2')
)
S = S.filter(pl.col('ts2') > pl.col('ts'))
print('pairs', S.height)

f4a, f4b, dt = S['f4'].to_numpy(), S['f42'].to_numpy(), (S['ts2'] - S['ts']).to_numpy().astype(np.float64)
knots = np.unique(np.quantile(np.r_[f4a, f4b], np.linspace(0, 1, 121)))
K = len(knots)


def basis(x):
    j = np.clip(np.searchsorted(knots, x) - 1, 0, K - 2)
    t = (x - knots[j]) / (knots[j + 1] - knots[j])
    t = np.clip(t, 0, 1)
    return j, t


from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr

rows, cols, vals = [], [], []
n = len(dt)
for sign, x in ((1.0, f4b), (-1.0, f4a)):
    j, t = basis(x)
    rows += [np.arange(n), np.arange(n)]
    cols += [j, j + 1]
    vals += [sign * (1 - t), sign * t]
Amat = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, K)).tocsr()

w = 1.0 / np.sqrt(1.0 + dt / 3600.0)
sol = lsqr(Amat[:, 1:].multiply(w[:, None]).tocsr(), dt * w, atol=1e-10, btol=1e-10, iter_lim=20000)[0]
g = np.r_[0.0, sol]
res = Amat[:, 1:] @ sol - dt
print('fit: median |res| h', np.median(np.abs(res)) / 3600, ' corr', np.corrcoef(Amat[:, 1:] @ sol, dt)[0, 1])
for kk in range(0, K, 10):
    print(f'  f4={knots[kk]:.4f} -> age {g[kk] / 3600:9.2f} h ({g[kk] / 86400:7.2f} d)')
np.savez(os.path.join(os.environ.get('LEAK_CACHE', 'cache'), 'f4_age_map.npz'), knots=knots, g=g)


j, t = basis(C['f4'].to_numpy())
age = g[j] * (1 - t) + g[j + 1] * t
created = C['ts'].to_numpy() - age
r = np.random.default_rng(0).choice(len(created), 200000, replace=False)
from scipy.stats import spearmanr

print('spearman(item_id, created)', spearmanr(C['it'].to_numpy()[r], created[r])[0])

known = pl.DataFrame({'it': C['it'], 'cr': created}).group_by('it').agg(pl.col('cr').median())
for nm, D in (('val', V), ('test', T)):
    hit = np.isin(D['h_item'], known['it'].to_numpy())
    pos = np.arange(len(D['h_item'])) - np.repeat(D['hoff'][:-1], D['H'])
    print(
        f'{nm}: history events with known creation time {hit.mean():.3f}; among newest 5 events {hit[pos < 5].mean():.3f}'
    )
