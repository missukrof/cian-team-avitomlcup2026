import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import l5_incr as L5
from lib import rank_in_group, ndcg_feed
from l19_helpers import logit_t

V, y, code = L5.V, L5.y, L5.code
nf = len(V['M'])
n = len(y)
z = L5.base['k7']
rk = len(z) - 0
r = rank_in_group(code, -z)
npos = np.bincount(code, weights=y, minlength=nf)

a = 1.2
b = np.log(npos / np.bincount(code, minlength=nf))
for _ in range(30):
    p = 1 / (1 + np.exp(-(a * z + b[code])))
    b -= (np.bincount(code, p, nf) - npos) / np.maximum(np.bincount(code, p * (1 - p), nf), 1e-9)
p = 1 / (1 + np.exp(-(a * z + b[code])))
print('rank | real CTR | predicted')
for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 20), (20, 50), (50, 400)):
    m = (r >= lo) & (r < hi)
    print(f'  [{lo},{hi}) real {y[m].mean():.4f} pred {p[m].mean():.4f} ratio {y[m].mean() / p[m].mean():.3f}')
F = {}
for f, pref in (('l19_feats.npz', ''), ('l22_seed.npz', 'seed_'), ('l16_feats.npz', 'ev_')):
    zz = np.load(os.path.join(os.environ.get('LEAK_CACHE', 'cache'), f'{f}'))
    for k in zz.files:
        x = zz[k]
        if x.shape[0] == n:
            F[pref + k] = np.nan_to_num(x.astype(np.float64))
for j in range(5):
    F[f'f{j + 1}_raw'] = V['f'][:, j].astype(np.float64)
top = r < 5
zt = z[top]
yt = y[top]
res = []
for k, x in F.items():
    xs = x[top]
    if xs.std() == 0:
        continue
    t, c = logit_t(zt, yt, (xs - xs.mean()) / xs.std())
    res.append((abs(t), k, t))
res.sort(reverse=True)
print('top-5 residual t:', [(k, round(t, 2)) for _, k, t in res[:12]])
L5.W = (-0.3, -0.2, -0.1, -0.05, -0.02, 0.0, 0.02, 0.05, 0.1, 0.2, 0.3)
for _, k, t in res[:5]:
    if abs(_) > 3:
        x = F[k]
        xs = (x - x[top].mean()) / (x[top].std() + 1e-12)
        L5.honest(f'top5-gated {k}', np.where(top, xs, 0.0))
