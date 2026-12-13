import sys

sys.path.insert(0, 're')
import numpy as np
from stackjudge import *

rg = 'pub'
H2 = H
j10 = member(H + 'e10_results/x/e5j_e10_s80_{}.parquet')
e11j = member(H + 'e11_results/x/e5j_e11_s82_{}.parquet')
LONG = (Mf[code] > 120).astype(float)
S = A[rg] + 0.05 * j10[rg] + 0.2 * LONG * e11j[rg]
zS = zf(S)
nd = ndcg(S)
e8 = member(H + 'e8_results_2026-11-24/x/e5_e8_s80_{}.parquet')[rg]
e9j = member(H + 'e9_results_2026-11-24/x/e5j_e9_s29_{}.parquet')[rg]


def fcorr(a, b):
    za, zb = zf(a), zf(b)
    return float(np.mean(np.bincount(code, za * zb, minlength=n)[keep] / cnt[keep]))


r8, r9 = fcorr(zS, e8), fcorr(zS, e9j)
print(f'within-feed corr alt10~e8 {r8:.3f}, alt10~e9j {r9:.3f}')


def twin(r, seed):

    eps = zf(np.random.default_rng(seed).standard_normal(len(code)))
    return r * zS + np.sqrt(1 - r * r) * eps


n8, n9 = ndcg(e8), ndcg(e9j)
orc = wm(np.maximum(np.maximum(nd, n8), n9) - nd, rg)
res = []
for s in range(5):
    t8, t9 = ndcg(twin(r8, 10 + s)), ndcg(twin(r9, 20 + s))
    res.append((wm(t8 - nd, rg), wm(t9 - nd, rg), wm(np.maximum(np.maximum(nd, t8), t9) - nd, rg)))
res = np.array(res).mean(0)
print(f'real members:  e8 {wm(n8 - nd, rg):+.5f}  e9j {wm(n9 - nd, rg):+.5f}  oracle +{orc:.5f}')
print(f'noise twins:   t8 {res[0]:+.5f}  t9 {res[1]:+.5f}  oracle +{res[2]:.5f}  (mean of 5 seeds)')
print(f'oracle above noise = +{orc - res[2]:.5f}  (upper bound for any per-feed router of these three)')
