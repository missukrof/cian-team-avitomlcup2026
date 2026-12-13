import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import l5_incr as L5
from lib import ndcg_feed

V, y, code = L5.V, L5.y, L5.code
nf = len(V['M'])
n = len(y)
z = L5.base['k7']
sc = L5.scored
npos = np.bincount(code, weights=y, minlength=nf).astype(int)
rng = np.random.default_rng(1)


def sim(a, reps=5):
    out = []
    for _ in range(reps):
        g = a * z - np.log(-np.log(rng.random(n)))
        o = np.lexsort((-g, code))
        cs = code[o]
        start = np.r_[0, np.flatnonzero(cs[1:] != cs[:-1]) + 1]
        cnt = np.diff(np.r_[start, n])
        pos = np.arange(n) - np.repeat(start, cnt)
        ys = np.zeros(n, np.int64)
        ys[o[pos < npos[cs]]] = 1
        out.append(ndcg_feed(code, ys, z)[sc].mean())
    return np.mean(out), np.std(out)


real = ndcg_feed(code, y, z)[sc].mean()
print(f'real {real:.5f}')
for a in (0.8, 1.0, 1.1, 1.2, 1.3, 1.4, 1.6):
    m, s = sim(a)
    print(f'truth slope {a}: simulated NDCG {m:.5f} ± {s:.5f}')
