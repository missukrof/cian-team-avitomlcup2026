# Attributes of HISTORY items taken from their appearances as candidates anywhere in the data (train + val + test):
# f1 is an almost static item attribute, f4 the age rank, f5 the live score - history events carry none of them, only the content embedding.
# With them the net can compare the candidate's f1 with the f1 of what the user viewed (price-like affinity).
# Output: ./tmp/cup7/hpop6/{part}_hpop.npy  (NE + 1, 6) float16 = the 3 popularity columns of feat_hpop.py + mean f1, mean f4, mean f5 of the item (0 = never a candidate).
# Also prints how static f1 is per item.
import numpy as np, sys, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = './tmp/cup7/hpop6'
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
MAXI = 111_400_000
cnt = np.zeros(MAXI, np.float64)
S = np.zeros((3, MAXI), np.float64)
S2 = np.zeros(MAXI, np.float64)
for part in ['train', 'val', 'test']:
    d = load(part, ['c_item', 'c_f'])
    n = len(d['c_item'])
    for s in range(0, n, 40_000_000):
        it = np.asarray(d['c_item'][s : s + 40_000_000]).astype(np.int64)
        f = np.asarray(d['c_f'][s : s + 40_000_000]).astype(np.float64)
        cnt += np.bincount(it, minlength=MAXI)
        for k, j in enumerate((0, 3, 4)):
            S[k] += np.bincount(it, weights=f[:, j], minlength=MAXI)
        S2 += np.bincount(it, weights=f[:, 0] ** 2, minlength=MAXI)
    print(part, 'accumulated', round(time.time() - t0, 1), flush=True)
cnt[0] = 0
has = cnt > 0
M = np.zeros((3, MAXI), np.float32)
M[:, has] = (S[:, has] / cnt[has]).astype(np.float32)
sd1 = np.sqrt(np.maximum(S2[has] / cnt[has] - (S[0, has] / cnt[has]) ** 2, 0))
multi = cnt[has] >= 5
print(
    f'items seen as candidates: {int(has.sum())}; f1 inside an item (>= 5 appearances): median sd {np.median(sd1[multi]):.5f}, 90% {np.quantile(sd1[multi], 0.9):.5f}, share with sd < 0.01: {float((sd1[multi] < 0.01).mean()):.4f}; '
    f'sd of f1 across items {float(M[0, has].std()):.4f}'
)
for part in ['val', 'test', 'train']:
    P0 = np.load(f'./tmp/cup7/hpop/{part}_hpop.npy')
    NE = EMB_N[part]
    d = load(part, ['c_eidx', 'c_item', 'h_eidx', 'h_item'])
    ti = np.full(NE + 1, -1, np.int64)
    for ke, ki in [('h_eidx', 'h_item'), ('c_eidx', 'c_item')]:
        n = len(d[ke])
        for s in range(0, n, 50_000_000):
            e = np.asarray(d[ke][s : s + 50_000_000]).astype(np.int64)
            it = np.asarray(d[ki][s : s + 50_000_000]).astype(np.int64)
            ok = e >= 0
            ti[e[ok]] = it[ok]
    m = ti > 0
    X = np.zeros((NE + 1, 6), np.float16)
    X[:, :3] = P0
    X[m, 3:] = M[:, ti[m]].T.astype(np.float16)
    np.save(f'{OUT}/{part}_hpop.npy', X)
    he = np.asarray(d['h_eidx'][:20_000_000]).astype(np.int64)
    hv = X[np.where(he < 0, NE, he)].astype(np.float32)
    print(
        f'{part}: history events (first 20M) with item attributes {float((hv[:, 3] > 0).mean()):.4f}; mean f1 {hv[hv[:, 3] > 0, 3].mean():.3f}',
        flush=True,
    )
os.system(f'cd {OUT} && md5sum *_hpop.npy > MD5.txt && cat MD5.txt')
print('done', round(time.time() - t0, 1))
