# Linear blend of feed-z-scored model scores; weights by coordinate search on 4 folds, evaluated on the 5th (OOF over folds).
# Usage: python blend_lin.py name1:val.npy:test.npy name2:... ; prints per-model NDCG, OOF blend NDCG, full-val weights; saves blend.
import numpy as np, sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

v = load('val', ['c_off', 'c_tgt', 'user_id'], mmap=False)
t = load('test', ['c_off'], mmap=False)
off = v['c_off']
y = v['c_tgt']
F = len(off) - 1
fi = feed_index(off)
uid = v['user_id'].astype(np.int64)
g = np.where(uid > 0, uid, -(np.arange(F) + 1))
_, gi = np.unique(g, return_inverse=True)
fold = np.random.default_rng(12345).permutation(gi.max() + 1)[gi] % 5


def z(x, off_):
    fi_ = feed_index(off_)
    n = len(off_) - 1
    c = np.diff(off_).astype(np.float64)
    mu = np.bincount(fi_, weights=x, minlength=n) / c
    sd = np.sqrt(np.maximum(np.bincount(fi_, weights=x * x, minlength=n) / c - mu**2, 1e-12))
    return (x - mu[fi_]) / sd[fi_]


names, V, T = [], [], []
for spec in sys.argv[1:]:
    if spec.startswith('--'):
        continue
    n, pv, pt = spec.split(':')
    names.append(n)
    V.append(z(np.load(pv).astype(np.float64), off))
    T.append(z(np.load(pt).astype(np.float64), t['c_off']))
V = np.stack(V, 1)
T = np.stack(T, 1)
for i, n in enumerate(names):
    print(f'{n:12s} {ndcg_feeds(V[:, i], y, off):.5f}')


def fit(mask_feeds):
    rows = mask_feeds[fi]
    # restrict metric to selected feeds by zeroing others' targets -> use per-feed and mean over selected
    w = np.ones(V.shape[1]) / V.shape[1]

    def score(w_):
        per = ndcg_feeds(V @ w_, y, off, return_per_feed=True)
        return np.nanmean(per[mask_feeds])

    best = score(w)
    for it in range(3):
        for j in range(V.shape[1]):
            for d in [-0.3, -0.15, -0.07, 0.07, 0.15, 0.3]:
                w2 = w.copy()
                w2[j] = max(0.0, w2[j] + d)
                if w2.sum() == 0:
                    continue
                s2 = score(w2)
                if s2 > best + 1e-6:
                    best, w = s2, w2
    return w / w.sum(), best


oof = np.zeros(len(y))
for k in range(5):
    w, _ = fit(fold != k)
    r = (fold == k)[fi]
    oof[r] = (V @ w)[r]
per = ndcg_feeds(oof, y, off, return_per_feed=True)
print(f'blend OOF NDCG {np.nanmean(per):.5f}')
w, b = fit(np.ones(F, bool))
print('full-val weights:', dict(zip(names, np.round(w, 3))), f'in-sample {b:.5f}')
tag = os.environ.get('TAG', 'blend')
od = f'./tmp/cup7/out/{tag}'
os.makedirs(od, exist_ok=True)
np.save(f'{od}/val_oof.npy', oof.astype(np.float32))
np.save(f'{od}/test.npy', (T @ w).astype(np.float32))
