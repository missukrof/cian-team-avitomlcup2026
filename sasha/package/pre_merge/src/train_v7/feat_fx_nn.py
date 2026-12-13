# Cross-feed item f-statistics as NN inputs (13 cols, float16), density-matched:
#   visible set: train -> the same 2.83% feed mask as feat_xf (test density); val/test -> all feeds of val ∪ test.
#   window: other visible appearances of the same item within ±5 days, own row excluded.
# cols: log1p(n_other), mean f1,f2,f3,f5 of others (0 if none), own-mean residuals (0 if none), d5_next, d5_prev (0 if none),
#       log1p hours to next / since prev (-1 if none)
import numpy as np, sys, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = './tmp/cup7/fx'
os.makedirs(OUT, exist_ok=True)
W = 5 * 86400
FI = [0, 1, 2, 4]


def compute(items, t, f, vis):
    """items, t: per row; f: (N,5); vis: bool per row (row belongs to visible set). Returns (N,13) float16."""
    N = len(items)
    vi = np.flatnonzero(vis)
    key_v = items[vi] * (1 << 32) + t[vi]
    o = np.argsort(key_v, kind='stable')
    kv = key_v[o]
    vrow = vi[o]
    fv = f[vrow][:, FI].astype(np.float64)
    cs = np.vstack([np.zeros((1, 4)), np.cumsum(fv, 0)])  # prefix sums
    X = np.zeros((N, 13), np.float16)
    CH = 20_000_000
    for s in range(0, N, CH):
        e = min(s + CH, N)
        it = items[s:e]
        tt = t[s:e]
        base = it * (1 << 32)
        lo = np.searchsorted(kv, base + np.maximum(tt - W, 0), 'left')
        hi = np.searchsorted(kv, base + tt + W, 'right')
        n = (hi - lo).astype(np.float64)
        sm = cs[hi] - cs[lo]
        own = vis[s:e]
        ff = f[s:e][:, FI].astype(np.float64)
        n_o = n - own
        sm_o = sm - ff * own[:, None]
        has = n_o > 0
        mean = np.where(has[:, None], sm_o / np.maximum(n_o, 1)[:, None], 0.0)
        res = np.where(has[:, None], ff - mean, 0.0)
        X[s:e, 0] = np.log1p(n_o)
        X[s:e, 1:5] = mean
        X[s:e, 5:9] = res
        # next / prev visible appearance strictly after / before (own row excluded by strictness on key)
        lo_t = np.searchsorted(kv, base + tt, 'left')
        hi_t = np.searchsorted(kv, base + tt, 'right')
        nk = np.minimum(hi_t, len(kv) - 1)
        pk = np.maximum(lo_t - 1, 0)
        hn = (hi_t < len(kv)) & ((kv[nk] >> 32) == it) & (((kv[nk] & 0xFFFFFFFF) - tt) <= W)
        hp = (lo_t > 0) & ((kv[pk] >> 32) == it) & ((tt - (kv[pk] & 0xFFFFFFFF)) <= W)
        f5 = f[s:e, 4].astype(np.float64)
        X[s:e, 9] = np.where(hn, f[vrow[nk], 4] - f5, 0.0)
        X[s:e, 10] = np.where(hp, f5 - f[vrow[pk], 4], 0.0)
        X[s:e, 11] = np.where(hn, np.log1p(np.clip((kv[nk] & 0xFFFFFFFF) - tt, 0, None) / 3600.0), -1.0)
        X[s:e, 12] = np.where(hp, np.log1p(np.clip(tt - (kv[pk] & 0xFFFFFFFF), 0, None) / 3600.0), -1.0)
    return X


t0 = time.time()
# val ∪ test
P = {p: load(p, ['c_off', 'c_item', 'c_f', 'ts'], mmap=False) for p in ['val', 'test']}
items = np.concatenate([P[p]['c_item'] for p in ['val', 'test']]).astype(np.int64)
f = np.concatenate([P[p]['c_f'] for p in ['val', 'test']])
t = np.concatenate([np.repeat(P[p]['ts'].astype(np.int64), np.diff(P[p]['c_off'])) for p in ['val', 'test']])
Nv = len(P['val']['c_item'])
Xvt = compute(items, t, f, np.ones(len(items), bool))
np.save(f'{OUT}/val_fx.npy', Xvt[:Nv])
np.save(f'{OUT}/test_fx.npy', Xvt[Nv:])
print(
    'val/test done',
    round(time.time() - t0, 1),
    'coverage n>0 val',
    round(float((Xvt[:Nv, 0] > 0).mean()), 3),
    'test',
    round(float((Xvt[Nv:, 0] > 0).mean()), 3),
    flush=True,
)
# train with thinned visible set
tr = load('train', ['c_off', 'c_item', 'c_f', 'ts'])
off = np.asarray(tr['c_off'])
L = np.diff(off)
vis_feed = np.load('./tmp/cup7/xf/train_vis_mask.npy')
items = np.asarray(tr['c_item']).astype(np.int64)
f = np.asarray(tr['c_f'])
t = np.repeat(np.asarray(tr['ts']).astype(np.int64), L)
vis = np.repeat(vis_feed, L)
Xtr = compute(items, t, f, vis)
np.save(f'{OUT}/train_fx.npy', Xtr)
print('train done', round(time.time() - t0, 1), 'coverage n>0', round(float((Xtr[:, 0] > 0).mean()), 3), flush=True)
os.system(f'cd {OUT} && md5sum train_fx.npy val_fx.npy test_fx.npy > MD5.txt')
