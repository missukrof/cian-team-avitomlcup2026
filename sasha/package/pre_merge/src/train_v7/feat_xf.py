# "Neighbour impressions" features (same item shown in OTHER feeds of the same part), density-matched:
#   train rows: visible set = random 2.83% of train feeds (test density ~298 feeds/h vs train ~10540/h);
#   val/test rows: visible set = all feeds of that part.
# Per row (float16): xa_{1,6,24,72}h, xb_{1,6,24,72}h counts in visible set strictly after / before (own feed excluded),
#   log1p hours to next / since previous visible impression (capped 72h, 99 if none), remaining / elapsed hours in part (cap 72).
# Output: ./tmp/cup7/xf/<part>_xf.npy  (N, 12) float16 ; names in xf_names.json
import numpy as np, sys, time, os, json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = './tmp/cup7/xf'
os.makedirs(OUT, exist_ok=True)
names = ['xa1', 'xa6', 'xa24', 'xa72', 'xb1', 'xb6', 'xb24', 'xb72', 'x_next', 'x_prev', 'x_rem', 'x_ela']
json.dump(names, open(f'{OUT}/xf_names.json', 'w'))
W = [3600, 6 * 3600, 24 * 3600, 72 * 3600]


def compute(part, vis_mask, chunk=20_000_000):
    t0 = time.time()
    d = load(part, ['c_off', 'c_item', 'ts'])
    off = np.asarray(d['c_off'])
    F = len(off) - 1
    ts = np.asarray(d['ts']).astype(np.int64)
    L = np.diff(off)
    N = int(off[-1])
    feed_of_row = np.repeat(np.arange(F), L)
    item = np.asarray(d['c_item']).astype(np.int64)
    vr = vis_mask[feed_of_row]
    vk = np.sort(item[vr] * (1 << 32) + ts[feed_of_row[vr]])
    vf_key = None
    print(part, 'rows', N, 'visible rows', int(vr.sum()), round(time.time() - t0, 1), flush=True)
    tmin, tmax = ts.min(), ts.max()
    X = np.zeros((N, len(names)), np.float16)
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        it = item[s:e]
        t = ts[feed_of_row[s:e]]
        base = it * (1 << 32)
        lo_t = np.searchsorted(vk, base + t, 'left')
        hi_t = np.searchsorted(vk, base + t, 'right')
        own = vr[s:e].astype(np.int64)  # own row is in visible set at exactly time t -> inside [lo_t, hi_t)
        for j, w in enumerate(W):
            hi = np.searchsorted(vk, base + t + w, 'right')
            lo = np.searchsorted(vk, base + t - w, 'left')
            X[s:e, j] = hi - hi_t
            X[s:e, 4 + j] = lo_t - lo
        # next / prev visible impression of the same item (strictly after / before t)
        has_next = (hi_t < len(vk)) & ((vk[np.minimum(hi_t, len(vk) - 1)] >> 32) == it)
        tn = (vk[np.minimum(hi_t, len(vk) - 1)] & 0xFFFFFFFF) - t
        X[s:e, 8] = np.where(has_next, np.log1p(np.minimum(tn, 72 * 3600) / 3600.0), 99)
        has_prev = (lo_t > 0) & ((vk[np.maximum(lo_t - 1, 0)] >> 32) == it)
        tp = t - (vk[np.maximum(lo_t - 1, 0)] & 0xFFFFFFFF)
        X[s:e, 9] = np.where(has_prev, np.log1p(np.minimum(tp, 72 * 3600) / 3600.0), 99)
        X[s:e, 10] = np.minimum((tmax - t) / 3600.0, 72)
        X[s:e, 11] = np.minimum((t - tmin) / 3600.0, 72)
        # ties at identical timestamp from other visible feeds are excluded from both sides (rare)
        print(part, 'chunk', s, e, round(time.time() - t0, 1), flush=True)
    np.save(f'{OUT}/{part}_xf.npy', X)
    cov = (X[:, 3] > 0).mean()
    print(
        part,
        'saved; coverage xa72>0',
        round(float(cov), 4),
        'xa24>0',
        round(float((X[:, 2] > 0).mean()), 4),
        round(time.time() - t0, 1),
        flush=True,
    )
    return X


for part in ['val', 'test']:
    F = len(np.load(f'{DATA}/{part}/feed_id.npy', mmap_mode='r'))
    compute(part, np.ones(F, bool))
F = len(np.load(f'{DATA}/train/feed_id.npy', mmap_mode='r'))
vis = np.random.default_rng(2028).random(F) < 0.0283
np.save(f'{OUT}/train_vis_mask.npy', vis)
compute('train', vis)
