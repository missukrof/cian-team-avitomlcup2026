# Second dense auxiliary TARGET from the train log (never an input): the click rate of the item in OTHER feeds during the next 6 hours.
# The own click is a 2%-rate label; the near-future click rate of the same item over all users is the same quantity at the item level with far less noise.
#   train_a6y.npy float16: clicks / appearances of the item in (t, t + 6 h] (other feeds, strictly later 128-second buckets); train_a6w.npy float16: min(appearances, 20) / 20 (0 = no target)
# Usage: python feat_auxctr.py -> ./tmp/cup7/auxf5/
import numpy as np, sys, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = './tmp/cup7/auxf5'
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
W = 6 * 3600
tr = load('train', ['c_off', 'c_item', 'ts', 'c_tgt'])
off = np.asarray(tr['c_off'])
L = np.diff(off)
N = int(off[-1])
key = np.asarray(tr['c_item']).astype(np.int64) * (1 << 32) + np.repeat(np.asarray(tr['ts']).astype(np.int64), L)
o = np.argsort(key, kind='stable')
ks = key[o]
yc = np.concatenate([[0.0], np.cumsum(np.asarray(tr['c_tgt']).astype(np.float64)[o])])
print('sorted', round(time.time() - t0, 1), flush=True)
y = np.zeros(N, np.float16)
w = np.zeros(N, np.float16)
CH = 30_000_000
for s in range(0, N, CH):
    k = ks[s : s + CH]
    lo = np.searchsorted(ks, k, 'right')
    hi = np.searchsorted(ks, np.minimum(k + W, (k | 0xFFFFFFFF)), 'right')
    n = (hi - lo).astype(np.float64)
    c = yc[hi] - yc[lo]
    y[o[s : s + CH]] = np.where(n > 0, c / np.maximum(n, 1), 0).astype(np.float16)
    w[o[s : s + CH]] = (np.minimum(n, 20) / 20 * (n >= 2)).astype(np.float16)
np.save(f'{OUT}/train_a6y.npy', y)
np.save(f'{OUT}/train_a6w.npy', w)
t = np.asarray(tr['c_tgt']) > 0
m = w > 0
yy = y.astype(np.float32)
print(
    f'rows {N}; with a target (>= 2 later appearances within 6 h) {m.mean():.4f}; mean target {yy[m].mean():.4f}; mean target after a click {yy[m & t].mean():.4f} vs no click {yy[m & ~t].mean():.4f}; '
    f'share of targets > 0: {float((yy[m] > 0).mean()):.4f}; mean weight {w[m].astype(np.float32).mean():.3f}'
)
os.system(f'cd {OUT} && md5sum train_a6y.npy train_a6w.npy >> MD5.txt')
print('done', round(time.time() - t0, 1))
