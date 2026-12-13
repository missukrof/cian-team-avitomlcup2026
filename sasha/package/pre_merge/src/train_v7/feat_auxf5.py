# Auxiliary TARGET for training (never an input): does the item's live score f5 rise by its next appearance in the dense train log?
# f5 goes up after clicks (x85: P(up at the next appearance) is 2.3-2.8 times higher after a click), so "f5 rises next" is a dense, item-level
# label of "this item is about to be engaged with" - a relative of the click label that exists for most rows, not for 2% of them.
# For every train row: the first appearance of the same item with a strictly later timestamp (time is in 128-second buckets), within 24 h.
#   train_a5c.npy int8: 0 no such appearance, 1 f5 lower, 2 f5 the same, 3 f5 higher;   train_a5g.npy float16: log1p(gap in hours)
# Usage: python feat_auxf5.py   -> ./tmp/cup7/auxf5/
import numpy as np, sys, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = os.environ.get('CUP7_A5', './data/cup7/auxf5')
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
tr = load('train', ['c_off', 'c_item', 'c_f', 'ts', 'c_tgt'])
off = np.asarray(tr['c_off'])
L = np.diff(off)
N = int(off[-1])
item = np.asarray(tr['c_item']).astype(np.int64)
t = np.repeat(np.asarray(tr['ts']).astype(np.int64), L)
f5 = np.asarray(tr['c_f'][:, 4]).astype(np.float32)
key = item * (1 << 32) + t
del item
o = np.argsort(key, kind='stable')
ks = key[o]
del key
print('sorted', round(time.time() - t0, 1), flush=True)
newg = np.ones(N, bool)
newg[1:] = ks[1:] != ks[:-1]
gid = np.cumsum(newg) - 1
gstart = np.flatnonzero(newg)
G = len(gstart)
gitem = ks[gstart] >> 32
gts = ks[gstart] & 0xFFFFFFFF
# mean f5 of the group (rows of one item in one 128-second bucket)
gf = np.bincount(gid, weights=f5[o], minlength=G) / np.bincount(gid, minlength=G)
has = np.zeros(G, bool)
has[:-1] = (gitem[1:] == gitem[:-1]) & ((gts[1:] - gts[:-1]) <= 86400)
gap = np.zeros(G, np.float32)
gap[:-1] = (gts[1:] - gts[:-1]) / 3600.0
nf = np.zeros(G, np.float32)
nf[:-1] = gf[1:]
d = nf[gid] - f5[o]
cls = np.where(~has[gid], 0, np.where(d > 1e-4, 3, np.where(d < -1e-4, 1, 2))).astype(np.int8)
a5c = np.zeros(N, np.int8)
a5c[o] = cls
a5g = np.zeros(N, np.float16)
a5g[o] = np.where(has[gid], np.log1p(gap[gid]), 0).astype(np.float16)
np.save(f'{OUT}/train_a5c.npy', a5c)
np.save(f'{OUT}/train_a5g.npy', a5g)
y = np.asarray(tr['c_tgt']) > 0
m = a5c > 0
print(
    f'rows {N}; with a next appearance within 24 h {m.mean():.4f}; classes down/same/up among them: {[round(float((a5c[m] == k).mean()), 4) for k in (1, 2, 3)]}'
)
print(
    f'P(up | click) {float((a5c[m & y] == 3).mean()):.4f} (n={int((m & y).sum())}) vs P(up | no click) {float((a5c[m & ~y] == 3).mean()):.4f}; gap hours quantiles 10/50/90: {np.quantile(np.expm1(a5g[m].astype(np.float32))[::50], [0.1, 0.5, 0.9]).round(2).tolist()}'
)
os.system(f'cd {OUT} && md5sum train_a5c.npy train_a5g.npy > MD5.txt && cat MD5.txt')
print('done', round(time.time() - t0, 1))
