# Variant of the auxiliary f5 target: direction of the NEXT CHANGE of the item's live score (unchanged appearances are skipped).
# In feat_auxf5.py half of the targets are "the same" (the score is recalculated every 0.5-3 h, the next appearance usually comes sooner).
# Here: for every train row the first later moment (within 48 h) when f5 of the item differs from its value now -> 1 lower / 3 higher, + log1p(gap hours).
# Written as train_a5c.npy / train_a5g.npy into ./tmp/cup7/auxf5v5 so that the same head and loss are used (CUP7_A5=./tmp/cup7/auxf5v5).
import numpy as np, sys, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = './tmp/cup7/auxf5v5'
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
tr = load('train', ['c_off', 'c_item', 'c_f', 'ts', 'c_tgt'])
off = np.asarray(tr['c_off'])
L = np.diff(off)
N = int(off[-1])
key = np.asarray(tr['c_item']).astype(np.int64) * (1 << 32) + np.repeat(np.asarray(tr['ts']).astype(np.int64), L)
f5 = np.asarray(tr['c_f'][:, 4]).astype(np.float32)
o = np.argsort(key, kind='stable')
ks = key[o]
del key
newg = np.ones(N, bool)
newg[1:] = ks[1:] != ks[:-1]
gid = np.cumsum(newg) - 1
gs = np.flatnonzero(newg)
G = len(gs)
gitem = ks[gs] >> 32
gts = ks[gs] & 0xFFFFFFFF
gf = (np.bincount(gid, weights=f5[o], minlength=G) / np.bincount(gid, minlength=G)).astype(np.float32)
newe = np.ones(G, bool)
newe[1:] = (gitem[1:] != gitem[:-1]) | (np.abs(gf[1:] - gf[:-1]) > 1e-4)
eid = np.cumsum(newe) - 1
es = np.flatnonzero(newe)
E = len(es)
ne = np.minimum(eid + 1, E - 1)
nst = es[ne]
ok = (eid + 1 < E) & (gitem[nst] == gitem) & ((gts[nst] - gts) <= 48 * 3600)
d = gf[nst] - gf
gapg = (gts[nst] - gts) / 3600.0
cls_g = np.where(ok, np.where(d > 0, 3, 1), 0).astype(np.int8)
gap_g = np.where(ok, np.log1p(np.maximum(gapg, 0)), 0).astype(np.float16)
a5c = np.zeros(N, np.int8)
a5c[o] = cls_g[gid]
a5g = np.zeros(N, np.float16)
a5g[o] = gap_g[gid]
np.save(f'{OUT}/train_a5c.npy', a5c)
np.save(f'{OUT}/train_a5g.npy', a5g)
y = np.asarray(tr['c_tgt']) > 0
m = a5c > 0
print(
    f'rows {N}; with a next change within 48 h {m.mean():.4f}; higher among them {float((a5c[m] == 3).mean()):.4f}; P(higher | click) {float((a5c[m & y] == 3).mean()):.4f} vs P(higher | no click) {float((a5c[m & ~y] == 3).mean()):.4f}; '
    f'gap hours quantiles 10/50/90: {np.quantile(np.expm1(a5g[m].astype(np.float32))[::50], [0.1, 0.5, 0.9]).round(2).tolist()}'
)
os.system(f'cd {OUT} && md5sum train_a5c.npy train_a5g.npy > MD5.txt && cat MD5.txt')
print('done', round(time.time() - t0, 1))
