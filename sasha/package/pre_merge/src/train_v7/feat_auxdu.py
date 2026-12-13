# Fourth auxiliary TARGET (train only, never an input): where does the user's embedding move by his next feed?
# The user embedding is recomputed for every request; x91: for the clicks of a feed, cos(candidate, embedding of the NEXT feed - embedding of this feed) has
# an in-feed AUC of 0.67 (the own embedding: 0.61).  So "cosine of the candidate with the shift of the user embedding to the next feed" is a dense item-level label
# of what the user turns to next (any surface).  For rows of feeds with a later feed of the same user within 72 h.
#   train_a9y.npy float16: 5 * cos(candidate embedding, u_next - u_now);  train_a9w.npy int8: 1 if the target exists
# Usage: python feat_auxdu.py -> ./tmp/cup7/auxf5/
import numpy as np, sys, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = './tmp/cup7/auxf5'
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
tr = load('train', ['c_off', 'c_eidx', 'ts', 'user_id', 'uemb', 'c_tgt'])
off = np.asarray(tr['c_off'])
L = np.diff(off)
F = len(L)
N = int(off[-1])
ts = np.asarray(tr['ts']).astype(np.int64)
uid = np.asarray(tr['user_id']).astype(np.int64)
U = np.asarray(tr['uemb'])
o = np.lexsort((ts, uid))
su = uid[o]
st = ts[o]
newg = np.ones(F, bool)
newg[1:] = (su[1:] != su[:-1]) | (st[1:] != st[:-1])
gid = np.cumsum(newg) - 1
gs = np.flatnonzero(newg)
G = len(gs)
ok = np.zeros(G, bool)
ok[:-1] = (su[gs[1:]] == su[gs[:-1]]) & (su[gs[:-1]] > 0) & ((st[gs[1:]] - st[gs[:-1]]) <= 72 * 3600)
nf = np.full(G, -1, np.int64)
nf[:-1] = o[gs[1:]]
nxt = np.full(F, -1, np.int64)
nxt[o] = np.where(ok[gid], nf[gid], -1)
feeds = np.flatnonzero(nxt >= 0)
print(
    f'feeds with a later feed within 72 h: {len(feeds)} ({len(feeds) / F:.4f})', round(time.time() - t0, 1), flush=True
)
E = emb('train')
y9 = np.zeros(N, np.float16)
w9 = np.zeros(N, np.int8)
ce = tr['c_eidx']
CHF = 20000
for s in range(0, len(feeds), CHF):
    fs = feeds[s : s + CHF]
    du = U[nxt[fs]].astype(np.float32) - U[fs].astype(np.float32)
    du /= np.maximum(np.linalg.norm(du, axis=1, keepdims=True), 1e-6)
    rows = np.concatenate([np.arange(off[f], off[f + 1]) for f in fs])
    rf = np.repeat(np.arange(len(fs)), L[fs])
    e = np.asarray(ce[rows.min() : rows.max() + 1])[rows - rows.min()].astype(np.int64)
    okr = e >= 0
    X = np.asarray(E[np.sort(np.unique(e[okr]))]).astype(np.float32)
    pos = np.searchsorted(np.sort(np.unique(e[okr])), e[okr])
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)
    c = np.zeros(len(rows), np.float32)
    c[okr] = (X[pos] * du[rf[okr]]).sum(1)
    y9[rows] = (5.0 * c).astype(np.float16)
    w9[rows] = okr
    if s % (CHF * 5) == 0:
        print('  feeds done', s, round(time.time() - t0, 1), flush=True)
np.save(f'{OUT}/train_a9y.npy', y9)
np.save(f'{OUT}/train_a9w.npy', w9)
t = np.asarray(tr['c_tgt']) > 0
m = w9 > 0
yy = y9.astype(np.float32) / 5
print(
    f'rows with a target {m.mean():.4f}; cos: mean {yy[m].mean():+.4f} sd {yy[m].std():.4f}; clicked rows mean {yy[m & t].mean():+.4f}, not clicked {yy[m & ~t].mean():+.4f} (difference in sd units {(yy[m & t].mean() - yy[m & ~t].mean()) / yy[m].std():.2f})'
)
os.system(f'cd {OUT} && md5sum train_a9y.npy train_a9w.npy >> MD5.txt')
print('done', round(time.time() - t0, 1))
