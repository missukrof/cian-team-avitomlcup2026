# Third auxiliary TARGET (train only, never an input): does the user's personal category score f3 rise by his NEXT feed?
# f3 is constant inside (feed, category) - prod's affinity of this user to the category at request time.  If it reacts to what the user does after the feed
# (as the item score f5 reacts to clicks), "f3 of the candidate's category in the user's next feed minus now" is a dense label of the user's near-future interest
# at the category level - the level that carries most of the click signal.
#   train_a7c.npy int8: 0 no target (no later feed of the same user within 72 h, or the category is absent there), 1 lower, 2 the same, 3 higher;  train_a7g.npy float16: log1p(gap hours)
# Usage: python feat_auxf3.py -> ./tmp/cup7/auxf5/
import numpy as np, sys, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = './tmp/cup7/auxf5'
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
tr = load('train', ['c_off', 'c_cat', 'c_f', 'ts', 'user_id', 'c_tgt'])
off = np.asarray(tr['c_off'])
L = np.diff(off)
F = len(L)
N = int(off[-1])
ts = np.asarray(tr['ts']).astype(np.int64)
uid = np.asarray(tr['user_id']).astype(np.int64)
fi = np.repeat(np.arange(F, dtype=np.int64), L)
cat = np.asarray(tr['c_cat']).astype(np.int64)
f3 = np.asarray(tr['c_f'][:, 2]).astype(np.float32)
y = np.asarray(tr['c_tgt']) > 0
key = fi * 64 + cat
fk, first = np.unique(key, return_index=True)
fv = f3[first]
clk = np.zeros(len(fk), bool)
np.logical_or.at(clk, np.searchsorted(fk, key[y]), True)  # the category got a click in this feed
o = np.lexsort((ts, uid))
nxt = np.full(F, -1, np.int64)
gap = np.zeros(F, np.float32)
# next feed of the same user in a strictly later time bucket: walk groups of equal (user, ts)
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
ng = np.zeros(G, np.float32)
ng[:-1] = (st[gs[1:]] - st[gs[:-1]]) / 3600.0
nxt[o] = np.where(ok[gid], nf[gid], -1)
gap[o] = np.where(ok[gid], ng[gid], 0)
print(
    f'feeds {F}; with a later feed of the same user within 72 h: {float((nxt >= 0).mean()):.4f}; gap hours quantiles 10/50/90: {np.quantile(gap[nxt >= 0], [0.1, 0.5, 0.9]).round(2).tolist()}',
    round(time.time() - t0, 1),
    flush=True,
)
a7c = np.zeros(N, np.int8)
a7g = np.zeros(N, np.float16)
CH = 40_000_000
for s in range(0, N, CH):
    f = fi[s : s + CH]
    n = nxt[f]
    k2 = n * 64 + cat[s : s + CH]
    p = np.clip(np.searchsorted(fk, k2), 0, len(fk) - 1)
    hit = (n >= 0) & (fk[p] == k2)
    d = fv[p] - f3[s : s + CH]
    a7c[s : s + CH] = np.where(~hit, 0, np.where(d > 1e-4, 3, np.where(d < -1e-4, 1, 2)))
    a7g[s : s + CH] = np.where(hit, np.log1p(gap[f]), 0)
np.save(f'{OUT}/train_a7c.npy', a7c)
np.save(f'{OUT}/train_a7g.npy', a7g)
m = a7c > 0
cc = clk[np.searchsorted(fk, key)]
print(
    f'rows with a target {m.mean():.4f}; classes lower/same/higher: {[round(float((a7c[m] == k).mean()), 4) for k in (1, 2, 3)]}'
)
print(
    f'P(higher | the category was clicked in this feed) {float((a7c[m & cc] == 3).mean()):.4f} (rows {int((m & cc).sum())}) vs not clicked {float((a7c[m & ~cc] == 3).mean()):.4f}; '
    f'P(higher | this row clicked) {float((a7c[m & y] == 3).mean()):.4f} vs P(lower | this row clicked) {float((a7c[m & y] == 1).mean()):.4f}'
)
os.system(f'cd {OUT} && md5sum train_a7c.npy train_a7g.npy >> MD5.txt')
print('done', round(time.time() - t0, 1))
