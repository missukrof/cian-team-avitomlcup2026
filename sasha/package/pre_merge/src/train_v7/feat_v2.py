# v2 extra features for val/test:
#  LINK2: candidate X is in history of a LATER feed B of the "same person" (user_id>0 equal OR >=20 shared distinct history items),
#         and X not in own history. Features: link2, link2_n (number of such later feeds), link2_dt_h (min gap), link2_nv (non-view event),
#         link2_et_max.
#  XW: impressions of the same item in other feeds of the same part in windows before/after (1h, 6h, 24h), distinct users after.
# Usage: python feat_v2.py <part>
import numpy as np, sys, time, os, json
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

part = sys.argv[1]
t0 = time.time()
d = load(part, mmap=False)
off = d['c_off']
hoff = d['h_off']
F = len(off) - 1
N = int(off[-1])
L = np.diff(off)
fi = feed_index(off)
hfi = feed_index(hoff)
uid = d['user_id'].astype(np.int64)
ts = d['ts'].astype(np.int64)
hitem = d['h_item'].astype(np.int64)
het = d['h_et'].astype(np.int64)
citem = d['c_item'].astype(np.int64)
cols = {}


def add(n, a):
    cols[n] = np.asarray(a, np.float32)


# ---- same-person pairs via shared distinct history items
key = hfi.astype(np.int64) * (1 << 31) + hitem
uk = np.unique(key)
rf = (uk >> 31).astype(np.int64)
ri = (uk & ((1 << 31) - 1)).astype(np.int64)
_, icode = np.unique(ri, return_inverse=True)
X = sp.csr_matrix((np.ones(len(rf), np.float32), (rf, icode)), shape=(F, icode.max() + 1))
dfreq = np.asarray(X.sum(0)).ravel()
print('distinct hist items', X.shape[1], 'max df', dfreq.max(), round(time.time() - t0, 1), flush=True)
# restrict to items with df <= 200 for the product (pairs of the same person share many rare items), then verify on all
rare = dfreq <= 200
Xr = X[:, rare]
G = (Xr @ Xr.T).tocoo()
m = (G.row != G.col) & (G.data >= 10)
pa, pb = G.row[m], G.col[m]
# exact shared counts on all items for candidate pairs
Xb = X.astype(bool).tocsr()
shared = np.asarray(Xb[pa].multiply(Xb[pb]).sum(1)).ravel()
okp = shared >= 20
pairs = set(zip(pa[okp].tolist(), pb[okp].tolist()))
# add same user_id pairs
ou = np.argsort(uid, kind='stable')
us = uid[ou]
bnd = np.flatnonzero(np.r_[True, us[1:] != us[:-1], True])
nu = 0
for g in range(len(bnd) - 1):
    if us[bnd[g]] == 0:
        continue
    fs = ou[bnd[g] : bnd[g + 1]]
    for i in fs:
        for j in fs:
            if i != j:
                pairs.add((int(i), int(j)))
                nu += 1
print('pairs via hist', int(okp.sum()), 'via uid', nu, 'total', len(pairs), round(time.time() - t0, 1), flush=True)
same_uid_diff = sum(1 for a, b in pairs if uid[a] > 0 and uid[a] == uid[b])
# ---- LINK2
link = np.zeros(N, np.float32)
link_n = np.zeros(N, np.float32)
link_dt = np.full(N, np.nan, np.float32)
link_nv = np.zeros(N, np.float32)
link_et = np.zeros(N, np.float32)
link_uid = np.zeros(N, np.float32)
later = {}
for a, b in pairs:
    if ts[b] > ts[a]:
        later.setdefault(a, []).append(b)
for a, bs in later.items():
    own = set(hitem[hoff[a] : hoff[a + 1]].tolist())
    ca = citem[off[a] : off[a + 1]]
    pos = {x: j for j, x in enumerate(ca.tolist())}
    for b in bs:
        hb = hitem[hoff[b] : hoff[b + 1]].tolist()
        eb = het[hoff[b] : hoff[b + 1]].tolist()
        seen = {}
        for x, e in zip(hb, eb):
            if x in pos and x not in own:
                seen[x] = max(seen.get(x, 0), e)
        for x, e in seen.items():
            r = off[a] + pos[x]
            link[r] = 1
            link_n[r] += 1
            gap = (ts[b] - ts[a]) / 3600.0
            link_dt[r] = gap if np.isnan(link_dt[r]) else min(link_dt[r], gap)
            if e != 1:
                link_nv[r] = 1
            link_et[r] = max(link_et[r], e)
            if uid[a] > 0 and uid[a] == uid[b]:
                link_uid[r] = 1
add('link2', link)
add('link2_n', link_n)
add('link2_dt_h', link_dt)
add('link2_nv', link_nv)
add('link2_et', link_et)
add('link2_uid', link_uid)
print('LINK2 rows', int(link.sum()), 'feeds', len(np.unique(fi[link > 0])), round(time.time() - t0, 1), flush=True)
# also: does feed have ANY later same-person feed (availability of the signal)
has_later = np.zeros(F, np.float32)
for a in later:
    has_later[a] = 1
add('has_later_same', has_later[fi])

# ---- XW: window counts of same item in other feeds (same part)
tsr = ts[fi]
o = np.lexsort((tsr, citem))
its = citem[o]
tss = tsr[o]
kk = its * (1 << 32) + tss
for w, wn in [(3600, '1h'), (6 * 3600, '6h'), (24 * 3600, '24h')]:
    lo_b = np.searchsorted(kk, its * (1 << 32) + (tss - w), side='left')
    lo_s = np.searchsorted(kk, its * (1 << 32) + tss, side='left')
    hi_s = np.searchsorted(kk, its * (1 << 32) + tss, side='right')
    hi_a = np.searchsorted(kk, its * (1 << 32) + (tss + w), side='right')
    bw = np.zeros(N, np.float32)
    aw = np.zeros(N, np.float32)
    bw[o] = lo_s - lo_b
    aw[o] = hi_a - hi_s
    add(f'xb_{wn}', bw)
    add(f'xa_{wn}', aw)
tmax = ts.max()
tmin = ts.min()
add('t_from_start_h', ((tsr - tmin) / 3600.0))
names = list(cols.keys())
M = np.stack([cols[k] for k in names], 1).astype(np.float32)
np.save(f'./tmp/cup7/feat/{part}_v2.npy', M)
json.dump(names, open('./tmp/cup7/feat/v2_names.json', 'w'))
print('saved', M.shape, round(time.time() - t0, 1), flush=True)
