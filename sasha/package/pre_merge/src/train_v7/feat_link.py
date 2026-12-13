# LINK over val ∪ test: candidate X of feed A is in the history of a strictly LATER feed B of the same person
# (same user_id>0, or >=20 shared distinct history items), B in val or test; X not in A's own history.
# Output: ./tmp/cup7/feat/{val,test}_link.npy + link_names.json
import numpy as np, sys, time, json
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

t0 = time.time()
P = {p: load(p, mmap=False) for p in ['val', 'test']}
Fv = len(P['val']['c_off']) - 1
Ft = len(P['test']['c_off']) - 1
uid = np.concatenate([P['val']['user_id'], P['test']['user_id']]).astype(np.int64)
ts = np.concatenate([P['val']['ts'], P['test']['ts']]).astype(np.int64)
hoff = np.concatenate([P['val']['h_off'][:-1], P['test']['h_off'] + P['val']['h_off'][-1]])
hitem = np.concatenate([P['val']['h_item'], P['test']['h_item']]).astype(np.int64)
het = np.concatenate([P['val']['h_et'], P['test']['h_et']]).astype(np.int64)
F = Fv + Ft
hfi = feed_index(hoff)
key = np.unique(hfi.astype(np.int64) * (1 << 31) + hitem)
rf = key >> 31
ri = key & ((1 << 31) - 1)
_, icode = np.unique(ri, return_inverse=True)
X = sp.csr_matrix((np.ones(len(rf), np.float32), (rf, icode)), shape=(F, icode.max() + 1))
G = (X @ X.T).tocoo()
m = (G.row != G.col) & (G.data >= 20)
pairs = set(zip(G.row[m].tolist(), G.col[m].tolist()))
nh = len(pairs)
ou = np.argsort(uid, kind='stable')
us = uid[ou]
bnd = np.flatnonzero(np.r_[True, us[1:] != us[:-1], True])
for g in range(len(bnd) - 1):
    if us[bnd[g]] == 0:
        continue
    fs = ou[bnd[g] : bnd[g + 1]]
    if len(fs) < 2:
        continue
    for i in fs:
        for j in fs:
            if i != j:
                pairs.add((int(i), int(j)))
print(
    'pairs: hist>=20',
    nh,
    'total',
    len(pairs),
    'uid-diff among hist pairs',
    sum(1 for a, b in pairs if not (uid[a] > 0 and uid[a] == uid[b])),
    round(time.time() - t0, 1),
    flush=True,
)
later = {}
for a, b in pairs:
    if ts[b] > ts[a]:
        later.setdefault(a, []).append(b)
names = ['lk', 'lk_n', 'lk_dt_h', 'lk_nv', 'lk_et', 'lk_uid', 'lk_cross', 'lk_has_later']
for part, base in [('val', 0), ('test', Fv)]:
    d = P[part]
    off = d['c_off']
    N = int(off[-1])
    citem = d['c_item'].astype(np.int64)
    Fp = len(off) - 1
    M = np.zeros((N, len(names)), np.float32)
    M[:, 2] = np.nan
    for a_loc in range(Fp):
        a = a_loc + base
        bs = later.get(a)
        if not bs:
            continue
        M[off[a_loc] : off[a_loc + 1], 7] = 1
        own = set(hitem[hoff[a] : hoff[a + 1]].tolist())
        ca = citem[off[a_loc] : off[a_loc + 1]].tolist()
        pos = {x: j for j, x in enumerate(ca)}
        for b in bs:
            seen = {}
            for x, e in zip(hitem[hoff[b] : hoff[b + 1]].tolist(), het[hoff[b] : hoff[b + 1]].tolist()):
                if x in pos and x not in own:
                    seen[x] = max(seen.get(x, 0), e)
            for x, e in seen.items():
                r = off[a_loc] + pos[x]
                gap = (ts[b] - ts[a]) / 3600.0
                M[r, 0] = 1
                M[r, 1] += 1
                M[r, 2] = gap if np.isnan(M[r, 2]) else min(M[r, 2], gap)
                if e != 1:
                    M[r, 3] = 1
                M[r, 4] = max(M[r, 4], e)
                if uid[a] > 0 and uid[a] == uid[b]:
                    M[r, 5] = 1
                if b >= Fv and a < Fv:
                    M[r, 6] = 1
    np.save(f'./tmp/cup7/feat/{part}_link.npy', M)
    fi = feed_index(off)
    print(
        part,
        'link rows',
        int(M[:, 0].sum()),
        'feeds',
        len(np.unique(fi[M[:, 0] > 0])),
        'feeds with later',
        int((np.bincount(fi, weights=M[:, 7]) > 0).sum()),
        'cross-part rows',
        int(M[:, 6].sum()),
        flush=True,
    )
    if part == 'val':
        y = d['c_tgt']
        print(
            'val CTR on link rows',
            round(float(y[M[:, 0] > 0].mean()), 4),
            'nv rows',
            int(M[:, 3].sum()),
            'CTR nv',
            round(float(y[M[:, 3] > 0].mean()), 4) if M[:, 3].sum() else None,
        )
json.dump(names, open('./tmp/cup7/feat/link_names.json', 'w'))
print('done', round(time.time() - t0, 1))
