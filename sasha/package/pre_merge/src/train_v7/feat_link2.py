# Graded LINK over val ∪ test: for candidate X of feed A, strength = max over strictly later feeds B (val or test) whose history
# contains X (and A's own history does not) of: shared distinct history items |H_A ∩ H_B| (same user_id>0 -> 999).
# Output ./tmp/cup7/feat/{val,test}_link2.npy columns [strength, n_later_feeds_with_X, min_gap_h]; then tiered-boost eval on val OOF.
import numpy as np, sys, json
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

P = {p: load(p, mmap=False) for p in ['val', 'test']}
Fv = len(P['val']['c_off']) - 1
uid = np.concatenate([P['val']['user_id'], P['test']['user_id']]).astype(np.int64)
ts = np.concatenate([P['val']['ts'], P['test']['ts']]).astype(np.int64)
hoff = np.concatenate([P['val']['h_off'][:-1], P['test']['h_off'] + P['val']['h_off'][-1]])
hitem = np.concatenate([P['val']['h_item'], P['test']['h_item']]).astype(np.int64)
F = len(uid)
hfi = feed_index(hoff)
key = np.unique(hfi.astype(np.int64) * (1 << 31) + hitem)
rf = key >> 31
ri = key & ((1 << 31) - 1)
_, icode = np.unique(ri, return_inverse=True)
X = sp.csr_matrix((np.ones(len(rf), np.float32), (rf, icode)), shape=(F, icode.max() + 1))
G = (X @ X.T).tocoo()
m = (G.row != G.col) & (G.data >= 2)
shared = {}
for a, b, c in zip(G.row[m].tolist(), G.col[m].tolist(), G.data[m].tolist()):
    shared[(a, b)] = int(c)
ou = np.argsort(uid, kind='stable')
us = uid[ou]
bnd = np.flatnonzero(np.r_[True, us[1:] != us[:-1], True])
for g in range(len(bnd) - 1):
    if us[bnd[g]] == 0:
        continue
    fs = ou[bnd[g] : bnd[g + 1]]
    for i in fs:
        for j in fs:
            if i != j:
                shared[(int(i), int(j))] = 999
later = {}
for (a, b), c in shared.items():
    if ts[b] > ts[a]:
        later.setdefault(a, []).append((b, c))
print('candidate pairs', len(shared), 'with later', sum(len(v) for v in later.values()), flush=True)
for part, base in [('val', 0), ('test', Fv)]:
    d = P[part]
    off = d['c_off']
    Fp = len(off) - 1
    N = int(off[-1])
    M = np.zeros((N, 3), np.float32)
    M[:, 2] = np.nan
    for al in range(Fp):
        bs = later.get(al + base)
        if not bs:
            continue
        a = al + base
        own = set(hitem[hoff[a] : hoff[a + 1]].tolist())
        pos = {x: j for j, x in enumerate(d['c_item'][off[al] : off[al + 1]].tolist())}
        for b, c in bs:
            hb = set(hitem[hoff[b] : hoff[b + 1]].tolist())
            for x in hb:
                j = pos.get(x)
                if j is None or x in own:
                    continue
                r = off[al] + j
                M[r, 0] = max(M[r, 0], c)
                M[r, 1] += 1
                gap = (ts[b] - ts[a]) / 3600.0
                M[r, 2] = gap if np.isnan(M[r, 2]) else min(M[r, 2], gap)
    np.save(f'./tmp/cup7/feat/{part}_link2.npy', M)
    st = M[:, 0]
    if part == 'val':
        y = d['c_tgt']
        for lo, hi in [(2, 3), (3, 5), (5, 10), (10, 20), (20, 1000)]:
            mm = (st >= lo) & (st < hi)
            print(f'val strength [{lo},{hi}): rows {mm.sum()} CTR {y[mm].mean() if mm.sum() else float("nan"):.3f}')
    else:
        print('test rows with strength>=3:', int((st >= 3).sum()), '>=20:', int((st >= 20).sum()))
json.dump(['lk2_strength', 'lk2_n', 'lk2_gap_h'], open('./tmp/cup7/feat/link2_names.json', 'w'))
# tiered boost evaluation on available OOF stacks
v = P['val']
off = v['c_off']
y = v['c_tgt']
st = np.load('./tmp/cup7/feat/val_link2.npy')[:, 0]
for tag in sys.argv[1:]:
    s = np.load(f'./tmp/cup7/out/{tag}/val_oof.npy').astype(np.float64)
    fi = feed_index(off)
    L = np.diff(off)
    o = np.lexsort((s, fi))
    r = np.empty(len(s))
    r[o] = np.arange(len(s)) - np.repeat(off[:-1], L)
    sc = (r + 1) / (L[fi] + 1)
    base = ndcg_feeds(sc, y, off)
    out = [f'{tag}: none {base:.5f}']
    for th in [20, 10, 5, 3, 2]:
        out.append(f'≥{th} {ndcg_feeds(sc + 10 * (st >= th), y, off) - base:+.5f}')
    tier = 10 * (st >= 20) + 5 * (st >= 10) + 2 * (st >= 5) + 1 * (st >= 3)
    out.append(f'tiers {ndcg_feeds(sc + tier, y, off) - base:+.5f}')
    print(' | '.join(out))
