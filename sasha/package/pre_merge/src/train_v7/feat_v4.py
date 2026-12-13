# v4 features for val/test:
#  pool: candidate vs other candidates of the same feed (mean/max cos, #near-dups, cos to feed centroid, its within-feed rank)
#  ucat: user x category stats from the user's TRAIN feeds (impressions, clicks), user totals
#  hdec: history sims with exponential decay over history index (hl 3, 10, 30), last-3 max/mean
#  neg-link: candidate appears again as a candidate in a LATER feed of the same person (val ∪ test) -> was not clicked
# Usage: python feat_v4.py   (does val and test)
import numpy as np, sys, time, json
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

t0 = time.time()
# ---------- user x category from train
tr = load('train', ['c_off', 'c_cat', 'c_tgt', 'user_id'])
toff = np.asarray(tr['c_off'])
tu = np.repeat(np.asarray(tr['user_id']).astype(np.int64), np.diff(toff))
tc = np.asarray(tr['c_cat']).astype(np.int64)
ty = np.asarray(tr['c_tgt']).astype(np.float64)
m = tu > 0
ukey = tu[m] * 64 + tc[m]
uk_u, uk_inv = np.unique(ukey, return_inverse=True)
uk_imp = np.bincount(uk_inv).astype(np.float64)
uk_clk = np.bincount(uk_inv, weights=ty[m])
uu_u, uu_inv = np.unique(tu[m], return_inverse=True)
uu_imp = np.bincount(uu_inv).astype(np.float64)
uu_clk = np.bincount(uu_inv, weights=ty[m])
del tu, tc, ty, m, ukey, uk_inv, uu_inv
print('ucat tables', len(uk_u), len(uu_u), round(time.time() - t0, 1), flush=True)

P = {p: load(p, mmap=False) for p in ['val', 'test']}
# ---------- neg-link pairs over val ∪ test (same as feat_link)
Fv = len(P['val']['c_off']) - 1
uid_all = np.concatenate([P['val']['user_id'], P['test']['user_id']]).astype(np.int64)
ts_all = np.concatenate([P['val']['ts'], P['test']['ts']]).astype(np.int64)
hoff_all = np.concatenate([P['val']['h_off'][:-1], P['test']['h_off'] + P['val']['h_off'][-1]])
hitem_all = np.concatenate([P['val']['h_item'], P['test']['h_item']]).astype(np.int64)
coff_all = np.concatenate([P['val']['c_off'][:-1], P['test']['c_off'] + P['val']['c_off'][-1]])
citem_all = np.concatenate([P['val']['c_item'], P['test']['c_item']]).astype(np.int64)
FA = len(uid_all)
hfi = feed_index(hoff_all)
key = np.unique(hfi.astype(np.int64) * (1 << 31) + hitem_all)
rf = key >> 31
ri = key & ((1 << 31) - 1)
_, icode = np.unique(ri, return_inverse=True)
X = sp.csr_matrix((np.ones(len(rf), np.float32), (rf, icode)), shape=(FA, icode.max() + 1))
G = (X @ X.T).tocoo()
mm_ = (G.row != G.col) & (G.data >= 20)
pairs = set(zip(G.row[mm_].tolist(), G.col[mm_].tolist()))
ou = np.argsort(uid_all, kind='stable')
us = uid_all[ou]
bnd = np.flatnonzero(np.r_[True, us[1:] != us[:-1], True])
for g in range(len(bnd) - 1):
    if us[bnd[g]] == 0:
        continue
    fs = ou[bnd[g] : bnd[g + 1]]
    for i in fs:
        for j in fs:
            if i != j:
                pairs.add((int(i), int(j)))
later = {}
for a, b in pairs:
    if ts_all[b] > ts_all[a]:
        later.setdefault(a, []).append(b)
print('pairs', len(pairs), round(time.time() - t0, 1), flush=True)

for part, base in [('val', 0), ('test', Fv)]:
    d = P[part]
    off = d['c_off']
    hoff = d['h_off']
    F = len(off) - 1
    N = int(off[-1])
    fi = feed_index(off)
    L = np.diff(off)
    E = emb(part)
    cols = {}

    def add(n, a):
        cols[n] = np.asarray(a, np.float32)

    # ucat
    uid = d['user_id'].astype(np.int64)[fi]
    cc = d['c_cat'].astype(np.int64)
    k = uid * 64 + cc
    pos_ = np.searchsorted(uk_u, k)
    pos_ = np.clip(pos_, 0, len(uk_u) - 1)
    hit = (uk_u[pos_] == k) & (uid > 0)
    ci_ = np.where(hit, uk_imp[pos_], 0)
    cl_ = np.where(hit, uk_clk[pos_], 0)
    pu = np.searchsorted(uu_u, uid)
    pu = np.clip(pu, 0, len(uu_u) - 1)
    hu = (uu_u[pu] == uid) & (uid > 0)
    ui_ = np.where(hu, uu_imp[pu], 0)
    ul_ = np.where(hu, uu_clk[pu], 0)
    add('ucat_imp', ci_)
    add('ucat_clk', cl_)
    add('ucat_ctr', (cl_ + 0.025 * 10) / (ci_ + 10))
    add('ucat_share', ci_ / np.maximum(ui_, 1))
    add('u_tr_imp', ui_)
    add('u_tr_ctr', (ul_ + 0.025 * 20) / (ui_ + 20))
    add('ucat_clk_share', cl_ / np.maximum(ul_, 1))
    # pool + hdec, per feed
    ce = d['c_eidx']
    he = d['h_eidx']
    names_p = [
        'pool_mean',
        'pool_max',
        'pool_n08',
        'pool_n09',
        'pool_cent',
        'pool_cent_rk',
        'pool_cat_mean',
        'hd3',
        'hd10',
        'hd30',
        'h3max',
        'h3mean',
    ]
    M = np.zeros((N, len(names_p)), np.float32)
    w3 = 0.5 ** (np.arange(256) / 3.0)
    w10 = 0.5 ** (np.arange(256) / 10.0)
    w30 = 0.5 ** (np.arange(256) / 30.0)
    for f in range(F):
        a, b = off[f], off[f + 1]
        m_ = b - a
        C = np.asarray(E[np.maximum(ce[a:b], 0)]).astype(np.float32)
        C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-6
        S = C @ C.T
        np.fill_diagonal(S, np.nan)
        out = M[a:b]
        if m_ > 1:
            out[:, 0] = np.nanmean(S, 1)
            out[:, 1] = np.nanmax(S, 1)
            out[:, 2] = np.nansum(S > 0.8, 1)
            out[:, 3] = np.nansum(S > 0.9, 1)
            cat = d['c_cat'][a:b]
            same = cat[:, None] == cat[None, :]
            np.fill_diagonal(same, False)
            ssum = np.where(same, np.nan_to_num(S), 0).sum(1)
            scnt = same.sum(1)
            out[:, 6] = np.where(scnt > 0, ssum / np.maximum(scnt, 1), np.nan)
        cent = C.mean(0)
        cent /= np.linalg.norm(cent) + 1e-6
        cs = C @ cent
        out[:, 4] = cs
        out[:, 5] = np.argsort(np.argsort(-cs)) / max(m_ - 1, 1)
        ha, hb = hoff[f], hoff[f + 1]
        h = hb - ha
        if h > 0:
            Hm = np.asarray(E[np.maximum(he[ha:hb], 0)]).astype(np.float32)
            Hm /= np.linalg.norm(Hm, axis=1, keepdims=True) + 1e-6
            Sh = C @ Hm.T
            out[:, 7] = Sh @ w3[:h] / w3[:h].sum()
            out[:, 8] = Sh @ w10[:h] / w10[:h].sum()
            out[:, 9] = Sh @ w30[:h] / w30[:h].sum()
            out[:, 10] = Sh[:, :3].max(1)
            out[:, 11] = Sh[:, :3].mean(1)
        else:
            out[:, 7:] = np.nan
    for i, n in enumerate(names_p):
        cols[n] = M[:, i]
    # neg-link: candidate X of A appears as a CANDIDATE in a later same-person feed B
    nl = np.zeros(N, np.float32)
    for a_loc in range(F):
        bs = later.get(a_loc + base)
        if not bs:
            continue
        ca = d['c_item'][off[a_loc] : off[a_loc + 1]].astype(np.int64)
        s_ = set()
        for b in bs:
            s_.update(citem_all[coff_all[b] : coff_all[b + 1]].tolist())
        for j, x in enumerate(ca.tolist()):
            if x in s_:
                nl[off[a_loc] + j] = 1
    add('neglink', nl)
    names = list(cols.keys())
    np.save(f'./tmp/cup7/feat/{part}_v4.npy', np.stack([cols[n] for n in names], 1).astype(np.float32))
    json.dump(names, open('./tmp/cup7/feat/v4_names.json', 'w'))
    msg = f'{part} saved {len(names)} cols, neglink rows {int(nl.sum())}'
    if 'c_tgt' in d:
        y = d['c_tgt']
        msg += f', CTR on neglink rows {y[nl > 0].mean() if nl.sum() else float("nan"):.4f}'
        for n in ['pool_mean', 'pool_cent', 'hd3', 'hd10', 'h3max', 'ucat_ctr']:
            msg += f' | {n} {ndcg_feeds(np.nan_to_num(cols[n], nan=-9) + 1e-6 * d["c_f"][:, 0], y, off):.4f}'
    print(msg, round(time.time() - t0, 1), flush=True)
