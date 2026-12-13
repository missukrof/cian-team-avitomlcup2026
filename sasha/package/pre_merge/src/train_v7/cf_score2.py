# User-kNN + item-item collaborative features for candidates (float16, 18 cols) from the user x item incidence of cf_build2.py.
#   sim(A, u) = cosine of idf^2-weighted item sets: feed A's own history (query) vs user u's history in the BASE; own user excluded.
#   base: train rows -> pairs first observed on a STRICTLY EARLIER MSK day than the feed (causal, like istat/hstat);
#         val/test rows -> all pairs (train + val + test histories).
#   queries: all history items | 20 most recent events | 5 most recent events of the feed's history (index 0 = most recent).
# cols: 0 s_all 1 n_all 2 s100 3 n100 4 s_f20 5 n_f20 6 s_f5 7 n_f5 8 ss_all 9 ss_f20 10 ss_f5 11 ldf 12 seen 13 own 14 lbase 15 mx_all 16 mx_f20 17 nl_all
#   mx = max over history items h of the co-visitation cosine |U_h ∩ U_x| / sqrt(df_h df_x) (users of the base); nl = log1p(#history items with a common user)
#   s = log1p(100 * sum of sims of neighbours having x), n = log1p(#neighbours having x), ss = log1p(100 * sum of sims over all neighbours),
#   ldf = log1p(#other users with x in base), seen = ldf > 0, own = x already in own user's base history, lbase = log1p(#users in base) / 15
# Usage: python cf_score2.py <part> [nproc] ; output ./tmp/cup7/cf/{part}_cf.npy
import numpy as np, scipy.sparse as sp, sys, os, time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = './tmp/cup7/cf'
part = sys.argv[1]
NP = int(sys.argv[2]) if len(sys.argv) > 2 else 24
t0 = time.time()
items = np.load(f'{OUT}/items.npy')
indptr = np.load(f'{OUT}/X_indptr.npy')
idx = np.load(f'{OUT}/X_idx.npy')
xday = np.load(f'{OUT}/X_day.npy')
tindptr = np.load(f'{OUT}/XT_indptr.npy')
tidx = np.load(f'{OUT}/XT_idx.npy')
tday = np.load(f'{OUT}/XT_day.npy')
df = np.load(f'{OUT}/df.npy')
NU = len(indptr) - 1
NI = len(items)
idf2 = (np.log(NU / np.maximum(df, 1)) ** 2).astype(np.float32)
pairkey = (
    np.repeat(np.arange(NU, dtype=np.int64), np.diff(indptr)) * NI + idx
)  # sorted (user-major, item codes ascending)
d = load(part, ['c_off', 'c_item', 'h_off', 'h_item'])
coff = np.asarray(d['c_off'])
hoff = np.asarray(d['h_off'])
F = len(coff) - 1
uc = np.load(f'{OUT}/ucode_{part}.npy')
fday = np.load(f'{OUT}/fday_{part}.npy').astype(np.int64)
print('loaded', round(time.time() - t0, 1), 'users', NU, 'items', NI, 'pairs', len(idx), 'feeds', F, flush=True)
CH = 400
NC = 18
SIMCAP = float(os.environ.get('CF_SIMCAP', '9'))
ANONX = int(os.environ.get('CF_ANONX', '0'))
NU0 = int(
    min(
        np.load(f'{OUT}/ucode_{p_}.npy')[np.asarray(load(p_, ['user_id'])['user_id']) == 0].min()
        for p_ in ['train', 'val', 'test']
    )
)  # codes >= NU0 are anonymous feeds
G_ = {}


def make_base(dd):
    if dd >= 100:
        ti = tidx
        ip = tindptr
        w = idf2[idx]
    else:
        m = tday < dd
        ti = tidx[m]
        ip = np.r_[0, np.cumsum(np.add.reduceat(m.astype(np.int32), tindptr[:-1]).astype(np.int64))]
        w = idf2[idx] * (xday < dd)
    G_['XT'] = sp.csr_matrix((np.ones(len(ti), np.float32), ti, ip), shape=(NI, NU))
    G_['dfb'] = np.diff(ip)
    cs = np.r_[0.0, np.cumsum(w, dtype=np.float64)]
    un2 = cs[indptr[1:]] - cs[indptr[:-1]]
    G_['unorm'] = np.sqrt(np.maximum(un2, 1e-9)).astype(np.float32)
    G_['nub'] = int((un2 > 0).sum())
    G_['dd'] = dd


def code_of(it):
    p = np.clip(np.searchsorted(items, it), 0, NI - 1)
    return p, items[p] == it


def work(ab):
    a, b = ab
    n = b - a
    XT = G_['XT']
    unorm = G_['unorm']
    dfb = G_['dfb']
    dd = G_['dd']
    H = np.diff(hoff[a : b + 1])
    hi_ = np.asarray(d['h_item'][hoff[a] : hoff[b]]).astype(np.int64)
    hc, hok = code_of(hi_)
    hf = np.repeat(np.arange(n), H)
    hpos = np.arange(len(hi_)) - np.repeat(hoff[a:b] - hoff[a], H)
    hrev = np.repeat(H, H) - 1 - hpos
    L = np.diff(coff[a : b + 1])
    cf_ = np.repeat(np.arange(n), L)
    cc, cok = code_of(np.asarray(d['c_item'][coff[a] : coff[b]]).astype(np.int64))
    out = np.zeros((len(cf_), NC), np.float32)
    # own user's pair with the candidate item (in base)
    q = uc[a:b][cf_] * NI + cc
    pp = np.clip(np.searchsorted(pairkey, q), 0, len(pairkey) - 1)
    own = cok & (pairkey[pp] == q) & ((xday[pp] < dd) if dd < 100 else True)
    dfo = np.where(cok, dfb[cc], 0) - own
    out[:, 11] = np.log1p(np.maximum(dfo, 0))
    out[:, 12] = dfo > 0
    out[:, 13] = own
    out[:, 14] = np.log1p(G_['nub']) / 15.0
    use = cok & (dfo > 0)
    if not use.any():
        return a, out
    cols, cinv = np.unique(cc[use], return_inverse=True)
    XTc = XT[cols]
    fu = cf_[use]
    # item-item co-visitation cosine between candidate items and the history items of the chunk
    hcols, hloc = np.unique(hc[hok], return_inverse=True)
    if len(hcols):
        Cp = (XTc @ XT[hcols].T.tocsr()).tocsr()
        if Cp.nnz:
            rr = np.repeat(np.arange(len(cols)), np.diff(Cp.indptr))
            Cp.data = Cp.data / np.sqrt(dfb[cols][rr].astype(np.float64) * dfb[hcols][Cp.indices]).astype(np.float32)
            Cr = Cp[cinv]
            ownu = own[use]
            for jm, mk in [(15, np.ones(int(hok.sum()), bool)), (16, hpos[hok] < 20)]:
                if not mk.any():
                    continue
                Qb = sp.csr_matrix((np.ones(int(mk.sum()), np.float32), (hf[hok][mk], hloc[mk])), shape=(n, len(hcols)))
                Qb.data[:] = 1.0
                R = Cr.multiply(Qb[fu]).tocsr()
                mx = np.asarray(R.max(1).todense()).ravel()
                mx[ownu] = 0.0
                out[use, jm] = np.minimum(mx, 1.0)
                if jm == 15:
                    nl = np.diff(R.indptr).astype(np.float32)
                    nl[ownu] = 0.0
                    out[use, 17] = np.log1p(nl)
    qn_all = None
    for vi, msk in enumerate([hok, hok & (hpos < 20), hok & (hpos < 5)]):
        if not msk.any():
            continue
        key = np.unique(hf[msk].astype(np.int64) * NI + hc[msk])
        qf = key // NI
        qi = key % NI
        Q = sp.csr_matrix((idf2[qi], (qf, qi)), shape=(n, NI))
        qn = np.sqrt(np.maximum(np.asarray(Q.sum(1)).ravel(), 1e-9))
        G = (Q @ XT).tocsr()
        if G.nnz == 0:
            continue
        rows = np.repeat(np.arange(n), np.diff(G.indptr))
        G.data = G.data / (qn[rows] * unorm[G.indices])
        G.data[G.indices == uc[a + rows]] = 0.0
        if SIMCAP < 1.0:
            G.data[G.data >= SIMCAP] = (
                0.0  # check: drop neighbours with an almost identical history (the same person under another id)
            )
        if ANONX:
            G.data[(G.indices >= NU0) & (uc[a + rows] >= NU0)] = (
                0.0  # check: an anonymous feed gets no anonymous feeds as neighbours
            )
        G.eliminate_zeros()
        if G.nnz == 0:
            continue
        ss = np.asarray(G.sum(1)).ravel()
        GT = G.T.tocsr()
        S = (XTc @ GT).tocsr()
        Gb = GT.copy()
        Gb.data[:] = 1.0
        Nn = (XTc @ Gb).tocsr()
        sv = np.asarray(S[cinv, fu]).ravel()
        nv = np.asarray(Nn[cinv, fu]).ravel()
        js, jn, jss = [(0, 1, 8), (4, 5, 9), (6, 7, 10)][vi]
        out[use, js] = np.log1p(100.0 * sv)
        out[use, jn] = np.log1p(nv)
        out[:, jss] = np.log1p(100.0 * ss[cf_])
        if vi == 0:  # top-100 neighbours only
            r_, c_, v_ = [], [], []
            for i in range(n):
                s_, e_ = G.indptr[i], G.indptr[i + 1]
                if e_ == s_:
                    continue
                cu = G.indices[s_:e_]
                v = G.data[s_:e_]
                if len(v) > 100:
                    top = np.argpartition(v, len(v) - 100)[len(v) - 100 :]
                    cu = cu[top]
                    v = v[top]
                r_.append(np.full(len(cu), i, np.int32))
                c_.append(cu)
                v_.append(v)
            Gk = sp.csr_matrix((np.concatenate(v_), (np.concatenate(r_), np.concatenate(c_))), shape=(n, NU)).T.tocsr()
            S = (XTc @ Gk).tocsr()
            Gk.data[:] = 1.0
            Nn = (XTc @ Gk).tocsr()
            out[use, 2] = np.log1p(100.0 * np.asarray(S[cinv, fu]).ravel())
            out[use, 3] = np.log1p(np.asarray(Nn[cinv, fu]).ravel())
    return a, out


if __name__ == '__main__':
    VB = int(os.environ.get('CF_VALBASE', '127'))
    SFX = os.environ.get('CF_SUFFIX', '')  # CF_VALBASE=15 -> val/test rows use train-only pairs
    GAP = int(os.environ.get('CF_GAP', '0'))  # train rows: base = pairs first seen before day - GAP
    N = int(coff[-1])
    M = np.lib.format.open_memmap(f'{OUT}/{part}_cf{SFX}.npy', mode='w+', dtype=np.float16, shape=(N, NC))
    plan = (
        [(VB, 0, F)]
        if part != 'train'
        else [
            (int(dd), int(np.searchsorted(fday, dd, 'left')), int(np.searchsorted(fday, dd, 'right')))
            for dd in np.unique(fday)
        ]
    )
    assert part != 'train' or np.all(np.diff(fday) >= 0)
    for dd, lo, hi in plan:
        t1 = time.time()
        make_base(dd - GAP if part == 'train' else dd)
        if G_['XT'].nnz == 0:
            M[coff[lo] : coff[hi], 14] = 0
            print(f'day {dd}: empty base, feeds {hi - lo}', flush=True)
            continue
        jobs = [(a, min(a + CH, hi)) for a in range(lo, hi, CH)]
        with Pool(NP) as pool:
            for a, out in pool.imap_unordered(work, jobs, chunksize=4):
                M[coff[a] : coff[a] + len(out)] = out
        seg = np.asarray(M[coff[lo] : coff[hi]], dtype=np.float32)
        print(
            f'day {dd}: feeds {hi - lo} base users {G_["nub"]} pairs {G_["XT"].nnz} | seen {seg[:, 12].mean():.3f} s_all>0 {(seg[:, 0] > 0).mean():.3f} s100>0 {(seg[:, 2] > 0).mean():.3f} own {seg[:, 13].mean():.4f} | {time.time() - t1:.0f}s (total {time.time() - t0:.0f}s)',
            flush=True,
        )
    M.flush()
    print('done', round(time.time() - t0, 1), flush=True)
