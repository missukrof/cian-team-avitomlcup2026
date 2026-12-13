# User-kNN collaborative scores for candidates of a part (val/test or a train feed range).
#   sim(A, u) = idf^2-weighted overlap of feed A's own history with user u's history (cosine-normalised), own user excluded;
#   score_K(A, x) = sum over the K most similar users of sim * [x in H_u];  n_K = number of those users having x.
# Output ./tmp/cup7/cf/{part}_cf.npy (float32, cols: s100, n100, s1000, n1000, simsum100, simsum1000, log1p(df_x), in_hist_flag)
# Usage: python cf_score.py <part> [feed_lo feed_hi] [nproc]
import numpy as np, scipy.sparse as sp, sys, os, time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = './tmp/cup7/cf'
part = sys.argv[1]
t0 = time.time()
items = np.load(f'{OUT}/items.npy')
indptr = np.load(f'{OUT}/X_indptr.npy')
idx = np.load(f'{OUT}/X_idx.npy', mmap_mode='r')
tindptr = np.load(f'{OUT}/XT_indptr.npy')
tidx = np.load(f'{OUT}/XT_idx.npy', mmap_mode='r')
df = np.load(f'{OUT}/df.npy')
NU = len(indptr) - 1
NI = len(items)
idf = np.log(NU / np.maximum(df, 1)).astype(np.float32)
idf2 = idf * idf
XT = sp.csr_matrix((np.ones(len(tidx), np.float32), tidx, tindptr), shape=(NI, NU))
# user norms: sqrt(sum idf^2 over the user's items)
cs = np.r_[0.0, np.cumsum(idf2[np.asarray(idx)].astype(np.float64))]
unorm = np.sqrt(np.maximum(cs[indptr[1:]] - cs[indptr[:-1]], 1e-9)).astype(np.float32)
del cs
d = load(part, ['c_off', 'c_item', 'h_off', 'h_item'])
coff = np.asarray(d['c_off'])
hoff = np.asarray(d['h_off'])
F = len(coff) - 1
uc = np.load(f'{OUT}/ucode_{part}.npy')
LO = int(sys.argv[2]) if len(sys.argv) > 3 else 0
HI = int(sys.argv[3]) if len(sys.argv) > 3 else F
NP = int(sys.argv[4]) if len(sys.argv) > 4 else 20
DFMAX = int(os.environ.get('CF_DFMAX', '0'))
print('loaded', round(time.time() - t0, 1), 'users', NU, 'items', NI, 'feeds', LO, HI, flush=True)
KS = (100, 1000)


def code_of(it):
    p = np.clip(np.searchsorted(items, it), 0, NI - 1)
    ok = items[p] == it
    return p, ok


def work(a):
    b = min(a + 400, HI)
    n = b - a
    hi_ = np.asarray(d['h_item'][hoff[a] : hoff[b]]).astype(np.int64)
    H = np.diff(hoff[a : b + 1])
    hc, hok = code_of(hi_)
    hf = np.repeat(np.arange(n), H)
    key = np.unique(hf[hok].astype(np.int64) * NI + hc[hok])
    qf = key // NI
    qi = key % NI
    if DFMAX:
        keep = df[qi] <= DFMAX
        qf, qi = qf[keep], qi[keep]
    Q = sp.csr_matrix((idf2[qi], (qf, qi)), shape=(n, NI))
    qn = np.sqrt(np.maximum(np.asarray(Q.sum(1)).ravel(), 1e-9))
    G = (Q @ XT).tocsr()
    rows_c = np.arange(coff[a], coff[b])
    L = np.diff(coff[a : b + 1])
    cf_ = np.repeat(np.arange(n), L)
    cc, cok = code_of(np.asarray(d['c_item'][coff[a] : coff[b]]).astype(np.int64))
    out = np.zeros((len(rows_c), 8), np.float32)
    out[:, 6] = np.where(cok, np.log1p(df[cc]), 0)
    out[:, 7] = cok
    cols, cinv = np.unique(cc[cok], return_inverse=True)
    XTc = XT[cols]  # (ncols, NU)
    res = {}
    for K in KS:
        r_, c_, v_ = [], [], []
        simsum = np.zeros(n, np.float32)
        for i in range(n):
            s, e = G.indptr[i], G.indptr[i + 1]
            if e == s:
                continue
            cu = G.indices[s:e]
            v = G.data[s:e] / (qn[i] * unorm[cu])
            v[cu == uc[a + i]] = 0.0  # own user out
            if len(v) > K:
                top = np.argpartition(v, len(v) - K)[len(v) - K :]
                cu = cu[top]
                v = v[top]
            m = v > 0
            cu = cu[m]
            v = v[m]
            r_.append(np.full(len(cu), i, np.int32))
            c_.append(cu)
            v_.append(v)
            simsum[i] = v.sum()
        if not r_:
            continue
        Gk = sp.csr_matrix((np.concatenate(v_), (np.concatenate(r_), np.concatenate(c_))), shape=(n, NU))
        S = (XTc @ Gk.T.tocsr()).tocsr()  # (ncols, n): sum of sims of top-K users having x
        Gb = Gk.copy()
        Gb.data[:] = 1.0
        Nn = (XTc @ Gb.T.tocsr()).tocsr()
        j = 0 if K == KS[0] else 2
        out[cok, j] = np.asarray(S[cinv, cf_[cok]]).ravel()
        out[cok, j + 1] = np.asarray(Nn[cinv, cf_[cok]]).ravel()
        out[:, 4 + (0 if K == KS[0] else 1)] = simsum[cf_]
    return a, out


if __name__ == '__main__':
    N0 = int(coff[LO])
    N1 = int(coff[HI])
    M = np.zeros((N1 - N0, 8), np.float32)
    jobs = list(range(LO, HI, 400))
    done = 0
    with Pool(NP) as pool:
        for a, out in pool.imap_unordered(work, jobs):
            M[coff[a] - N0 : coff[a] - N0 + len(out)] = out
            done += 1
            if done % 20 == 0:
                print(f'  {done}/{len(jobs)} chunks {time.time() - t0:.0f}s', flush=True)
    tag = part if (LO == 0 and HI == F) else f'{part}_{LO}_{HI}'
    np.save(f'{OUT}/{tag}_cf.npy', M)
    print(
        part,
        'rows',
        len(M),
        '| item in histories',
        round(float(M[:, 7].mean()), 4),
        '| s100>0',
        round(float((M[:, 0] > 0).mean()), 4),
        '| s1000>0',
        round(float((M[:, 2] > 0).mean()), 4),
        'done',
        round(time.time() - t0, 1),
        flush=True,
    )
