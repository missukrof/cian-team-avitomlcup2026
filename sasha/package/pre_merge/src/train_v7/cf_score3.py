# "Similar users' impressions and clicks" features (float16, 10 cols): neighbours u of feed A by history overlap (as in cf_score2:
# cosine of idf^2-weighted item sets, own user excluded); for candidate x:
#   s_imp / n_imp = sum of sims / number of neighbours to whom x was SHOWN in a train feed (prod top),
#   s_clk / n_clk = the same for neighbours who CLICKED x in a train feed; f20 variants use the 20 most recent history events as the query.
#   base: train rows -> pairs of strictly earlier MSK days; val/test rows -> all train pairs (history pairs: train + val + test).
# cols: 0 s_imp 1 n_imp 2 s_clk 3 n_clk 4 s_imp_f20 5 n_imp_f20 6 s_clk_f20 7 n_clk_f20 8 limp 9 lclk
#   (s = log1p(100*sum), n = log1p(count), limp/lclk = log1p(#other users shown / clicked x in base))
# Usage: python cf_score3.py <part> [nproc]; output ./tmp/cup7/cf/{part}_cf3.npy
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
citems = np.load(f'{OUT}/cand_items.npy')
NC_ = len(citems)
INC = {
    p: (np.load(f'{OUT}/{p}T_indptr.npy'), np.load(f'{OUT}/{p}T_idx.npy'), np.load(f'{OUT}/{p}T_day.npy')) for p in 'IC'
}
OWN = {p: (np.load(f'{OUT}/{p}U_key.npy'), np.load(f'{OUT}/{p}U_day.npy')) for p in 'IC'}
d = load(part, ['c_off', 'c_item', 'h_off', 'h_item'])
coff = np.asarray(d['c_off'])
hoff = np.asarray(d['h_off'])
F = len(coff) - 1
uc = np.load(f'{OUT}/ucode_{part}.npy')
fday = np.load(f'{OUT}/fday_{part}.npy').astype(np.int64)
print(
    'loaded',
    round(time.time() - t0, 1),
    'feeds',
    F,
    'cand items',
    NC_,
    'imp pairs',
    len(INC['I'][1]),
    'click pairs',
    len(INC['C'][1]),
    flush=True,
)
CH = 400
NCOL = 10
G_ = {}


def sub(ip, ix, dy, dd, n_rows):
    if dd >= 100:
        return sp.csr_matrix((np.ones(len(ix), np.float32), ix, ip), shape=(n_rows, NU)), np.diff(ip)
    m = dy < dd
    ip2 = np.r_[
        0,
        np.cumsum(
            np.add.reduceat(m.astype(np.int32), np.minimum(ip[:-1], len(m) - 1)).astype(np.int64) * (np.diff(ip) > 0)
        ),
    ]
    return sp.csr_matrix((np.ones(int(m.sum()), np.float32), ix[m], ip2), shape=(n_rows, NU)), np.diff(ip2)


def make_base(dd):
    G_['XT'], _ = sub(tindptr, tidx, tday, dd, NI)
    w = idf2[idx] if dd >= 100 else idf2[idx] * (xday < dd)
    cs = np.r_[0.0, np.cumsum(w, dtype=np.float64)]
    G_['unorm'] = np.sqrt(np.maximum(cs[indptr[1:]] - cs[indptr[:-1]], 1e-9)).astype(np.float32)
    for p in 'IC':
        G_[p], G_[p + 'df'] = sub(*INC[p], dd, NC_)
    G_['dd'] = dd


def code_of(tab, it):
    p = np.clip(np.searchsorted(tab, it), 0, len(tab) - 1)
    return p, tab[p] == it


def work(ab):
    a, b = ab
    n = b - a
    XT = G_['XT']
    unorm = G_['unorm']
    dd = G_['dd']
    H = np.diff(hoff[a : b + 1])
    hi_ = np.asarray(d['h_item'][hoff[a] : hoff[b]]).astype(np.int64)
    hc, hok = code_of(items, hi_)
    hf = np.repeat(np.arange(n), H)
    hpos = np.arange(len(hi_)) - np.repeat(hoff[a:b] - hoff[a], H)
    L = np.diff(coff[a : b + 1])
    cf_ = np.repeat(np.arange(n), L)
    cc, cok = code_of(citems, np.asarray(d['c_item'][coff[a] : coff[b]]).astype(np.int64))
    out = np.zeros((len(cf_), NCOL), np.float32)
    q = uc[a:b][cf_].astype(np.int64) * NC_ + cc
    for j, p in [(8, 'I'), (9, 'C')]:
        key, kd = OWN[p]
        pp = np.clip(np.searchsorted(key, q), 0, len(key) - 1)
        own = cok & (key[pp] == q) & ((kd[pp] < dd) if dd < 100 else True)
        out[:, j] = np.log1p(np.maximum(np.where(cok, G_[p + 'df'][cc], 0) - own, 0))
    use = cok & (out[:, 8] > 0)
    if not use.any():
        return a, out
    cols, cinv = np.unique(cc[use], return_inverse=True)
    fu = cf_[use]
    Ic = G_['I'][cols]
    Cc = G_['C'][cols]
    for vi, msk in enumerate([hok, hok & (hpos < 20)]):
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
        G.eliminate_zeros()
        if G.nnz == 0:
            continue
        GT = G.T.tocsr()
        Gb = GT.copy()
        Gb.data[:] = 1.0
        for j0, M_ in [(0, Ic), (2, Cc)]:
            if M_.nnz == 0:
                continue
            S = (M_ @ GT).tocsr()
            Nn = (M_ @ Gb).tocsr()
            out[use, j0 + 4 * vi] = np.log1p(100.0 * np.asarray(S[cinv, fu]).ravel())
            out[use, j0 + 1 + 4 * vi] = np.log1p(np.asarray(Nn[cinv, fu]).ravel())
    return a, out


if __name__ == '__main__':
    N = int(coff[-1])
    M = np.lib.format.open_memmap(f'{OUT}/{part}_cf3.npy', mode='w+', dtype=np.float16, shape=(N, NCOL))
    plan = (
        [(127, 0, F)]
        if part != 'train'
        else [
            (int(dd), int(np.searchsorted(fday, dd, 'left')), int(np.searchsorted(fday, dd, 'right')))
            for dd in np.unique(fday)
        ]
    )
    for dd, lo, hi in plan:
        t1 = time.time()
        make_base(dd)
        if G_['I'].nnz == 0:
            print(f'day {dd}: empty base', flush=True)
            continue
        jobs = [(a, min(a + CH, hi)) for a in range(lo, hi, CH)]
        with Pool(NP) as pool:
            for a, out in pool.imap_unordered(work, jobs, chunksize=4):
                M[coff[a] : coff[a] + len(out)] = out
        seg = np.asarray(M[coff[lo] : coff[hi]], dtype=np.float32)
        print(
            f'day {dd}: feeds {hi - lo} | shown-to-others {(seg[:, 8] > 0).mean():.3f} clicked-by-others {(seg[:, 9] > 0).mean():.3f} s_imp>0 {(seg[:, 0] > 0).mean():.3f} s_clk>0 {(seg[:, 2] > 0).mean():.3f} | {time.time() - t1:.0f}s (total {time.time() - t0:.0f}s)',
            flush=True,
        )
    M.flush()
    print('done', round(time.time() - t0, 1), flush=True)
