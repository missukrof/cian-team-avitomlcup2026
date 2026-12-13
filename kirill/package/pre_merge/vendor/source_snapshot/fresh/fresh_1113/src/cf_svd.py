# Collaborative item factors: truncated SVD of the user x item view matrix (items = val/test candidates + their users' history items).
import sys, os, time, json
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds

D = "work/fresh_1113/data"
t0 = time.time()
KD = int(sys.argv[1]) if len(sys.argv) > 1 else 64
K = np.load(f"{D}/cf_keys.npy")
r = (K >> 23).astype(np.int32)
it = (K & ((1 << 23) - 1)).astype(np.int32)
NR = int(r.max()) + 1
NI = int(it.max()) + 1
pop = np.bincount(it, minlength=NI).astype(np.float64)
ulen = np.bincount(r, minlength=NR).astype(np.float64)
w = (1.0 / np.sqrt(pop[it] + 5.0)) * (1.0 / np.sqrt(ulen[r] + 5.0))
A = sp.csr_matrix(
    (w.astype(np.float32), it, np.r_[0, np.cumsum(np.bincount(r, minlength=NR))]),
    shape=(NR, NI),
)
del K, r, it, w
print("matrix", A.shape, A.nnz, round(time.time() - t0), flush=True)
U, S, Vt = svds(A, k=KD, tol=1e-3)
o = np.argsort(-S)
S = S[o]
V = (Vt[o].T * np.sqrt(S)[None, :]).astype(np.float32)
print("svd done", S[:5].round(3), S[-3:].round(3), round(time.time() - t0), flush=True)
np.save(f"{D}/cf_svd_V.npy", V)
del U, A
# need index (same construction as cf.py)
vtc = np.unique(
    np.concatenate([np.load(f"{D}/{s}/c_item_id.npy") for s in ["val", "test"]])
)
vth = np.unique(
    np.concatenate([np.load(f"{D}/{s}/h_item_id.npy") for s in ["val", "test"]])
)
need = np.union1d(vtc, vth)
if len(need) > V.shape[0]:
    V = np.concatenate([V, np.zeros((len(need) - V.shape[0], KD), np.float32)])
nrm = np.linalg.norm(V, axis=1)
Vn = V / np.maximum(nrm, 1e-9)[:, None]
has = (
    pop[: len(need)]
    if len(pop) >= len(need)
    else np.r_[pop, np.zeros(len(need) - len(pop))]
) > 0
NAMES = [
    "sv_max",
    "sv_mean",
    "sv_top3",
    "sv_decay",
    "sv_l10",
    "sv_max_rec",
    "sv_mean_rec",
    "sv_max_search",
    "sv_cos_meanall",
    "sv_cos_mean10",
    "sv_norm",
    "sv_has",
    "sv_argmax",
    "sv_cnt50",
    "sv_max_l3",
    "sv_hist_cov",
]
for s in ["val", "test"]:
    M = np.load(f"{D}/{s}/M.npy").astype(np.int64)
    H = np.load(f"{D}/{s}/H.npy").astype(np.int64)
    coff = np.r_[0, np.cumsum(M)]
    hoff = np.r_[0, np.cumsum(H)]
    ci = np.searchsorted(need, np.load(f"{D}/{s}/c_item_id.npy"))
    hi = np.searchsorted(need, np.load(f"{D}/{s}/h_item_id.npy"))
    ht = np.load(f"{D}/{s}/h_etype.npy")
    hs = np.load(f"{D}/{s}/h_esrc.npy")
    X = np.zeros((len(ci), len(NAMES)), np.float32)
    for i in range(len(M)):
        c = ci[coff[i] : coff[i + 1]]
        o_ = X[coff[i] : coff[i + 1]]
        o_[:, 10] = nrm[c]
        o_[:, 11] = has[c]
        if H[i] == 0:
            continue
        h = hi[hoff[i] : hoff[i + 1]]
        hv = has[h]
        o_[:, 15] = hv.mean()
        if hv.sum() == 0:
            continue
        Sm = Vn[c] @ Vn[h].T
        Sm[:, ~hv] = -1.0
        Sm[~has[c], :] = -1.0
        t = ht[hoff[i] : hoff[i + 1]]
        sr = hs[hoff[i] : hoff[i + 1]]
        n = len(h)
        o_[:, 0] = Sm.max(1)
        o_[:, 12] = Sm.argmax(1) / 256.0
        Sz = np.where(Sm > -1, Sm, 0.0)
        o_[:, 1] = Sz.sum(1) / hv.sum()
        k3 = min(3, n)
        o_[:, 2] = np.sort(Sm, 1)[:, -k3:].mean(1)
        w = (0.95 ** np.arange(n)) * hv
        o_[:, 3] = (Sz * w).sum(1) / max(w.sum(), 1e-9)
        o_[:, 4] = Sz[:, :10].sum(1) / max(hv[:10].sum(), 1)
        o_[:, 14] = Sm[:, :3].max(1)
        mr = (t == 1) & (sr == 1) & hv
        ms = (t == 1) & (sr == 2) & hv
        if mr.any():
            o_[:, 5] = Sm[:, mr].max(1)
            o_[:, 6] = Sz[:, mr].mean(1)
        if ms.any():
            o_[:, 7] = Sm[:, ms].max(1)
        ma = (Vn[h] * hv[:, None]).sum(0)
        o_[:, 8] = Vn[c] @ (ma / max(np.linalg.norm(ma), 1e-9))
        m10 = (Vn[h[:10]] * hv[:10, None]).sum(0)
        o_[:, 9] = Vn[c] @ (m10 / max(np.linalg.norm(m10), 1e-9))
        o_[:, 13] = (Sm > 0.5).sum(1)
    np.save(f"{D}/feat/{s}_svd{KD}.npy", X)
    print(s, "saved", round(time.time() - t0), flush=True)
json.dump(NAMES, open(f"{D}/feat/svd_names.json", "w"))
print("done", flush=True)
