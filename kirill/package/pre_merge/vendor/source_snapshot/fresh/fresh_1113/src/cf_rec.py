# Variant of user-level co-occurrence: candidate side restricted to REC-CLICK events (type 1, source 1): "users who clicked X in recommendations also have h in history".
import sys, os, time, json
import numpy as np, scipy.sparse as sp

D = "work/fresh_1113/data"
t0 = time.time()
SP = ["train", "val", "test"]
vtc = np.unique(
    np.concatenate([np.load(f"{D}/{s}/c_item_id.npy") for s in ["val", "test"]])
)
vth = np.unique(
    np.concatenate([np.load(f"{D}/{s}/h_item_id.npy") for s in ["val", "test"]])
)
need = np.union1d(vtc, vth)


def nidx(x):
    j = np.searchsorted(need, x)
    j[j >= len(need)] = 0
    return np.where(need[j] == x, j, -1)


uids = []
for s in SP:
    u = np.load(f"{D}/{s}/user_id.npy").astype(np.int64)
    f = np.load(f"{D}/{s}/feed_id.npy").astype(np.int64)
    uids.append(np.where(u > 0, u, -(f + 1)))
allu = np.unique(np.concatenate(uids))
rows = {s: np.searchsorted(allu, uids[i]) for i, s in enumerate(SP)}
NR = len(allu)
K = np.load(f"{D}/cf_keys.npy")
KR = f"{D}/cf_keys_rec.npy"
if not os.path.exists(KR):
    parts = []
    for s in SP:
        H = np.load(f"{D}/{s}/H.npy").astype(np.int64)
        hoff = np.r_[0, np.cumsum(H)]
        hi = np.load(f"{D}/{s}/h_item_id.npy", mmap_mode="r")
        ht = np.load(f"{D}/{s}/h_etype.npy", mmap_mode="r")
        hs = np.load(f"{D}/{s}/h_esrc.npy", mmap_mode="r")
        CH = 300000
        for a in range(0, len(H), CH):
            b = min(len(H), a + CH)
            x = np.asarray(hi[hoff[a] : hoff[b]])
            j = nidx(x)
            ok = (
                (j >= 0)
                & (np.asarray(ht[hoff[a] : hoff[b]]) == 1)
                & (np.asarray(hs[hoff[a] : hoff[b]]) == 1)
            )
            parts.append(
                np.unique(
                    (np.repeat(rows[s][a:b], H[a:b])[ok].astype(np.int64) << 23) | j[ok]
                )
            )
    Kr = np.unique(np.concatenate(parts))
    del parts
    np.save(KR, Kr)
else:
    Kr = np.load(KR)
print(
    "user-item pairs all",
    len(K),
    "rec-click",
    len(Kr),
    round(time.time() - t0),
    flush=True,
)


def mat(Kx):
    r = (Kx >> 23).astype(np.int32)
    it = (Kx & ((1 << 23) - 1)).astype(np.int32)
    return sp.csr_matrix(
        (
            np.ones(len(Kx), np.int32),
            it,
            np.r_[0, np.cumsum(np.bincount(r, minlength=NR))],
        ),
        shape=(NR, len(need)),
    ).tocsc()


A = mat(K)
R = mat(Kr)
npop = np.diff(A.indptr).astype(np.float64)
npr = np.diff(R.indptr).astype(np.float64)
print("built", round(time.time() - t0), flush=True)
NAMES = [
    "cr_sumP",
    "cr_maxP",
    "cr_nnz",
    "cr_sumcos",
    "cr_maxcos",
    "cr_wcos",
    "cr_cos_l10",
    "cr_lognXrec",
    "cr_recshare",
    "cr_sumcond",
]
for s in ["val", "test"]:
    M = np.load(f"{D}/{s}/M.npy").astype(np.int64)
    H = np.load(f"{D}/{s}/H.npy").astype(np.int64)
    coff = np.r_[0, np.cumsum(M)]
    hoff = np.r_[0, np.cumsum(H)]
    ci = nidx(np.load(f"{D}/{s}/c_item_id.npy"))
    hi = nidx(np.load(f"{D}/{s}/h_item_id.npy"))
    X = np.zeros((len(ci), len(NAMES)), np.float32)
    for i in range(len(M)):
        c = ci[coff[i] : coff[i + 1]]
        kq = (np.int64(rows[s][i]) << 23) | c
        p = np.searchsorted(Kr, kq)
        p[p >= len(Kr)] = 0
        own = (Kr[p] == kq).astype(np.float64)
        nX = npr[c] - own
        o = X[coff[i] : coff[i + 1]]
        o[:, 7] = np.log1p(nX)
        o[:, 8] = nX / (npop[c] + 1.0)
        if H[i] == 0:
            continue
        h = hi[hoff[i] : hoff[i + 1]]
        hu, first = np.unique(h, return_index=True)
        P = (R[:, c].T @ A[:, hu]).toarray().astype(np.float64) - own[:, None]
        P = np.maximum(P, 0)
        nh = np.maximum(npop[hu] - 1, 0)
        cos = P / np.sqrt((nX[:, None] + 5) * (nh[None, :] + 5))
        w = 0.97**first
        o[:, 0] = P.sum(1)
        o[:, 1] = P.max(1)
        o[:, 2] = (P > 0).sum(1)
        o[:, 3] = cos.sum(1)
        o[:, 4] = cos.max(1)
        o[:, 5] = (cos * w[None, :]).sum(1)
        o[:, 6] = cos[:, first < 10].sum(1)
        o[:, 9] = (P / (nh[None, :] + 10)).sum(1)
    np.save(f"{D}/feat/{s}_cfrec.npy", X)
    print(
        s, "saved", (X[:, 2] > 0).mean().round(4), round(time.time() - t0), flush=True
    )
json.dump(NAMES, open(f"{D}/feat/cfrec_names.json", "w"))
print("done", flush=True)
