# User-level item-item co-occurrence ("users who viewed X also viewed h") for val/test candidates x own history. Own user excluded.
import sys, os, time, json
import numpy as np, scipy.sparse as sp

D = "work/fresh_1113/data"
t0 = time.time()
SP = ["train", "val", "test"]
BUILD = not os.path.exists(f"{D}/cf_keys.npy")
vtc = np.unique(
    np.concatenate([np.load(f"{D}/{s}/c_item_id.npy") for s in ["val", "test"]])
)
vth = np.unique(
    np.concatenate([np.load(f"{D}/{s}/h_item_id.npy") for s in ["val", "test"]])
)
need = np.union1d(vtc, vth)
print("need items", len(need), "cand", len(vtc), "hist", len(vth), flush=True)
assert len(need) < 2**23


def nidx(x):
    j = np.searchsorted(need, x)
    j[j >= len(need)] = 0
    return np.where(need[j] == x, j, -1)


# user rows
uids = []
for si, s in enumerate(SP):
    u = np.load(f"{D}/{s}/user_id.npy").astype(np.int64)
    f = np.load(f"{D}/{s}/feed_id.npy").astype(np.int64)
    uids.append(np.where(u > 0, u, -(f + 1)))
allu = np.unique(np.concatenate(uids))
rows = {s: np.searchsorted(allu, uids[i]) for i, s in enumerate(SP)}
NR = len(allu)
print("rows", NR, flush=True)
if BUILD:
    parts = []
    for s in SP:
        H = np.load(f"{D}/{s}/H.npy").astype(np.int64)
        hoff = np.r_[0, np.cumsum(H)]
        hi = np.load(f"{D}/{s}/h_item_id.npy", mmap_mode="r")
        CH = 300000
        for a in range(0, len(H), CH):
            b = min(len(H), a + CH)
            x = np.asarray(hi[hoff[a] : hoff[b]])
            j = nidx(x)
            ok = j >= 0
            r = np.repeat(rows[s][a:b], H[a:b])[ok]
            parts.append(np.unique((r.astype(np.int64) << 23) | j[ok]))
        print(
            s,
            "pairs so far",
            sum(len(p) for p in parts),
            round(time.time() - t0),
            flush=True,
        )
    K = np.unique(np.concatenate(parts))
    del parts
    np.save(f"{D}/cf_keys.npy", K)
else:
    K = np.load(f"{D}/cf_keys.npy")
print("unique user-item", len(K), round(time.time() - t0), flush=True)
r = (K >> 23).astype(np.int32)
it = (K & ((1 << 23) - 1)).astype(np.int32)
A = sp.csr_matrix(
    (np.ones(len(K), np.int32), it, np.r_[0, np.cumsum(np.bincount(r, minlength=NR))]),
    shape=(NR, len(need)),
).tocsc()
del r, it
npop = np.diff(A.indptr).astype(np.float64)
print("csc built", round(time.time() - t0), flush=True)
NAMES = [
    "cf_sumP",
    "cf_maxP",
    "cf_nnz",
    "cf_sumcos",
    "cf_maxcos",
    "cf_top3cos",
    "cf_sumcond",
    "cf_maxcond",
    "cf_wcos",
    "cf_cos_l10",
    "cf_cos_rec",
    "cf_cos_search",
    "cf_cos_contact",
    "cf_lognX",
    "cf_argmax",
    "cf_meancos",
    "cf_own",
]
for s in ["val", "test"]:
    M = np.load(f"{D}/{s}/M.npy").astype(np.int64)
    H = np.load(f"{D}/{s}/H.npy").astype(np.int64)
    coff = np.r_[0, np.cumsum(M)]
    hoff = np.r_[0, np.cumsum(H)]
    ci = nidx(np.load(f"{D}/{s}/c_item_id.npy"))
    hi = nidx(np.load(f"{D}/{s}/h_item_id.npy"))
    ht = np.load(f"{D}/{s}/h_etype.npy")
    hs = np.load(f"{D}/{s}/h_esrc.npy")
    X = np.zeros((len(ci), len(NAMES)), np.float32)
    for i in range(len(M)):
        c = ci[coff[i] : coff[i + 1]]
        own = np.zeros(len(c))
        kq = (np.int64(rows[s][i]) << 23) | c
        p = np.searchsorted(K, kq)
        p[p >= len(K)] = 0
        own = (K[p] == kq).astype(np.float64)
        nX = npop[c] - own
        X[coff[i] : coff[i + 1], 13] = np.log1p(nX)
        X[coff[i] : coff[i + 1], 16] = own
        if H[i] == 0:
            continue
        h = hi[hoff[i] : hoff[i + 1]]
        t = ht[hoff[i] : hoff[i + 1]]
        sr = hs[hoff[i] : hoff[i + 1]]
        hu, first, inv = np.unique(h, return_index=True, return_inverse=True)
        P = (A[:, c].T @ A[:, hu]).toarray().astype(np.float64) - own[
            :, None
        ]  # own row holds every hu
        P = np.maximum(P, 0)
        nh = np.maximum(npop[hu] - 1, 0)
        cos = P / np.sqrt((nX[:, None] + 5) * (nh[None, :] + 5))
        cond = P / (nh[None, :] + 10)
        w = 0.97**first
        f_rec = np.bincount(inv, weights=((t == 1) & (sr == 1)), minlength=len(hu)) > 0
        f_se = np.bincount(inv, weights=((t == 1) & (sr == 2)), minlength=len(hu)) > 0
        f_ct = np.bincount(inv, weights=((t == 4) | (t == 7)), minlength=len(hu)) > 0
        o = X[coff[i] : coff[i + 1]]
        o[:, 0] = P.sum(1)
        o[:, 1] = P.max(1)
        o[:, 2] = (P > 0).sum(1)
        o[:, 3] = cos.sum(1)
        o[:, 4] = cos.max(1)
        k3 = min(3, cos.shape[1])
        o[:, 5] = np.sort(cos, 1)[:, -k3:].mean(1)
        o[:, 6] = cond.sum(1)
        o[:, 7] = cond.max(1)
        o[:, 8] = (cos * w[None, :]).sum(1)
        o[:, 9] = cos[:, first < 10].sum(1)
        o[:, 10] = cos[:, f_rec].sum(1)
        o[:, 11] = cos[:, f_se].sum(1)
        o[:, 12] = cos[:, f_ct].sum(1)
        o[:, 14] = first[cos.argmax(1)] / 256.0
        o[:, 15] = cos.mean(1)
        if i % 4000 == 0:
            print(s, i, len(M), round(time.time() - t0), flush=True)
    np.save(f"{D}/feat/{s}_cf.npy", X)
    print(s, "saved", X.shape, "nnz rows", (X[:, 2] > 0).mean().round(4), flush=True)
json.dump(NAMES, open(f"{D}/feat/cf_names.json", "w"))
print("done", round(time.time() - t0), flush=True)
