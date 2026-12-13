# Exact user-level co-occurrence features for TRAIN feeds (own user excluded) -> data/feat/train_cf.npy (float16 memmap, 16 cols)
import sys, os, time, json
import numpy as np, scipy.sparse as sp
from multiprocessing import Pool

D = "work/fresh_1113/data"
t0 = time.time()
SP = ["train", "val", "test"]
NW = int(sys.argv[1]) if len(sys.argv) > 1 else 8
SH = 27
items = np.load(f"{D}/hist_items_u.npy")  # sorted unique history items (all splits)


def iidx(x):
    j = np.searchsorted(items, x)
    j[j >= len(items)] = 0
    return np.where(items[j] == x, j, -1)


uids = []
for s in SP:
    u = np.load(f"{D}/{s}/user_id.npy").astype(np.int64)
    f = np.load(f"{D}/{s}/feed_id.npy").astype(np.int64)
    uids.append(np.where(u > 0, u, -(f + 1)))
allu = np.unique(np.concatenate(uids))
rows = {s: np.searchsorted(allu, uids[i]) for i, s in enumerate(SP)}
NR = len(allu)
KF = f"{D}/cf_keys_full.npy"
if not os.path.exists(KF):
    parts = []
    for s in SP:
        H = np.load(f"{D}/{s}/H.npy").astype(np.int64)
        hoff = np.r_[0, np.cumsum(H)]
        hi = np.load(f"{D}/{s}/h_item_id.npy", mmap_mode="r")
        CH = 200000
        for a in range(0, len(H), CH):
            b = min(len(H), a + CH)
            x = np.asarray(hi[hoff[a] : hoff[b]])
            j = np.searchsorted(items, x)
            parts.append(
                np.unique((np.repeat(rows[s][a:b], H[a:b]).astype(np.int64) << SH) | j)
            )
        print(
            s, "pairs", sum(len(p) for p in parts), round(time.time() - t0), flush=True
        )
    K = np.unique(np.concatenate(parts))
    del parts
    np.save(KF, K)
else:
    K = np.load(KF)
print("unique user-item", len(K), round(time.time() - t0), flush=True)
r = (K >> SH).astype(np.int32)
it = (K & ((1 << SH) - 1)).astype(np.int32)
A = sp.csr_matrix(
    (np.ones(len(K), np.int8), it, np.r_[0, np.cumsum(np.bincount(r, minlength=NR))]),
    shape=(NR, len(items)),
).tocsc()
del r, it
npop = np.diff(A.indptr).astype(np.float64)
print("csc built", round(time.time() - t0), flush=True)
s = "train"
M = np.load(f"{D}/{s}/M.npy").astype(np.int64)
H = np.load(f"{D}/{s}/H.npy").astype(np.int64)
coff = np.r_[0, np.cumsum(M)]
hoff = np.r_[0, np.cumsum(H)]
CI = np.load(f"{D}/{s}/c_item_id.npy", mmap_mode="r")
HI = np.load(f"{D}/{s}/h_item_id.npy", mmap_mode="r")
HT = np.load(f"{D}/{s}/h_etype.npy", mmap_mode="r")
HS = np.load(f"{D}/{s}/h_esrc.npy", mmap_mode="r")
OUT = f"{D}/feat/train_cf.npy"
if not os.path.exists(OUT):
    np.lib.format.open_memmap(
        OUT, mode="w+", dtype=np.float16, shape=(int(coff[-1]), 16)
    ).flush()


def work(args):
    a, b = args
    X = np.load(OUT, mmap_mode="r+")
    for i in range(a, b):
        c = iidx(np.asarray(CI[coff[i] : coff[i + 1]]))
        cv = c >= 0
        cc = np.maximum(c, 0)
        o = np.zeros((len(c), 16), np.float32)
        kq = (np.int64(rows[s][i]) << SH) | cc
        p = np.searchsorted(K, kq)
        p[p >= len(K)] = 0
        own = ((K[p] == kq) & cv).astype(np.float64)
        nX = np.where(cv, npop[cc] - own, 0.0)
        o[:, 13] = np.log1p(nX)
        if H[i] > 0 and cv.any():
            h = iidx(np.asarray(HI[hoff[i] : hoff[i + 1]]))
            t = np.asarray(HT[hoff[i] : hoff[i + 1]])
            sr = np.asarray(HS[hoff[i] : hoff[i + 1]])
            hu, first, inv = np.unique(h, return_index=True, return_inverse=True)
            P = (
                A[:, cc].astype(np.int32).T @ A[:, hu].astype(np.int32)
            ).toarray().astype(np.float64) - own[:, None]
            P = np.maximum(P, 0) * cv[:, None]
            nh = np.maximum(npop[hu] - 1, 0)
            cos = P / np.sqrt((nX[:, None] + 5) * (nh[None, :] + 5))
            cond = P / (nh[None, :] + 10)
            w = 0.97**first
            f_rec = (
                np.bincount(inv, weights=((t == 1) & (sr == 1)), minlength=len(hu)) > 0
            )
            f_se = (
                np.bincount(inv, weights=((t == 1) & (sr == 2)), minlength=len(hu)) > 0
            )
            f_ct = (
                np.bincount(inv, weights=((t == 4) | (t == 7)), minlength=len(hu)) > 0
            )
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
        X[coff[i] : coff[i + 1]] = np.minimum(o, 60000).astype(np.float16)
    X.flush()
    return b


N = len(M)
CH = 2000
tasks = [(a, min(N, a + CH)) for a in range(0, N, CH)]
done_f = f"{D}/feat/train_cf.progress"
start = int(open(done_f).read()) if os.path.exists(done_f) else 0
tasks = [t for t in tasks if t[0] >= start]
with Pool(NW) as pool:
    for k, b in enumerate(pool.imap(work, tasks)):
        if k % 50 == 0:
            print("feeds", b, N, round(time.time() - t0), flush=True)
            open(done_f, "w").write(str(max(0, b - CH * NW * 2)))
open(done_f, "w").write(str(N))
print("done", round(time.time() - t0), flush=True)
