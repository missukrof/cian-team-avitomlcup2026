# window co-visitation features for a split (query side of covis.py)
import sys, time, numpy as np

D = "work/fresh_1113/data"
split = sys.argv[1]
K = 40
t0 = time.time()
ck = np.load(f"{D}/covis_keys.npy")
cc = np.load(f"{D}/covis_cnt.npy")
vt = np.load(f"{D}/covis_vt.npy")
M = np.load(f"{D}/{split}/M.npy").astype(np.int64)
H = np.load(f"{D}/{split}/H.npy").astype(np.int64)
coff = np.r_[0, np.cumsum(M)]
hoff = np.r_[0, np.cumsum(H)]
ci = np.load(f"{D}/{split}/c_item_id.npy")
hi = np.load(f"{D}/{split}/h_item_id.npy")
cj = np.searchsorted(vt, ci)
out = np.zeros((len(ci), 8), np.float32)
for i in range(len(M)):
    h = hi[hoff[i] : hoff[i] + min(H[i], K)].astype(np.int64)
    if len(h) == 0:
        continue
    c = cj[coff[i] : coff[i + 1]].astype(np.int64)
    base = (h[None, :] << 23 | c[:, None]) << 1
    w = 0.9 ** np.arange(len(h), dtype=np.float32)
    for d in (0, 1):
        q = (base | d).ravel()
        p = np.searchsorted(ck, q)
        p[p >= len(ck)] = 0
        v = np.where(ck[p] == q, cc[p], 0).reshape(base.shape).astype(np.float32)
        o = out[coff[i] : coff[i + 1]]
        o[:, d * 4 + 0] = v.sum(1)
        o[:, d * 4 + 1] = (v > 0).sum(1)
        o[:, d * 4 + 2] = (np.log1p(v) * w).sum(1)
        o[:, d * 4 + 3] = v[:, :5].sum(1)
np.save(f"{D}/feat/{split}_covis.npy", out)
print("saved", split, out.shape, round(time.time() - t0), flush=True)
