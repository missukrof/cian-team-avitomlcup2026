# Leak-safe window co-visitation for ALL feeds (train/val/test), computed on the fly from an inverted index over the de-leaked token corpus.
# For candidate X and each of the user's last KH history items h: number of places in other histories where X occurs within +-W of h.
import sys, os, time, json
import numpy as np
from multiprocessing import Pool

D = "work/fresh_1113/data"
O = f"{D}/i2v"
t0 = time.time()
SP = ["train", "val", "test"]
NW = int(sys.argv[1]) if len(sys.argv) > 1 else 8
W = 3
KH = 40
CAP = 1500
Hs = {s: np.load(f"{D}/{s}/H.npy").astype(np.int64) for s in SP}
Ms = {s: np.load(f"{D}/{s}/M.npy").astype(np.int64) for s in SP}
base = {}
b0 = 0
f0 = 0
fbase = {}
for s in SP:
    base[s] = b0
    fbase[s] = f0
    b0 += int(Hs[s].sum())
    f0 += len(Hs[s])
tok = np.concatenate([np.load(f"{O}/{s}_tok.npy") for s in SP])
G = len(tok)
fid = np.concatenate(
    [np.repeat(np.arange(len(Hs[s]), dtype=np.int32) + fbase[s], Hs[s]) for s in SP]
)
V = int(np.load(f"{O}/vocab.npy").shape[0])
print("corpus", G, "vocab", V, round(time.time() - t0), flush=True)
PF = f"{O}/post_pos.npy"
if not os.path.exists(PF):
    valid = np.flatnonzero(tok >= 0).astype(np.int32)
    order = np.argsort(tok[valid], kind="stable")
    pos = valid[order]
    del order, valid
    ptr = np.r_[0, np.cumsum(np.bincount(tok[tok >= 0], minlength=V))].astype(np.int64)
    np.save(PF, pos)
    np.save(f"{O}/post_ptr.npy", ptr)
else:
    pos = np.load(PF)
    ptr = np.load(f"{O}/post_ptr.npy")
print("postings", len(pos), round(time.time() - t0), flush=True)
offs = np.array([-3, -2, -1, 1, 2, 3], np.int64)


def feats(c, g0, n):
    # c: candidate tokens of the feed; g0,n: global start and length of the feed's history
    out = np.zeros((len(c), 8), np.float32)
    h = tok[g0 : g0 + min(n, KH)]
    ok = h >= 0
    if not ok.any() or not (c >= 0).any():
        return out
    hu, first = np.unique(h[ok], return_index=True)
    first = np.flatnonzero(ok)[first]
    cnt = ptr[hu + 1] - ptr[hu]
    take = np.minimum(cnt, CAP)
    scale = cnt / np.maximum(take, 1)
    tot = int(take.sum())
    if tot == 0:
        return out
    hi = np.repeat(np.arange(len(hu)), take)
    occ = pos[
        np.repeat(ptr[hu], take)
        + (np.arange(tot) - np.repeat(np.cumsum(take) - take, take))
    ].astype(np.int64)
    nb = occ[:, None] + offs[None, :]
    inb = (nb >= 0) & (nb < G)
    nbc = np.clip(nb, 0, G - 1)
    same = inb & (fid[nbc] == fid[occ][:, None])
    nt = tok[nbc]
    cu, cinv = np.unique(c, return_inverse=True)
    j = np.searchsorted(cu, nt)
    j[j >= len(cu)] = 0
    hit = same & (cu[j] == nt) & (nt >= 0)
    if not hit.any():
        return out
    r, k = np.nonzero(hit)
    d = (k < 3).astype(
        np.int64
    )  # offset<0 => neighbor is NEWER than h (target viewed after ctx) -> d=1
    key = (j[r, k].astype(np.int64) * len(hu) + hi[r]) * 2 + d
    u, inv = np.unique(key, return_inverse=True)
    v = np.bincount(inv, weights=scale[hi[r]], minlength=len(u))
    ud = u % 2
    uh = (u // 2) % len(hu)
    uc = (u // 2) // len(hu)
    w = 0.9 ** first[uh]
    F = np.zeros((len(cu), 8), np.float64)
    for dd in (0, 1):
        m = ud == dd
        F[:, dd * 4 + 0] = np.bincount(uc[m], weights=v[m], minlength=len(cu))
        F[:, dd * 4 + 1] = np.bincount(uc[m], minlength=len(cu))
        F[:, dd * 4 + 2] = np.bincount(
            uc[m], weights=np.log1p(v[m]) * w[m], minlength=len(cu)
        )
        F[:, dd * 4 + 3] = np.bincount(
            uc[m], weights=v[m] * (first[uh[m]] < 5), minlength=len(cu)
        )
    return (F[cinv] * (c >= 0)[:, None]).astype(np.float32)


def work(args):
    s, a, b = args
    ct = np.load(f"{O}/{s}_ctok.npy", mmap_mode="r")
    coff = np.r_[0, np.cumsum(Ms[s])]
    hoff = np.r_[0, np.cumsum(Hs[s])]
    X = np.load(f"{D}/feat/{s}_covis2.npy", mmap_mode="r+")
    for i in range(a, b):
        X[coff[i] : coff[i + 1]] = np.minimum(
            feats(
                np.asarray(ct[coff[i] : coff[i + 1]]).astype(np.int64),
                base[s] + hoff[i],
                int(Hs[s][i]),
            ),
            60000,
        ).astype(np.float16)
    X.flush()
    return b


for s in sys.argv[2].split(",") if len(sys.argv) > 2 else ["val", "test", "train"]:
    N = len(Ms[s])
    out = f"{D}/feat/{s}_covis2.npy"
    np.lib.format.open_memmap(
        out, mode="w+", dtype=np.float16, shape=(int(Ms[s].sum()), 8)
    ).flush()
    CH = 2000
    tasks = [(s, a, min(N, a + CH)) for a in range(0, N, CH)]
    with Pool(NW) as pool:
        for k, b in enumerate(pool.imap(work, tasks)):
            if k % 100 == 0:
                print(s, "feeds", b, N, round(time.time() - t0), flush=True)
    print(s, "done", round(time.time() - t0), flush=True)
print("done", flush=True)
