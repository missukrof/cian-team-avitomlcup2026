# prev2 features for TRAIN feeds: similarity of candidates to items the same user was shown in EARLIER train feeds (skipped / clicked).
import sys, os, time, json
import numpy as np
from multiprocessing import Pool

D = "work/fresh_1113/data"
RAW = "work/avito_jupyter_bundle/work/data/competition"
t0 = time.time()
NW = int(sys.argv[1]) if len(sys.argv) > 1 else 4
meta = json.load(open(f"{RAW}/train/item_embeddings/data.meta"))
E = np.memmap(
    f"{RAW}/train/item_embeddings/data.memmap",
    dtype=np.int8,
    mode="r",
    shape=tuple(meta["shape"]),
)
M = np.load(f"{D}/train/M.npy").astype(np.int64)
off = np.r_[0, np.cumsum(M)]
uid = np.load(f"{D}/train/user_id.npy")
ts = np.load(f"{D}/train/ts.npy")
CE = np.load(f"{D}/train/c_emb.npy", mmap_mode="r")
CC = np.load(f"{D}/train/c_cat.npy", mmap_mode="r")
CY = np.load(f"{D}/train/c_target.npy", mmap_mode="r")
CP = np.load(f"{D}/train/c_pos.npy", mmap_mode="r")
OUT = f"{D}/feat/train_prev2.npy"
if not os.path.exists(OUT):
    np.lib.format.open_memmap(
        OUT, mode="w+", dtype=np.float16, shape=(int(off[-1]), 14)
    ).flush()
idx = np.flatnonzero(uid != 0)
o = idx[np.lexsort((ts[idx], uid[idx]))]
u = uid[o]
st = np.r_[0, np.flatnonzero(np.diff(u)) + 1, len(u)]
groups = [(st[k], st[k + 1]) for k in range(len(st) - 1) if st[k + 1] - st[k] >= 2]
print("users with >=2 train feeds:", len(groups), round(time.time() - t0), flush=True)


def vecs(r):
    e = np.asarray(CE[r[0] : r[-1] + 1])
    ok = e >= 0
    v = np.zeros((len(e), 128), np.float32)
    if ok.any():
        v[ok] = np.asarray(E[np.sort(e[ok])]).astype(np.float32)[
            np.argsort(np.argsort(e[ok]))
        ]
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)


def work(chunk):
    X = np.load(OUT, mmap_mode="r+")
    for a, b in chunk:
        fs = o[a:b]
        cache = []
        for j, fi in enumerate(fs):
            r = np.arange(off[fi], off[fi + 1])
            v = vecs(r)
            y = np.asarray(CY[off[fi] : off[fi + 1]]) > 0
            p = np.asarray(CP[off[fi] : off[fi + 1]])
            ex = p <= p[y].max()
            cat = np.asarray(CC[off[fi] : off[fi + 1]]).astype(np.int64)
            past = [c for c in cache if c[0] < ts[fi]][-6:]
            if past:
                SK = np.concatenate([c[1] for c in past])
                CK = np.concatenate([c[2] for c in past])
                x = np.zeros((len(r), 14), np.float32)
                x[:, 0] = 1
                x[:, 1] = len(SK)
                x[:, 2] = len(CK)
                x[:, 10] = (ts[fi] - past[-1][0]) / 86400.0
                x[:, 11] = len(past)
                if len(SK):
                    Sm = v @ SK.T
                    x[:, 3] = Sm.max(1)
                    k3 = min(3, Sm.shape[1])
                    x[:, 4] = np.sort(Sm, 1)[:, -k3:].mean(1)
                    x[:, 5] = (Sm > 0.8).sum(1)
                    x[:, 12] = (v @ past[-1][1].T).max(1) if len(past[-1][1]) else 0
                if len(CK):
                    Cm = v @ CK.T
                    x[:, 6] = Cm.max(1)
                    k3 = min(3, Cm.shape[1])
                    x[:, 7] = np.sort(Cm, 1)[:, -k3:].mean(1)
                    x[:, 8] = (Cm > 0.8).sum(1)
                x[:, 9] = x[:, 6] - x[:, 3]
                cs = np.bincount(np.concatenate([c[3] for c in past]), minlength=64)
                ca = np.bincount(np.concatenate([c[4] for c in past]), minlength=64)
                x[:, 13] = np.where(ca[cat] > 0, cs[cat] / np.maximum(ca[cat], 1), -1)
                X[off[fi] : off[fi + 1]] = np.clip(x, -1, 60000).astype(np.float16)
            cache.append((ts[fi], v[ex & ~y], v[y], cat[ex & ~y], cat[ex]))
    X.flush()
    return len(chunk)


CH = 2000
chunks = [groups[i : i + CH] for i in range(0, len(groups), CH)]
with Pool(NW) as pool:
    done = 0
    for k, n in enumerate(pool.imap_unordered(work, chunks)):
        done += n
        if k % 20 == 0:
            print("users", done, len(groups), round(time.time() - t0), flush=True)
print("done", round(time.time() - t0), flush=True)
