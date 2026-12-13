# Item-level click statistics for ALL splits as model inputs, leave-one-out for train rows (own impression removed).
import sys, os, time, json
import numpy as np

D = "work/fresh_1113/data"
O = f"{D}/i2v"
t0 = time.time()
SP = ["train", "val", "test"]
items = np.unique(
    np.concatenate([np.unique(np.load(f"{D}/{s}/c_item_id.npy")) for s in SP])
)
print("cand items", len(items), round(time.time() - t0), flush=True)
rate = np.load(f"{D}/istat_rate.npy")
pb = lambda p: np.minimum(
    np.searchsorted(
        np.array([1, 2, 3, 5, 8, 12, 20, 30, 45, 60, 80, 100, 130, 160, 200, 250]),
        p,
        side="right",
    ),
    16,
)
mb = lambda m: np.searchsorted(
    np.array([8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]), m, side="right"
)
M = np.load(f"{D}/train/M.npy").astype(np.int64)
off = np.r_[0, np.cumsum(M)]
ci = np.load(f"{D}/train/c_item_id.npy", mmap_mode="r")
cy = np.load(f"{D}/train/c_target.npy", mmap_mode="r")
cp = np.load(f"{D}/train/c_pos.npy", mmap_mode="r")
n = np.zeros(len(items))
c = np.zeros(len(items))
e = np.zeros(len(items))
CHF = 200000


def chunk(a, b):
    r0, r1 = off[a], off[b]
    j = np.searchsorted(items, np.asarray(ci[r0:r1]))
    y = np.asarray(cy[r0:r1]).astype(np.float64)
    ex = rate[pb(np.asarray(cp[r0:r1]).astype(np.int64)), mb(np.repeat(M[a:b], M[a:b]))]
    return j, y, ex


for a in range(0, len(M), CHF):
    b = min(len(M), a + CHF)
    j, y, ex = chunk(a, b)
    n += np.bincount(j, minlength=len(items))
    c += np.bincount(j, weights=y, minlength=len(items))
    e += np.bincount(j, weights=ex, minlength=len(items))
print("train totals", round(time.time() - t0), flush=True)
V = int(np.load(f"{O}/vocab.npy").shape[0])
pop = np.zeros(V)
for s in SP:
    t = np.load(f"{O}/{s}_tok.npy", mmap_mode="r")
    for a in range(0, len(t), 100_000_000):
        x = np.asarray(t[a : a + 100_000_000])
        pop += np.bincount(x[x >= 0], minlength=V)
expo = np.zeros(len(items))
for s in ["val", "test"]:
    expo += np.bincount(
        np.searchsorted(items, np.load(f"{D}/{s}/c_item_id.npy")), minlength=len(items)
    )
print("pop/expo", round(time.time() - t0), flush=True)


def write(s):
    Ms = np.load(f"{D}/{s}/M.npy").astype(np.int64)
    of = np.r_[0, np.cumsum(Ms)]
    cis = np.load(f"{D}/{s}/c_item_id.npy", mmap_mode="r")
    ct = np.load(f"{O}/{s}_ctok.npy", mmap_mode="r")
    X = np.lib.format.open_memmap(
        f"{D}/feat/{s}_ist2.npy", mode="w+", dtype=np.float16, shape=(int(of[-1]), 6)
    )
    for a in range(0, len(Ms), CHF):
        b = min(len(Ms), a + CHF)
        r0, r1 = of[a], of[b]
        if s == "train":
            j, y, ex = chunk(a, b)
            nn = n[j] - 1
            cc = c[j] - y
            ee = e[j] - ex
        else:
            j = np.searchsorted(items, np.asarray(cis[r0:r1]))
            nn = n[j]
            cc = c[j]
            ee = e[j]
        tk = np.asarray(ct[r0:r1])
        pp = np.where(tk >= 0, pop[np.maximum(tk, 0)], 0.0)
        X[r0:r1] = np.column_stack(
            [
                np.log1p(nn),
                np.log1p(cc),
                (cc + 1.0) / (np.maximum(ee, 0) + 1.0),
                20.0 * (cc + 0.5) / (nn + 25.0),
                np.log1p(pp),
                np.log1p(expo[j]),
            ]
        ).astype(np.float16)
    X.flush()
    print(s, "written", round(time.time() - t0), flush=True)


for s in SP:
    write(s)
print("done", flush=True)
