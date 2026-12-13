# Item-level statistics (transductive): history popularity by event group; train impressions/clicks (position-adjusted); exposure counts.
import sys, os, time, json
import numpy as np

D = "work/fresh_1113/data"
t0 = time.time()
vt = np.unique(
    np.concatenate([np.load(f"{D}/{s}/c_item_id.npy") for s in ["val", "test"]])
)


def idx(x):
    j = np.searchsorted(vt, x)
    j[j >= len(vt)] = 0
    return np.where(vt[j] == x, j, -1)


G = ["h_all", "h_t1s1", "h_t1s2", "h_t1oth", "h_t4", "h_t7", "h_toth", "h_first20_t1s1"]
S = np.zeros((len(vt), len(G)), np.float32)
for s in ["train", "val", "test"]:
    H = np.load(f"{D}/{s}/H.npy").astype(np.int64)
    hoff = np.r_[0, np.cumsum(H)]
    hi = np.load(f"{D}/{s}/h_item_id.npy", mmap_mode="r")
    ht = np.load(f"{D}/{s}/h_etype.npy", mmap_mode="r")
    hs = np.load(f"{D}/{s}/h_esrc.npy", mmap_mode="r")
    CH = 50_000_000
    for a in range(0, len(hi), CH):
        x = np.asarray(hi[a : a + CH])
        t = np.asarray(ht[a : a + CH])
        sr = np.asarray(hs[a : a + CH])
        j = idx(x)
        ok = j >= 0
        j = j[ok]
        t = t[ok]
        sr = sr[ok]
        masks = [
            np.ones(len(j), bool),
            (t == 1) & (sr == 1),
            (t == 1) & (sr == 2),
            (t == 1) & (sr != 1) & (sr != 2),
            t == 4,
            t == 7,
            (t != 1) & (t != 4) & (t != 7),
        ]
        for g, mk in enumerate(masks):
            S[:, g] += np.bincount(j[mk], minlength=len(vt))
        # recency<20 within feed
        posin = (
            (np.arange(a, min(a + CH, len(hi))) - np.repeat(hoff[:-1], H)[a : a + CH])[
                ok
            ]
            if False
            else None
        )
    print(s, "hist done", round(time.time() - t0), flush=True)
# train impressions/clicks with position-adjusted expectation
M = np.load(f"{D}/train/M.npy").astype(np.int64)
ci = np.load(f"{D}/train/c_item_id.npy", mmap_mode="r")
y = np.load(f"{D}/train/c_target.npy", mmap_mode="r")
pos = np.load(f"{D}/train/c_pos.npy", mmap_mode="r")
ts = np.load(f"{D}/train/ts.npy")
N = len(ci)
CH = 40_000_000
Mrep_off = np.r_[0, np.cumsum(M)]
# base rate table by (pos bucket, M bucket)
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
cl = np.zeros((17, 12))
im = np.zeros((17, 12))
T = np.zeros((len(vt), 5), np.float64)  # n, clicks, expected, last_ts, first_ts
T[:, 3] = 0
T[:, 4] = 2e9
fe = 0
for a in range(0, N, CH):
    b = min(N, a + CH)
    f0 = np.searchsorted(Mrep_off, a, side="right") - 1
    f1 = np.searchsorted(Mrep_off, b, side="left")
    Mr = np.repeat(M[f0:f1], M[f0:f1])
    tr_ = np.repeat(ts[f0:f1], M[f0:f1])
    o0 = a - Mrep_off[f0]
    Mr = Mr[o0 : o0 + (b - a)]
    tr_ = tr_[o0 : o0 + (b - a)]
    p = pb(np.asarray(pos[a:b]).astype(np.int64))
    m_ = mb(Mr)
    yy = np.asarray(y[a:b]).astype(np.float64)
    np.add.at(cl, (p, m_), yy)
    np.add.at(im, (p, m_), 1.0)
print("base table done", round(time.time() - t0), flush=True)
rate = cl / np.maximum(im, 1)
for a in range(0, N, CH):
    b = min(N, a + CH)
    f0 = np.searchsorted(Mrep_off, a, side="right") - 1
    f1 = np.searchsorted(Mrep_off, b, side="left")
    Mr = np.repeat(M[f0:f1], M[f0:f1])
    tr_ = np.repeat(ts[f0:f1], M[f0:f1])
    o0 = a - Mrep_off[f0]
    Mr = Mr[o0 : o0 + (b - a)]
    tr_ = tr_[o0 : o0 + (b - a)]
    j = idx(np.asarray(ci[a:b]))
    ok = j >= 0
    j = j[ok]
    p = pb(np.asarray(pos[a:b]).astype(np.int64))[ok]
    m_ = mb(Mr)[ok]
    yy = np.asarray(y[a:b]).astype(np.float64)[ok]
    T[:, 0] += np.bincount(j, minlength=len(vt))
    T[:, 1] += np.bincount(j, weights=yy, minlength=len(vt))
    T[:, 2] += np.bincount(j, weights=rate[p, m_], minlength=len(vt))
    np.maximum.at(T[:, 3], j, tr_[ok])
    np.minimum.at(T[:, 4], j, tr_[ok])
print("train stats done", round(time.time() - t0), flush=True)
# exposure in val/test feeds
E = np.zeros((len(vt), 2), np.float32)
for k, s in enumerate(["val", "test"]):
    E[:, k] = np.bincount(idx(np.load(f"{D}/{s}/c_item_id.npy")), minlength=len(vt))
np.save(f"{D}/istat_vt.npy", vt)
np.save(f"{D}/istat_hist.npy", S)
np.save(f"{D}/istat_train.npy", T.astype(np.float32))
np.save(f"{D}/istat_expo.npy", E)
np.save(f"{D}/istat_rate.npy", rate)
print("saved", round(time.time() - t0), flush=True)
