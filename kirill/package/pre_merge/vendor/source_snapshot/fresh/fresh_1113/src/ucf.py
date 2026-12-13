# Personalised item CTR from train impressions: for candidate X, clicks/skips of users SIMILAR to the current user (cosine of user embeddings) on the very same item.
import sys, os, time, json
import numpy as np

D = "work/fresh_1113/data"
t0 = time.time()
CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 200
vtc = np.unique(
    np.concatenate([np.load(f"{D}/{s}/c_item_id.npy") for s in ["val", "test"]])
)
M = np.load(f"{D}/train/M.npy").astype(np.int64)
off = np.r_[0, np.cumsum(M)]
ci = np.load(f"{D}/train/c_item_id.npy", mmap_mode="r")
cy = np.load(f"{D}/train/c_target.npy", mmap_mode="r")
cp = np.load(f"{D}/train/c_pos.npy", mmap_mode="r")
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
PF = f"{D}/ucf_post.npz"
if not os.path.exists(PF):
    it = []
    fe = []
    yy = []
    ee = []
    CH = 200000
    for a in range(0, len(M), CH):
        b = min(len(M), a + CH)
        x = np.asarray(ci[off[a] : off[b]])
        j = np.searchsorted(vtc, x)
        j[j >= len(vtc)] = 0
        ok = vtc[j] == x
        it.append(j[ok].astype(np.int32))
        fe.append(np.repeat(np.arange(a, b, dtype=np.int32), M[a:b])[ok])
        yy.append(np.asarray(cy[off[a] : off[b]])[ok])
        ee.append(
            rate[
                pb(np.asarray(cp[off[a] : off[b]]).astype(np.int64)[ok]),
                mb(np.repeat(M[a:b], M[a:b])[ok]),
            ].astype(np.float32)
        )
    it = np.concatenate(it)
    fe = np.concatenate(fe)
    yy = np.concatenate(yy)
    ee = np.concatenate(ee)
    o = np.argsort(it, kind="stable")
    it = it[o]
    fe = fe[o]
    yy = yy[o]
    ee = ee[o]
    ptr = np.r_[0, np.cumsum(np.bincount(it, minlength=len(vtc)))]
    np.savez(PF, fe=fe, yy=yy, ee=ee, ptr=ptr)
else:
    z = np.load(PF)
    fe = z["fe"]
    yy = z["yy"]
    ee = z["ee"]
    ptr = z["ptr"]
print(
    "train impressions of val/test candidates:",
    len(fe),
    round(time.time() - t0),
    flush=True,
)
UE = np.load(f"{D}/train/user_emb.npy").astype(np.float32)
UE /= np.maximum(np.linalg.norm(UE, axis=1, keepdims=True), 1e-6)
UT = np.load(f"{D}/train/user_id.npy")
NAMES = [
    "uc_n",
    "uc_c",
    "uc_simmean",
    "uc_k5",
    "uc_k20",
    "uc_k20e",
    "uc_top10",
    "uc_maxsim_click",
    "uc_simdiff",
    "uc_n70",
    "uc_c70",
    "uc_top10sim",
    "uc_own",
]
for s in ["val", "test"]:
    Ms = np.load(f"{D}/{s}/M.npy").astype(np.int64)
    of = np.r_[0, np.cumsum(Ms)]
    cs = np.searchsorted(vtc, np.load(f"{D}/{s}/c_item_id.npy"))
    ue = np.load(f"{D}/{s}/user_emb.npy").astype(np.float32)
    ue /= np.maximum(np.linalg.norm(ue, axis=1, keepdims=True), 1e-6)
    us = np.load(f"{D}/{s}/user_id.npy")
    X = np.zeros((len(cs), len(NAMES)), np.float32)
    for i in range(len(Ms)):
        c = cs[of[i] : of[i + 1]]
        n = np.minimum(ptr[c + 1] - ptr[c], CAP)
        tot = int(n.sum())
        if tot == 0:
            continue
        ci_ = np.repeat(np.arange(len(c)), n)
        r = np.repeat(ptr[c], n) + (np.arange(tot) - np.repeat(np.cumsum(n) - n, n))
        f = fe[r]
        y = yy[r].astype(np.float64)
        e = ee[r].astype(np.float64)
        sim = (UE[f] @ ue[i]).astype(np.float64)
        own = (UT[f] == us[i]) & (us[i] != 0)
        w0 = (~own).astype(np.float64)
        B = lambda v: np.bincount(ci_, weights=v, minlength=len(c))
        o = X[of[i] : of[i + 1]]
        nn = B(w0)
        cc = B(w0 * y)
        o[:, 0] = nn
        o[:, 1] = cc
        o[:, 2] = B(w0 * sim) / np.maximum(nn, 1)
        o[:, 12] = B(own.astype(np.float64))
        w5 = w0 * np.exp(5 * (sim - 1))
        w20 = w0 * np.exp(20 * (sim - 1))
        o[:, 3] = (B(w5 * y) + 0.02) / (B(w5) + 1.0)
        o[:, 4] = (B(w20 * y) + 0.004) / (B(w20) + 0.2)
        o[:, 5] = (B(w20 * y) + 0.004) / (B(w20 * e) + 0.004)
        # top-10 nearest impressions per candidate
        order = np.lexsort((-sim * w0 + (1 - w0) * 9, ci_))
        rk = np.arange(tot) - np.repeat(np.cumsum(n) - n, n)
        top = np.zeros(tot, bool)
        top[order[rk < 10]] = True
        top &= w0 > 0
        o[:, 6] = (B(top * y) + 0.2) / (B(top.astype(np.float64)) + 5.0)
        o[:, 11] = B(top * sim) / np.maximum(B(top.astype(np.float64)), 1)
        mc = np.full(len(c), -1.0)
        np.maximum.at(mc, ci_[(y > 0) & (w0 > 0)], sim[(y > 0) & (w0 > 0)])
        o[:, 7] = mc
        sc_ = B(w0 * y * sim) / np.maximum(cc, 1)
        sn_ = B(w0 * (1 - y) * sim) / np.maximum(nn - cc, 1)
        o[:, 8] = np.where((cc > 0) & (nn > cc), sc_ - sn_, 0)
        h7 = (sim > 0.7) * w0
        o[:, 9] = B(h7)
        o[:, 10] = B(h7 * y)
    np.save(f"{D}/feat/{s}_ucf.npy", X)
    print(
        s,
        "saved rows with impressions",
        (X[:, 0] > 0).mean().round(4),
        round(time.time() - t0),
        flush=True,
    )
json.dump(NAMES, open(f"{D}/feat/ucf_names.json", "w"))
print("done", flush=True)
