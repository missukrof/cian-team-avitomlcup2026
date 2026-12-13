# Pairwise target statistics from TRAIN labels: for (history item h -> candidate X): impressions n, expected clicks e (position-adjusted), clicks c.
# Query for val/test candidates against the user's recent history items.
import sys, os, time, json
import numpy as np

D = "work/fresh_1113/data"
t0 = time.time()
K = int(sys.argv[1]) if len(sys.argv) > 1 else 30
vtc = np.unique(
    np.concatenate([np.load(f"{D}/{s}/c_item_id.npy") for s in ["val", "test"]])
)
vth = np.unique(
    np.concatenate([np.load(f"{D}/{s}/h_item_id.npy") for s in ["val", "test"]])
)


def ix(a, x):
    j = np.searchsorted(a, x)
    j[j >= len(a)] = 0
    return np.where(a[j] == x, j, -1)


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


def recent_unique(hi, H, hoff, a, b):
    # first K events per feed, unique items per feed (keeps first occurrence); returns feed-local idx, item, rank
    Hk = np.minimum(H[a:b], K)
    f = np.repeat(np.arange(b - a), Hk)
    pos = np.arange(Hk.sum()) - np.repeat(np.cumsum(Hk) - Hk, Hk)
    src = np.repeat(hoff[a:b], Hk) + pos
    it = np.asarray(hi[hoff[a] : hoff[b]])[src - hoff[a]]
    key = f.astype(np.int64) << 32 | it.astype(np.int64)
    _, first = np.unique(key, return_index=True)
    first.sort()
    return f[first], it[first], pos[first]


KF = f"{D}/pte_keys.npy"
if not os.path.exists(KF):
    M = np.load(f"{D}/train/M.npy").astype(np.int64)
    H = np.load(f"{D}/train/H.npy").astype(np.int64)
    coff = np.r_[0, np.cumsum(M)]
    hoff = np.r_[0, np.cumsum(H)]
    ci = np.load(f"{D}/train/c_item_id.npy", mmap_mode="r")
    cy = np.load(f"{D}/train/c_target.npy", mmap_mode="r")
    cp = np.load(f"{D}/train/c_pos.npy", mmap_mode="r")
    hi = np.load(f"{D}/train/h_item_id.npy", mmap_mode="r")
    kk = []
    nn = []
    ee = []
    cc = []
    CH = 100000
    for a in range(0, len(M), CH):
        b = min(len(M), a + CH)
        x = ix(vtc, np.asarray(ci[coff[a] : coff[b]]))
        ok = x >= 0
        cf_ = np.repeat(np.arange(b - a), M[a:b])[ok]
        x = x[ok]
        y = np.asarray(cy[coff[a] : coff[b]])[ok].astype(np.float32)
        e = rate[
            pb(np.asarray(cp[coff[a] : coff[b]]).astype(np.int64)[ok]),
            mb(np.repeat(M[a:b], M[a:b])[ok]),
        ].astype(np.float32)
        hf, hit, _ = recent_unique(hi, H, hoff, a, b)
        h = ix(vth, hit)
        okh = h >= 0
        hf = hf[okh]
        h = h[okh]
        nh = np.bincount(hf, minlength=b - a)
        hs = np.r_[0, np.cumsum(nh)][:-1]
        reps = nh[cf_]
        tot = int(reps.sum())
        if tot == 0:
            continue
        cidx = np.repeat(np.arange(len(x)), reps)
        off = np.arange(tot) - np.repeat(np.cumsum(reps) - reps, reps)
        hidx = hs[cf_[cidx]] + off
        key = (h[hidx].astype(np.int64) << 22) | x[cidx]
        u, inv = np.unique(key, return_inverse=True)
        kk.append(u)
        nn.append(np.bincount(inv, minlength=len(u)).astype(np.float32))
        ee.append(
            np.bincount(inv, weights=e[cidx], minlength=len(u)).astype(np.float32)
        )
        cc.append(
            np.bincount(inv, weights=y[cidx], minlength=len(u)).astype(np.float32)
        )
        if (a // CH) % 4 == 0:
            print(
                "feeds",
                b,
                "pairs",
                sum(len(k) for k in kk),
                round(time.time() - t0),
                flush=True,
            )
    kall = np.concatenate(kk)
    del kk
    o = np.argsort(kall, kind="stable")
    kall = kall[o]
    st = np.r_[0, np.flatnonzero(np.diff(kall)) + 1]
    U = kall[st]
    N_ = np.add.reduceat(np.concatenate(nn)[o], st)
    E_ = np.add.reduceat(np.concatenate(ee)[o], st)
    C_ = np.add.reduceat(np.concatenate(cc)[o], st)
    del kall, o
    np.save(KF, U)
    np.save(f"{D}/pte_n.npy", N_)
    np.save(f"{D}/pte_e.npy", E_)
    np.save(f"{D}/pte_c.npy", C_)
else:
    U = np.load(KF)
    N_ = np.load(f"{D}/pte_n.npy")
    E_ = np.load(f"{D}/pte_e.npy")
    C_ = np.load(f"{D}/pte_c.npy")
print("unique pairs", len(U), "clicks", C_.sum(), round(time.time() - t0), flush=True)
NAMES = [
    "pt_n",
    "pt_e",
    "pt_c",
    "pt_ratio",
    "pt_ctr",
    "pt_nnz",
    "pt_cnz",
    "pt_maxc",
    "pt_wc",
    "pt_we",
    "pt_wratio",
    "pt_maxratio",
    "pt_top5c",
    "pt_top5ratio",
]
for s in ["val", "test"]:
    M = np.load(f"{D}/{s}/M.npy").astype(np.int64)
    H = np.load(f"{D}/{s}/H.npy").astype(np.int64)
    coff = np.r_[0, np.cumsum(M)]
    hoff = np.r_[0, np.cumsum(H)]
    ci = ix(vtc, np.load(f"{D}/{s}/c_item_id.npy"))
    hi = np.load(f"{D}/{s}/h_item_id.npy")
    X = np.zeros((len(ci), len(NAMES)), np.float32)
    for i in range(len(M)):
        if H[i] == 0:
            continue
        h_raw = hi[hoff[i] : hoff[i] + min(H[i], K)]
        _, fi = np.unique(h_raw, return_index=True)
        fi.sort()
        h = ix(vth, h_raw[fi]).astype(np.int64)
        c = ci[coff[i] : coff[i + 1]].astype(np.int64)
        q = ((h[None, :] << 22) | c[:, None]).ravel()
        p = np.searchsorted(U, q)
        p[p >= len(U)] = 0
        hit = U[p] == q
        n = np.where(hit, N_[p], 0).reshape(len(c), len(h))
        e = np.where(hit, E_[p], 0).reshape(len(c), len(h))
        cl = np.where(hit, C_[p], 0).reshape(len(c), len(h))
        w = 0.93**fi
        o = X[coff[i] : coff[i + 1]]
        o[:, 0] = n.sum(1)
        o[:, 1] = e.sum(1)
        o[:, 2] = cl.sum(1)
        o[:, 3] = (cl.sum(1) + 0.3) / (e.sum(1) + 0.3)
        o[:, 4] = (cl.sum(1) + 0.3) / (n.sum(1) + 15)
        o[:, 5] = (n > 0).sum(1)
        o[:, 6] = (cl > 0).sum(1)
        o[:, 7] = cl.max(1)
        o[:, 8] = (cl * w).sum(1)
        o[:, 9] = (e * w).sum(1)
        o[:, 10] = ((cl * w).sum(1) + 0.3) / ((e * w).sum(1) + 0.3)
        r = (cl + 0.2) / (e + 0.2)
        o[:, 11] = np.where(n > 0, r, 0).max(1)
        k5 = min(5, len(h))
        o[:, 12] = cl[:, :k5].sum(1)
        o[:, 13] = (cl[:, :k5].sum(1) + 0.3) / (e[:, :k5].sum(1) + 0.3)
    np.save(f"{D}/feat/{s}_pte.npy", X)
    print(
        s,
        "saved",
        "rows with pair impressions",
        (X[:, 0] > 0).mean().round(4),
        "with pair clicks",
        (X[:, 2] > 0).mean().round(4),
        round(time.time() - t0),
        flush=True,
    )
json.dump(NAMES, open(f"{D}/feat/pte_names.json", "w"))
print("done", flush=True)
