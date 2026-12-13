# calib_q.py SRC ... : fact/expected clicks on val (clean feeds) by within-feed quintile of f4, smax, f1, ucos, ist2 n==0.
# SRC = run[:tag] (score c+0.25p) or sub:NAME (fresh2_1117/subs/NAME_val.npy, stacker score). expected = softmax(score) within feed * clicks in feed
import numpy as np, sys, os, json, pandas as pd

D = "work/fresh_1113/data"
M = np.load(f"{D}/val/M.npy").astype(np.int64)
fx = np.repeat(np.arange(len(M)), M)
y = np.load(f"{D}/val/c_target.npy").astype(np.float64)
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")[fx].astype(bool)
nm = json.load(open(f"{D}/feat/test_v1_names.json"))
X = np.load(f"{D}/feat/val_v1_X.npy", mmap_mode="r")
I = np.load(f"{D}/feat/val_ist2.npy", mmap_mode="r")
Q = {}
for c in ["f4", "smax", "f1", "ucos"]:
    v = np.asarray(X[:, nm.index(c)], dtype=np.float64)
    Q[c] = np.minimum(
        (pd.Series(v).groupby(fx).rank(pct=True).to_numpy() * 5).astype(int), 4
    )
cold = np.asarray(I[:, 0]) == 0
npos = np.bincount(fx, y)
st = np.r_[0, np.cumsum(M)[:-1]]


def sc(a):
    if a.startswith("sub:"):
        return np.load(f"work/fresh2_1117/subs/{a[4:]}_val.npy").astype(np.float64)
    r, t = (a.split(":") + ["best"])[:2]
    root = (
        "work/fresh2_1117/runs"
        if os.path.isdir(f"work/fresh2_1117/runs/{r}")
        else "work/fresh_1113/runs"
    )
    P = np.load(f"{root}/{r}/val_pred_{t}.npy").astype(np.float64)
    return P[:, 0] + 0.25 * P[:, 1]


print("quintile 0 = lowest within feed; cells: fact/expected for Q0 .. Q4", flush=True)
for a in sys.argv[1:]:
    s = sc(a)
    mx = np.maximum.reduceat(s, st)[fx]
    e = np.exp(s - mx)
    p = e / np.bincount(fx, e)[fx] * npos[fx]
    r_ = lambda m: y[m & clean].sum() / max(p[m & clean].sum(), 1e-9)
    out = " ".join(
        f"{c}[" + " ".join(f"{r_(Q[c] == q):.2f}" for q in range(5)) + "]" for c in Q
    )
    print(f"{a:22s} {out} cold {r_(cold):.2f}/{r_(~cold):.2f}", flush=True)
