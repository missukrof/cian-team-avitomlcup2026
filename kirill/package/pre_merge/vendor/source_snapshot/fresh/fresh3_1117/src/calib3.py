# calib3.py SRC ... : (1) distribution + single-feature within-feed NDCG of ist2 cols (pop, expo, n) on train sample / val / test;
# (2) fact/expected clicks on val clean by global bins of expo, pop, n, and feed-level M, H; cold x f4-quintile.
import numpy as np, sys, os, json, pandas as pd

sys.path.insert(0, "work/fresh_1113/src")
from nn import ndcg_np

D = "work/fresh_1113/data"
rg = np.random.default_rng(0)


def load(s, nf=None):
    M = np.load(f"{D}/{s}/M.npy").astype(np.int64)
    off = np.r_[0, np.cumsum(M)]
    fs = (
        np.arange(len(M))
        if nf is None
        else np.sort(rg.choice(len(M), nf, replace=False))
    )
    rows = (
        np.concatenate([np.arange(off[f], off[f + 1]) for f in fs])
        if nf
        else np.arange(off[-1])
    )
    I = np.load(f"{D}/feat/{s}_ist2.npy", mmap_mode="r")
    X = np.asarray(I[rows]).astype(np.float64)
    y = (
        np.asarray(np.load(f"{D}/{s}/c_target.npy", mmap_mode="r")[rows]).astype(
            np.float64
        )
        if s != "test"
        else None
    )
    fx = np.repeat(np.arange(len(fs)), M[fs])
    return X, y, fx, M[fs]


print(
    "split  n==0  pop==0 expo:mean  expo<=1  pop:mean | ndcg pop expo logn rand",
    flush=True,
)
for s, nf in [("train", 60000), ("val", None), ("test", None)]:
    X, y, fx, M = load(s, nf)
    j = 1e-6 * rg.random(len(fx))
    line = f"{s:6s} {np.mean(X[:, 0] == 0):.3f} {np.mean(X[:, 4] == 0):.3f} {np.mean(np.expm1(X[:, 5])):.2f} {np.mean(np.expm1(X[:, 5]) <= 1.01):.3f} {np.mean(np.expm1(X[:, 4])):.1f}"
    if y is not None:
        line += (
            " | "
            + " ".join(f"{ndcg_np(X[:, k] + j, y, fx).mean():.4f}" for k in [4, 5, 0])
            + f" {ndcg_np(j, y, fx).mean():.4f}"
        )
    print(line, flush=True)
# calibration on val
M = np.load(f"{D}/val/M.npy").astype(np.int64)
fx = np.repeat(np.arange(len(M)), M)
y = np.load(f"{D}/val/c_target.npy").astype(np.float64)
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")[fx].astype(bool)
I = np.load(f"{D}/feat/val_ist2.npy").astype(np.float64)
H = np.load(f"{D}/val/H.npy").astype(np.int64)
nm = json.load(open(f"{D}/feat/test_v1_names.json"))
XV = np.load(f"{D}/feat/val_v1_X.npy", mmap_mode="r")
f4q = np.minimum(
    (
        pd.Series(np.asarray(XV[:, nm.index("f4")], dtype=np.float64))
        .groupby(fx)
        .rank(pct=True)
        .to_numpy()
        * 5
    ).astype(int),
    4,
)
ts = np.load(f"{D}/val/ts.npy").astype(np.int64)
day = (ts + 3 * 3600) // 86400
d2 = (day > day.min() + 1)[fx]
expo = np.expm1(I[:, 5])
pop = np.expm1(I[:, 4])
n = np.expm1(I[:, 0])
cold = I[:, 0] == 0
B = {
    "expo": (expo, [0, 1.5, 2.5, 4.5, 8.5, 20.5, 1e9]),
    "pop": (pop, [-1, 0.5, 3, 10, 30, 100, 1000, 1e12]),
    "n": (n, [-1, 0.5, 5, 20, 100, 1000, 1e12]),
    "M": (M[fx].astype(float), [0, 30, 60, 100, 160, 1e9]),
    "H": (H[fx].astype(float), [0, 32, 96, 200, 255, 1e9]),
}
npos = np.bincount(fx, y)
st = np.r_[0, np.cumsum(M)[:-1]]


def sc(a):
    if a.startswith("sub:"):
        return np.load(f"work/fresh2_1117/subs/{a[4:]}_val.npy").astype(np.float64)
    r, t = (a.split(":") + ["best"])[:2]
    for root in [
        "work/fresh3_1117/runs",
        "work/fresh2_1117/runs",
        "work/fresh_1113/runs",
    ]:
        if os.path.isdir(f"{root}/{r}"):
            break
    P = np.load(f"{root}/{r}/val_pred_{t}.npy").astype(np.float64)
    return P[:, 0] + 0.25 * P[:, 1]


for a in sys.argv[1:]:
    s = sc(a)
    mx = np.maximum.reduceat(s, st)[fx]
    e = np.exp(s - mx)
    p = e / np.bincount(fx, e)[fx] * npos[fx]
    r_ = lambda m: (
        y[m & clean].sum() / max(p[m & clean].sum(), 1e-9),
        int((m & clean).sum()),
    )
    print(f"== {a}  (fact/expected [rows])", flush=True)
    for k, (v, ed) in B.items():
        b = np.digitize(v, ed[1:-1])
        print(
            f"  {k:5s} "
            + "  ".join(
                f"<{ed[i + 1]:g}:{r_(b == i)[0]:.2f}[{r_(b == i)[1]}]"
                for i in range(len(ed) - 1)
            ),
            flush=True,
        )
    print(
        "  cold x f4q "
        + " ".join(f"{r_(cold & (f4q == q))[0]:.2f}" for q in range(5))
        + " | warm x f4q "
        + " ".join(f"{r_(~cold & (f4q == q))[0]:.2f}" for q in range(5)),
        flush=True,
    )
    print(f"  cold d1 {r_(cold & ~d2)[0]:.3f} d2 {r_(cold & d2)[0]:.3f}", flush=True)
