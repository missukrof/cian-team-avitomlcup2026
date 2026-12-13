# calib_cf.py SRC ... : fact/expected clicks on clean val by coverage of train-derived features: cf_nnz>0, covis2 any>0, cf_lognX within-feed quintile
import numpy as np, sys, os, json, pandas as pd

D = "work/fresh_1113/data"
M = np.load(f"{D}/val/M.npy").astype(np.int64)
fx = np.repeat(np.arange(len(M)), M)
y = np.load(f"{D}/val/c_target.npy").astype(np.float64)
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")[fx].astype(bool)
cn = json.load(open(f"{D}/feat/cf_names.json"))
C = np.load(f"{D}/feat/val_cf.npy", mmap_mode="r")
nnz = np.asarray(C[:, cn.index("cf_nnz")]) > 0
lx = np.asarray(C[:, cn.index("cf_lognX")], dtype=np.float64)
cov = (
    np.asarray(np.load(f"{D}/feat/val_covis2.npy", mmap_mode="r"), dtype=np.float32) > 0
).any(1)
ql = np.minimum(
    (pd.Series(lx).groupby(fx).rank(pct=True, method="average").to_numpy() * 5).astype(
        int
    ),
    4,
)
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


print(f"shares: cf_nnz>0 {nnz.mean():.3f} covis2>0 {cov.mean():.3f}", flush=True)
for a in sys.argv[1:]:
    s = sc(a)
    mx = np.maximum.reduceat(s, st)[fx]
    e = np.exp(s - mx)
    p = e / np.bincount(fx, e)[fx] * npos[fx]
    r_ = lambda m: y[m & clean].sum() / max(p[m & clean].sum(), 1e-9)
    print(
        f"{a:22s} cf_nnz 0/>0 {r_(~nnz):.2f}/{r_(nnz):.2f} | covis2 0/>0 {r_(~cov):.2f}/{r_(cov):.2f} | lognX Q0..Q4 "
        + " ".join(f"{r_(ql == q):.2f}" for q in range(5)),
        flush=True,
    )
