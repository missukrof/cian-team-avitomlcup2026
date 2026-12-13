# calib5.py RUN:tag : truncation artefact. Within-feed rank of the position head p (1 = most top-like). Fact/expected of sub:f2_eq46 and raw CTR
# by relative p-rank decile and for the deepest / top predicted item. Same on train holdout? (val only here.)
import numpy as np, sys, os, pandas as pd

D = "work/fresh_1113/data"
M = np.load(f"{D}/val/M.npy").astype(np.int64)
N = len(M)
fx = np.repeat(np.arange(N), M)
y = np.load(f"{D}/val/c_target.npy").astype(np.float64)
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")[fx].astype(bool)
npos = np.bincount(fx, y)
st = np.r_[0, np.cumsum(M)[:-1]]


def soft(s):
    mx = np.maximum.reduceat(s, st)[fx]
    e = np.exp(s - mx)
    return e / np.bincount(fx, e)[fx] * npos[fx]


eq = np.load("work/fresh2_1117/subs/f2_eq46_val.npy").astype(np.float64)
pe = soft(eq)
r, t = sys.argv[1].split(":")
root = [
    x
    for x in ["work/fresh2_1117/runs", "work/fresh_1113/runs"]
    if os.path.isdir(f"{x}/{r}")
][0]
P = np.load(f"{root}/{r}/val_pred_{t}.npy").astype(np.float64)
for nm, v in [("p-head", P[:, 1]), ("c-head", P[:, 0]), ("eq46", eq)]:
    rk = pd.Series(-v).groupby(fx).rank(method="first").to_numpy()
    rel = (rk - 1) / np.maximum(M[fx] - 1, 1)
    dec = np.minimum((rel * 10).astype(int), 9)
    big = M[fx] >= 10
    f = lambda m: (
        f"{y[m & clean].mean() * 100:.2f}%/{y[m & clean].sum() / max(pe[m & clean].sum(), 1e-9):.2f}"
    )
    print(
        f"{nm}: decile of within-feed rank (0 = top), CTR/fact-vs-eq46 (M>=10): "
        + " ".join(f(big & (dec == d)) for d in range(10)),
        flush=True,
    )
    print(
        f"   top item {f(big & (rk == 1))}  deepest item {f(big & (rk == M[fx]))}  2nd deepest {f(big & (rk == M[fx] - 1))}",
        flush=True,
    )
