# calib.py RUN ... : fact/expected clicks on val by item coldness (expected = within-feed softmax(score) * clicks in feed)
import numpy as np, sys, os

D = "work/fresh_1113/data"
M = np.load(f"{D}/val/M.npy").astype(np.int64)
fx = np.repeat(np.arange(len(M)), M)
y = np.load(f"{D}/val/c_target.npy").astype(np.float64)
I = np.load(f"{D}/feat/val_ist2.npy").astype(np.float32)
cold_tr = I[:, 0] == 0
cold_h = I[:, 4] < np.log1p(3)
npos = np.bincount(fx, y)
for a in sys.argv[1:]:
    r, t = (a.split(":") + ["best"])[:2]
    root = (
        "work/fresh2_1117/runs"
        if os.path.isdir(f"work/fresh2_1117/runs/{r}")
        else "work/fresh_1113/runs"
    )
    P = np.load(f"{root}/{r}/val_pred_{t}.npy").astype(np.float64)
    s = P[:, 0] + 0.25 * P[:, 1]
    mx = np.maximum.reduceat(s, np.r_[0, np.cumsum(M)[:-1]])[fx]
    e = np.exp(s - mx)
    p = e / np.bincount(fx, e)[fx] * npos[fx]
    r_ = lambda m: y[m].sum() / p[m].sum()
    print(
        f"{a:20s} no-train-stats {r_(cold_tr):.3f} / with {r_(~cold_tr):.3f} | hist-cold {r_(cold_h):.3f} / warm {r_(~cold_h):.3f}"
    )
