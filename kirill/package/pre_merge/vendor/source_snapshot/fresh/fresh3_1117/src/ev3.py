# ev.py run1 run2 ... : val NDCG (c+0.25p) all / clean / day1 / day2 for best (and last/ema if present); runs looked up in fresh2 then fresh_1113
import numpy as np, sys, os

sys.path.insert(0, "work/fresh_1113/src")
from nn import ndcg_np

D = "work/fresh_1113/data"
M = np.load(f"{D}/val/M.npy").astype(np.int64)
fx = np.repeat(np.arange(len(M)), M)
y = np.load(f"{D}/val/c_target.npy").astype(np.float64)
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")
ts = np.load(f"{D}/val/ts.npy").astype(np.int64)
day = (ts + 3 * 3600) // 86400
d2 = day > day.min() + 1


def nd(sc):
    n = ndcg_np(sc, y, fx)
    return n


def line(n):
    return f"all {n.mean():.5f} clean {n[clean].mean():.5f} d1 {n[clean & ~d2].mean():.5f} d2 {n[clean & d2].mean():.5f}"


for r in sys.argv[1:]:
    for root in [
        "work/fresh3_1117/runs",
        "work/fresh2_1117/runs",
        "work/fresh_1113/runs",
    ]:
        if os.path.isdir(f"{root}/{r}"):
            break
    for tag in ["best", "last", "ema"]:
        f = f"{root}/{r}/val_pred_{tag}.npy"
        if os.path.exists(f):
            P = np.load(f).astype(np.float64)
            print(f"{r:24s} {tag:5s} {line(nd(P[:, 0] + 0.25 * P[:, 1]))}", flush=True)
