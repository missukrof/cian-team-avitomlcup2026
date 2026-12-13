# ev_mixf.py VALNPY ... : day-wise val clean NDCG of z(eq46) + b*z(x) for each val score file; prints single + corr.
import numpy as np, sys, os, pandas as pd

sys.path.insert(0, "work/fresh_1113/src")
from nn import ndcg_np

D = "work/fresh_1113/data"
M = np.load(f"{D}/val/M.npy").astype(np.int64)
N = len(M)
fx = np.repeat(np.arange(N), M)
y = np.load(f"{D}/val/c_target.npy").astype(np.float64)
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")
ts = np.load(f"{D}/val/ts.npy").astype(np.int64)
day = (ts + 3 * 3600) // 86400
d2 = day > day.min() + 1


def z(v):
    s = pd.Series(v)
    g = s.groupby(fx)
    return ((s - g.transform("mean")) / (g.transform("std") + 1e-9)).to_numpy()


eq = z(np.load("work/fresh2_1117/subs/f2_eq46_val.npy").astype(np.float64))
L = lambda n: (
    f"clean {n[clean].mean():.5f} d1 {n[clean & ~d2].mean():.5f} d2 {n[clean & d2].mean():.5f}"
)
print("base", L(ndcg_np(eq, y, fx)), flush=True)
for f in sys.argv[1:]:
    x = np.load(f).astype(np.float64)
    x = x[:, 0] if x.ndim > 1 else x
    h = z(x)
    print(
        f"== {os.path.basename(f)} single {L(ndcg_np(h, y, fx))} corr {np.corrcoef(eq, h)[0, 1]:.3f}",
        flush=True,
    )
    for b in [0.1, 0.2, 0.35]:
        print(f"   b {b}: {L(ndcg_np(eq + b * h, y, fx))}", flush=True)
