# ev_deep.py RUN:tag [col] [sign] : boost z(eq46) for the k deepest items by the head (rank from the bottom), day-wise val clean NDCG.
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
r, t = sys.argv[1].split(":")
col = int(sys.argv[2]) if len(sys.argv) > 2 else 1
sg = float(sys.argv[3]) if len(sys.argv) > 3 else -1.0
root = [
    x
    for x in ["work/fresh3_1117/runs", "work/fresh2_1117/runs", "work/fresh_1113/runs"]
    if os.path.isdir(f"{x}/{r}")
][0]
P = np.load(f"{root}/{r}/val_pred_{t}.npy").astype(np.float64)
h = sg * P[:, col]  # larger h = deeper
rb = pd.Series(-h).groupby(fx).rank(method="first").to_numpy()  # 1 = deepest
er = pd.Series(-eq).groupby(fx).rank(method="first").to_numpy()
big = M[fx] >= 10
m1 = (rb == 1) & big
print(
    f"deepest item: CTR {y[m1 & clean[fx]].mean() * 100:.2f}%  median eq46 rank {np.median(er[m1]):.0f} / M median {np.median(M):.0f}",
    flush=True,
)
for k in [1, 2, 3]:
    for b in [0.25, 0.5, 1.0, 1.5]:
        n = ndcg_np(eq + b * ((rb <= k) & big), y, fx)
        print(
            f"k {k} b {b}: clean {n[clean].mean():.5f} d1 {n[clean & ~d2].mean():.5f} d2 {n[clean & d2].mean():.5f}",
            flush=True,
        )
n = ndcg_np(eq, y, fx)
print(
    f"base: clean {n[clean].mean():.5f} d1 {n[clean & ~d2].mean():.5f} d2 {n[clean & d2].mean():.5f}",
    flush=True,
)
