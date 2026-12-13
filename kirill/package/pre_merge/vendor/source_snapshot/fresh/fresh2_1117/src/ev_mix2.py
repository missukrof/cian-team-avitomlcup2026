# ev_mix2.py STACK RUN:tag ... : z-mix of a stacker's out-of-fold val score (subs/STACK_stack_val.npy, 5-fold OOF) with a net, val clean / d1 / d2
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


def fz(x):
    m = np.bincount(fx, x) / M
    v = np.bincount(fx, (x - m[fx]) ** 2) / M
    return (x - m[fx]) / (np.sqrt(v[fx]) + 1e-9)


T = fz(
    np.load(f"work/fresh2_1117/subs/{sys.argv[1]}_stack_val.npy")
    .astype(np.float64)
    .ravel()
)


def line(s):
    n = ndcg_np(s, y, fx)
    return f"clean {n[clean].mean():.5f} d1 {n[clean & ~d2].mean():.5f} d2 {n[clean & d2].mean():.5f}"


print(f"{sys.argv[1] + ' OOF':28s} {line(T)}", flush=True)
for a in sys.argv[2:]:
    r, t = (a.split(":") + ["best"])[:2]
    root = (
        "work/fresh2_1117/runs"
        if os.path.isdir(f"work/fresh2_1117/runs/{r}")
        else "work/fresh_1113/runs"
    )
    P = np.load(f"{root}/{r}/val_pred_{t}.npy").astype(np.float64)
    S = fz(P[:, 0] + 0.25 * P[:, 1])
    print(f"{a:28s} {line(S)}", flush=True)
    for w in [0.05, 0.1, 0.15, 0.2, 0.3]:
        print(f"  stack+{w} {a:18s} {line((1 - w) * T + w * S)}", flush=True)
