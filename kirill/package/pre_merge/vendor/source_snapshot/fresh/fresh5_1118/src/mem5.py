# H8/H13: does late training over-trust memorised item popularity? fact/expected clicks on val by item train-click ratio, for peak vs last checkpoints and eq46.
import numpy as np, sys, os

sys.path.insert(0, "work/fresh5_1118/src")
from ev5 import *

I = np.load(f"{D}/feat/val_ist2.npy").astype(np.float64)
n = np.expm1(I[:, 0])
ratio = I[:, 2]
cold = I[:, 0] == 0
npos = np.bincount(fx, y)
cl = clean[fx]


def calT(s):
    best = None
    for T in [0.3, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0]:
        z = s * T
        mx = np.maximum.reduceat(z, st)[fx]
        e = np.exp(z - mx)
        p = e / np.bincount(fx, e)[fx]
        ll = (np.log(p + 1e-12) * y)[cl].sum()
        if best is None or ll > best[0]:
            best = (ll, T, p * npos[fx])
    return best[1], best[2]


segs = [
    ("cold", cold),
    ("warm n<=3", (~cold) & (n <= 3)),
    ("warm n4-20", (n > 3) & (n <= 20)),
    ("warm n>20", n > 20),
]
for lo, hi in [(0, 0.5), (0.5, 0.8), (0.8, 1.25), (1.25, 2), (2, 99)]:
    segs.append((f"n>=5 ratio {lo}-{hi}", (n >= 5) & (ratio >= lo) & (ratio < hi)))
for lo, hi in [(0, 0.6), (0.6, 1.5), (1.5, 99)]:
    segs.append((f"n>=30 ratio {lo}-{hi}", (n >= 30) & (ratio >= lo) & (ratio < hi)))
print(
    "segment share of rows / clicks:",
    " | ".join(
        f"{k} {m[cl].mean():.3f}/{y[m & cl].sum() / y[cl].sum():.3f}" for k, m in segs
    ),
)
L = [
    ("full_ist2c:best", None),
    ("full_ist2c:ema", None),
    ("full_ist2c:last", None),
    ("full_ab:best", None),
    ("full_ab:last", None),
    ("e_ic_full_s_best:best", None),
    ("e_cd_full_s_best:best", None),
    ("c_ist2c_s1:best", None),
]
for r, _ in L:
    try:
        z = load(r)
    except Exception as e:
        print(r, "missing")
        continue
    T, p = calT(z)
    print(
        f"{r:24s} {line(z)} T {T} | "
        + " ".join(f"{y[m & cl].sum() / p[m & cl].sum():.3f}" for k, m in segs),
        flush=True,
    )
z = fz(np.load("work/fresh2_1117/subs/f2_eq46_stack_val.npy").astype(np.float64))
T, p = calT(z)
print(
    f"{'eq46':24s} {line(z)} T {T} | "
    + " ".join(f"{y[m & cl].sum() / p[m & cl].sum():.3f}" for k, m in segs)
)
print("cols:", " ; ".join(k for k, _ in segs))
