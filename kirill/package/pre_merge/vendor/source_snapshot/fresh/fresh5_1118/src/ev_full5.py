# Morning check of the from-scratch nets full5_a/b (5 input changes) and full5_c (control): singles vs full_ist2c, effect in the ensemble and in the blend with A (val, clean).
# usage: python src/ev_full5.py   (prints a suggested run list for build5.py if the ensemble gains >= 0.0005 on both days)
import numpy as np, sys, os

sys.path.insert(0, "work/fresh5_1118/src")
from ev5 import *

T = open("work/fresh4_1118/src/t46_runs.txt").read().strip().split(",")
zA = fz(
    np.load(
        "work/avito_claude/research_claude/lastfeed/u4749_s42_h47w3_h49w3_val_corr.npy"
    ).astype(np.float64)
)
cl = clean[fx]


def nd(z):
    n = ndcg_np(z, y, fx)
    return n[clean].mean(), n[clean & ~d2].mean(), n[clean & d2].mean()


def show(tag, z):
    a = nd(z)
    print(f"{tag:44s} {a[0]:.5f} ({a[1]:.5f} / {a[2]:.5f})", flush=True)
    return a


new = [
    f"{r}:{t}"
    for r in ["full5_a", "full5_b", "full5_c"]
    for t in ["ema", "best"]
    if os.path.exists(f"work/fresh5_1118/runs/{r}/val_pred_{t}.npy")
]
print("available:", new)
for r in ["full_ist2c:ema", "full_ist2c:best"] + new:
    z = load(r)
    a = show(r, z)
    print(
        f"    corr with t46 ensemble / with A: {np.mean((z * fz(sum(load(x) for x in T)))[cl]):.4f} / {np.mean((z * zA)[cl]):.4f}"
    ) if r.startswith("full5") else None
zT = fz(sum(load(r) for r in T))
b0 = show("t46 (46 heads)", zT)
bA = show("A + 1.0*t46 (z10 analog, no f5corr)", zA + zT)
for tag, rs in [
    ("new a+b (5 changes)", [r for r in new if r[:7] in ("full5_a", "full5_b")]),
    ("new control c", [r for r in new if r.startswith("full5_c")]),
    ("new all", new),
]:
    if not rs:
        continue
    zn = fz(sum(load(r) for r in rs))
    show(f"eq[{tag}] n={len(rs)}", zn)
    zE = fz(sum(load(r) for r in T + rs))
    e = show(f"t46 + {tag}", zE)
    f = show(f"A + 1.0*(t46 + {tag})", zA + zE)
    print(
        f"    ensemble gain {e[0] - b0[0]:+.5f} ({e[1] - b0[1]:+.5f} / {e[2] - b0[2]:+.5f}); blend gain {f[0] - bA[0]:+.5f} ({f[1] - bA[1]:+.5f} / {f[2] - bA[2]:+.5f})"
    )
    for k in [2, 4]:
        zE = fz(sum(load(r) for r in T) + k * sum(load(r) for r in rs))
        e = nd(zE)
        f = nd(zA + zE)
        print(
            f"    new heads x{k}: ensemble {e[0] - b0[0]:+.5f}, blend {f[0] - bA[0]:+.5f} ({f[1] - bA[1]:+.5f} / {f[2] - bA[2]:+.5f})"
        )
print("run list for build5 (t46 + all new):")
print(",".join(T + new))
