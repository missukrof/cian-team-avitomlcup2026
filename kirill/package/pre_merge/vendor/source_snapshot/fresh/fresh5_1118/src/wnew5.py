# weight grid for the 6 overnight heads added to t46, in the z10-analog blend A + 1.0*z (val, clean, by day)
import numpy as np, sys

sys.path.insert(0, "work/fresh5_1118/src")
from ev5 import *

T = open("work/fresh4_1118/src/t46_runs.txt").read().strip().split(",")
zA = fz(
    np.load(
        "work/avito_claude/research_claude/lastfeed/u4749_s42_h47w3_h49w3_val_corr.npy"
    ).astype(np.float64)
)


def nd(z):
    n = ndcg_np(z, y, fx)
    return n[clean].mean(), n[clean & ~d2].mean(), n[clean & d2].mean()


ST = sum(load(r) for r in T)
b = nd(zA + fz(ST))
print("base", *[f"{v:.5f}" for v in b], flush=True)
sets = {
    "all6": [
        f"{r}:{t}" for r in ["full5_a", "full5_b", "full5_c"] for t in ["ema", "best"]
    ],
    "ema3": [f"{r}:ema" for r in ["full5_a", "full5_b", "full5_c"]],
}
for nm, rs in sets.items():
    SN = sum(load(r) for r in rs)
    for k in [1, 2, 3, 4, 6, 8, 12]:
        f = nd(zA + fz(ST + k * SN))
        print(
            f"{nm} x{k:<3d} blend {f[0] - b[0]:+.5f} ({f[1] - b[1]:+.5f} / {f[2] - b[2]:+.5f})",
            flush=True,
        )
