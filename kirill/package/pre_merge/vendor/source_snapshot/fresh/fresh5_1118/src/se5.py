# paired standard error of blend gains on val (per-feed NDCG difference), to judge val->public transfer noise
import numpy as np, sys

sys.path.insert(0, "work/fresh5_1118/src")
from ev5 import *

T = open("work/fresh4_1118/src/t46_runs.txt").read().strip().split(",")
zA = fz(
    np.load(
        "work/avito_claude/research_claude/lastfeed/u4749_s42_h47w3_h49w3_val_corr.npy"
    ).astype(np.float64)
)
R = ["full5_a", "full5_b", "full5_c"]
ST = sum(load(r) for r in T)
n0 = ndcg_np(zA + fz(ST), y, fx)
SN = sum(load(f"{r}:{t}") for r in R for t in ["ema", "best"])
for nm, sc in [
    ("n6x8 (ema+best x8)", zA + fz(ST + 8 * SN)),
    ("z10 vs c_t46 analog", None),
]:
    if sc is None:
        sc = zA + fz(ST)
        base = fz(ST) * 0.538 + zA
        n1 = ndcg_np(sc, y, fx)
        n0b = ndcg_np(base, y, fx)
        d = n1 - n0b
    else:
        d = ndcg_np(sc, y, fx) - n0
    for tag, mk in [("clean", clean), ("d1", clean & ~d2), ("d2", clean & d2)]:
        x = d[mk]
        print(
            f"{nm:22s} {tag:5s} n={mk.sum():6d} gain {x.mean():+.5f} se {x.std() / np.sqrt(len(x)):.5f} share feeds changed {np.mean(np.abs(x) > 1e-9):.3f}",
            flush=True,
        )
