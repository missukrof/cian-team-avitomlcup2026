import numpy as np, sys

sys.path.insert(0, "work/fresh5_1118/src")
from ev5 import *

zM = fz(np.load("work/fresh2_1117/subs/f2_eq46_stack_val.npy").astype(np.float64))
zA = fz(
    np.load(
        "work/avito_claude/research_claude/lastfeed/u4749_s42_h47w3_h49w3_val_corr.npy"
    ).astype(np.float64)
)
n = lambda w: ndcg_np((1 - w) * zA + w * zM, y, fx)[clean]
b = n(0.35)
for w in [0.45, 0.5, 0.55]:
    d = n(w) - b
    print(
        f"w {w} vs 0.35: mean {d.mean():+.5f} se {d.std() / np.sqrt(len(d)):.5f} t {d.mean() / (d.std() / np.sqrt(len(d))):+.2f} | share of feeds changed {np.mean(d != 0):.3f} | top1 gained/lost {(lambda a, c: (int(((a >= 0.999) & (c < 0.999)).sum()), int(((c >= 0.999) & (a < 0.999)).sum())))(n(w), b)}"
    )
