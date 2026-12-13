"""Forward-in-time check of blend candidates (Fable review, item 2): NDCG with the later-feed correction on the early 70% of val
by time and on the late 30% (closest to test), plus the paired difference to the base on the late part and its standard error.
python fwd_select.py name=run:w,run:w ...   (base is always added)
"""

import sys

import numpy as np

from blend import combine, evaluate
from train_nn import Split

N = "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1"
BL = {"base": N + ",seed102_lag/snapshots/c3:2"}
for a in sys.argv[1:]:
    k, v = a.split("=", 1)
    BL[k] = v.replace("BASE", BL["base"]).replace("NETS", N)
va = Split("val")
ts = np.asarray(va.a["timestamp"])
late = ts >= np.quantile(ts, 0.7)
res = {}
for k, v in BL.items():
    runs = [(x.rsplit(":", 1)[0], float(x.rsplit(":", 1)[1])) for x in v.split(",")]
    s, _ = combine(va, "val", runs, True)
    m, nd = evaluate(va, s)
    res[k] = nd
    d = nd[late] - res["base"][late]
    print(
        f"{k:16s} all {nd.mean():.5f} early70 {nd[~late].mean():.5f} late30 {nd[late].mean():.5f} "
        f"late-base {d.mean():+.5f} se {d.std() / np.sqrt(late.sum()):.5f} early-base {(nd[~late] - res['base'][~late]).mean():+.5f}",
        flush=True,
    )
