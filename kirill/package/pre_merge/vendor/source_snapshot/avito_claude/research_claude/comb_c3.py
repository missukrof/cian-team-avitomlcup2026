"""06.11: after seed124 c3 fine-tunes: blends of the submitted best (m24c2 x2 + m28c3 + f5) with m24c3 variants, val all / halves."""

import os, sys, json, time, numpy as np

os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
while not os.path.exists("runs/ftval_m24c3_lo_s1/test_scores.npy"):
    time.sleep(20)
import blend as B
from train_nn import Split

va = Split("val")
R = "research_claude"
lift = np.r_[json.load(open(f"{R}/f5_leak_g1800.json"))["lift"], 0.0]
bv = np.load(f"{R}/f5_bucket_val_g1800.npy")
BEST = (
    "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,ftval_n3ac2_lo_s0:1,ftval_n3ac2_lo_s1:1,ftval_sslc3_lo_s0:1,"
    "ftval_sslc3_lo_s1:1,ftval_s103c4_lo_s0:1,ftval_s103c4_lo_s1:1,ftval_m17c3_lo_s0:2,ftval_m17c3_lo_s1:2"
)
SUB = (
    BEST
    + ",ftval_m24c2_lo_s0:2,ftval_m24c2_lo_s1:2,ftval_m28c3_lo_s0:1,ftval_m28c3_lo_s1:1"
)
C3 = "ftval_m24c3_lo_s0:{w},ftval_m24c3_lo_s1:{w}"
for name, r in [
    ("sub", SUB),
    ("sub+c3x1", SUB + "," + C3.format(w=1)),
    ("sub+c3x2", SUB + "," + C3.format(w=2)),
    (
        "best+c3x2+m28c3",
        BEST + "," + C3.format(w=2) + ",ftval_m28c3_lo_s0:1,ftval_m28c3_lo_s1:1",
    ),
    (
        "best+c2x1+c3x2+m28c3",
        BEST
        + ",ftval_m24c2_lo_s0:1,ftval_m24c2_lo_s1:1,"
        + C3.format(w=2)
        + ",ftval_m28c3_lo_s0:1,ftval_m28c3_lo_s1:1",
    ),
]:
    runs = [(x.split(":")[0], float(x.split(":")[1])) for x in r.split(",")]
    vs, _ = B.combine(va, "val", runs, True)
    m, _ = B.evaluate(va, vs + 0.07 * lift[bv])
    print(
        f"{name:24s} +f5: {m['val_all']:.6f} early {m['val_early']:.6f} late {m['val_late']:.6f}",
        flush=True,
    )
print("DONE")
