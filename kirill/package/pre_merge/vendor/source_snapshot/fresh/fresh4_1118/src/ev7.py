# eq46 + beta * full_ist2c (from scratch) on val / val-vt
import sys, numpy as np

sys.path.insert(0, "work/fresh4_1118/src")
from ev4 import *

runs = open("work/fresh2_1117/subs/f2_eq46_runs.txt").read().strip().split(",")
for v in ["saved", "vt"]:
    Z = {r: fz(load(v, r)) for r in runs}
    E = fz(sum(Z.values()))
    F = fz(Z["full_ist2c:ema"] + Z["full_ist2c:best"])
    for b in [0, 0.1, 0.2, 0.3, 0.5]:
        _, s = line(fz((1 - b) * E + b * F))
        print(f"{v:5s} beta {b:.1f} {s}", flush=True)
