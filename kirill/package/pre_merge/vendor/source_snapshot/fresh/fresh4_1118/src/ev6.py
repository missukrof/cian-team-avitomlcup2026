# singles: val vs val-vt for a run list
import sys, numpy as np

sys.path.insert(0, "work/fresh4_1118/src")
from ev4 import *

rl = sys.argv[1]
runs = (open(rl).read().strip() if os.path.exists(rl) else rl).split(",")
rows = []
for r in runs:
    a = ndcg_np(load("saved", r), y, fx)[clean].mean()
    b = ndcg_np(load("vt", r), y, fx)[clean].mean()
    rows.append((r, a, b))
for r, a, b in sorted(rows, key=lambda t: -t[2]):
    print(f"{r:24s} val {a:.5f} vt {b:.5f} d {b - a:+.5f}")
