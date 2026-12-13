# fresh4 H14: weight of heads that read f5w inside eq46. With a public-like future horizon (val-f5x) the f5w heads see more future;
# if the optimum weight moves up on val-f5x vs val, the shift is test-specific. score = w*z(mean f5 heads) + (1-w)*z(mean others).
import sys, numpy as np

sys.path.insert(0, "work/fresh4_1118/src")
from ev4 import *

runs = (
    open(sys.argv[1] if len(sys.argv) > 1 else "work/fresh2_1117/subs/f2_eq46_runs.txt")
    .read()
    .strip()
    .split(",")
)
F = set(open("work/fresh4_1118/src/eq46_f5heads.txt").read().strip().split(","))
f5 = [r for r in runs if r in F or r.startswith("t_")]
ot = [r for r in runs if r not in f5]
print("f5 heads", len(f5), "others", len(ot), flush=True)
for v in ["saved", "f5x"]:
    Z = {r: fz(load(v, r)) for r in runs}
    A = fz(sum(Z[r] for r in f5))
    B = fz(sum(Z[r] for r in ot))
    for w in [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        _, s = line(fz(w * A + (1 - w) * B))
        print(f"{v:6s} w_f5 {w:.1f} {s}", flush=True)
print("wf5 done")
