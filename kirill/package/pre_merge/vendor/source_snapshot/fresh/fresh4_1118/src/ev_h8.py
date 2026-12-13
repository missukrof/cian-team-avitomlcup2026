# fresh4 H8: does the cold/warm calibration of eq46 shift on val-vt (test-like gap) vs val?
# score = z(eq46) + beta*cold [+ per-f4-tertile beta among cold]. Cold = no item stats (ist2 col0 == 0).
import sys, numpy as np

sys.path.insert(0, "work/fresh4_1118/src")
from ev4 import *

runs = open("work/fresh2_1117/subs/f2_eq46_runs.txt").read().strip().split(",")
F4 = "work/fresh4_1118/data/feat"
f4 = np.load(f"{D}/val/c_f4.npy").astype(np.float64)
for v, cf in [("saved", f"{D}/feat/val_ist2.npy"), ("vt", f"{F4}/val_ist2vt.npy")]:
    cold = (np.load(cf, mmap_mode="r")[:, 0].astype(np.float32) == 0).astype(np.float64)
    E = fz(sum(fz(load(v, r)) for r in runs))
    n0, s = line(E)
    print(f"{v:5s} cold share {cold.mean():.3f} base {s}", flush=True)
    # click rate cold vs warm, mean z cold vs warm on clicked rows
    print(
        f"{v:5s} ctr cold {y[cold == 1].mean():.4f} warm {y[cold == 0].mean():.4f} | mean z cold {E[cold == 1].mean():+.3f} warm {E[cold == 0].mean():+.3f}",
        flush=True,
    )
    for b in [-0.15, -0.1, -0.05, 0.05, 0.1, 0.15]:
        _, s = line(E + b * cold)
        print(f"{v:5s} beta {b:+.2f} {s}", flush=True)
    q = np.quantile(f4[cold == 1], [1 / 3, 2 / 3])
    tb = np.searchsorted(q, f4)
    for k in range(3):
        m = (cold == 1) & (tb == k)
        for b in [-0.1, 0.1]:
            _, s = line(E + b * m)
            print(f"{v:5s} f4 tertile {k} cold beta {b:+.2f} {s}", flush=True)
print("h8 done")
