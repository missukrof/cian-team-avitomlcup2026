# fresh4 H1/H2: ic/cd reweighting and alpha-mix with all-cold predictions, on val (saved) / val-vt / vt17
import sys, os, numpy as np

sys.path.insert(0, "work/fresh4_1118/src")
from ev4 import *

runs = open("work/fresh2_1117/subs/f2_eq46_runs.txt").read().strip().split(",")
ic = [r for r in runs if "_ic" in r or "ist2c" in r]
cd = [r for r in runs if r not in ic]
vars_ = sys.argv[1].split(",")
for v in vars_:
    Z = {r: fz(load(v, r)) for r in runs}
    Eic = fz(sum(Z[r] for r in ic))
    Ecd = fz(sum(Z[r] for r in cd))
    for w in [0.5, 0.6, 0.7, 0.8, 1.0]:
        _, s = line(fz(w * Eic + (1 - w) * Ecd))
        print(f"{v:6s} w_ic {w:.1f} {s}", flush=True)
    if os.path.exists(f"{P4}/cold/val_{runs[0].split(':')[0]}_best.npy"):
        C = {r: fz(load("cold", r)) for r in runs}
        E = fz(sum(Z.values()))
        Ec = fz(sum(C.values()))
        _, s = line(Ec)
        print(f"{v:6s} all-cold ens {s}")
        for a in [0.05, 0.1, 0.2, 0.3]:
            _, s = line(fz((1 - a) * E + a * Ec))
            print(f"{v:6s} eq46 + cold alpha {a:.2f} {s}", flush=True)
