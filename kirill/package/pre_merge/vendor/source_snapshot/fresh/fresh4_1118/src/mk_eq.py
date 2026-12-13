# fresh4: save equal-weight z-mean of heads (val, variant VAR) as .npy  — usage: python mk_eq.py VAR RUNLIST OUT
import sys, os, numpy as np

sys.path.insert(0, "work/fresh4_1118/src")
from ev4 import fz, load, line

v, rl, out = sys.argv[1:4]
runs = (open(rl).read().strip() if os.path.exists(rl) else rl).split(",")
E = fz(sum(fz(load(v, r)) for r in runs))
np.save(out, E.astype(np.float32))
print(out, line(E)[1])
