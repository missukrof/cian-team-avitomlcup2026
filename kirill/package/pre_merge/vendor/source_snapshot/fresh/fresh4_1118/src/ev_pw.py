# fresh4 H9: weight of the position head in c + b*p, eq46, on val / val-vt / val-f5x. usage: python ev_pw.py VARS RUNLIST
import sys, os, numpy as np

sys.path.insert(0, "work/fresh4_1118/src")
from ev4 import fz, line, RD, P4


def raw(var, rn):
    name, tag = (rn.split(":") + ["best"])[:2]
    f = (
        f"{RD(name)}/val_pred_{tag}.npy"
        if var == "saved"
        else f"{P4}/{var}/val_{name}_{tag}.npy"
    )
    return np.load(f).astype(np.float32)


vars_ = sys.argv[1].split(",")
rl = sys.argv[2]
runs = (open(rl).read().strip() if os.path.exists(rl) else rl).split(",")
B = [0.0, 0.1, 0.25, 0.4, 0.6]
for v in vars_:
    acc = {b: 0 for b in B}
    for r in runs:
        P = raw(v, r).astype(np.float64)
        for b in B:
            acc[b] = acc[b] + fz(P[:, 0] + b * P[:, 1])
    for b in B:
        print(v, "b", b, line(fz(acc[b]))[1], flush=True)
