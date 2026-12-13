# blend form between A and eq46 on val (clean): z-mean vs rank-mean vs probability mixtures; weight curve by day
import numpy as np, sys

sys.path.insert(0, "work/fresh5_1118/src")
from ev5 import *

zM = fz(np.load("work/fresh2_1117/subs/f2_eq46_stack_val.npy").astype(np.float64))
zA = fz(
    np.load(
        "work/avito_claude/research_claude/lastfeed/u4749_s42_h47w3_h49w3_val_corr.npy"
    ).astype(np.float64)
)


def rk(x):
    o = np.lexsort((x, fx))
    r = np.empty(len(x))
    r[o] = (np.arange(len(x)) - np.repeat(st, M)) / np.maximum(np.repeat(M, M) - 1, 1)
    return fz(r)


def sm(z, T):
    e = np.exp(T * z - np.maximum.reduceat(T * z, st)[fx])
    return e / np.add.reduceat(e, st)[fx]


print("z-mean        ", line(zA + zM))
print("rank-mean     ", line(rk(zA) + rk(zM)))
for T in [0.5, 1.0, 1.5, 2.5]:
    print(f"prob-mean T={T} ", line(sm(zA, T) + sm(zM, T)))
print("max z         ", line(np.maximum(zA, zM)))
print("min z         ", line(np.minimum(zA, zM)))
for g in [0.5, 1.5, 2.0]:
    print(
        f"signed power {g}",
        line(np.sign(zA) * np.abs(zA) ** g + np.sign(zM) * np.abs(zM) ** g),
    )
for w in [0.35, 0.4, 0.45, 0.5, 0.55, 0.6]:
    print(f"w_mine {w}", line((1 - w) * zA + w * zM))
