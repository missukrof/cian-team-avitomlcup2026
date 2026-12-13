# other Kirill blends as the anchor: fz(A_var_val_corr) + M (n6x8 my part), vs current u4749_s42_h47w3_h49w3 (noG world). Also A without its leak corr (val_base).
import numpy as np, sys, glob, os

sys.path.insert(0, "work/fresh5_1118/src")
from ev5 import *

L = "work/avito_claude/research_claude/lastfeed"
T = open("work/fresh4_1118/src/t46_runs.txt").read().strip().split(",")
N = [f"{r}:{t}" for r in ["full5_a", "full5_b", "full5_c"] for t in ["ema", "best"]]
M = fz(sum(load(r) for r in T) + 8 * sum(load(r) for r in N))


def nv(z):
    return ndcg_np(z, y, fx)


U = np.load(f"{L}/u4749_s42_h47w3_h49w3_val_corr.npy").astype(np.float64)
ref = nv(fz(U) + M)
refA = nv(U)
print(f"ref A {refA[clean].mean():.5f} blend {ref[clean].mean():.5f}", flush=True)
rows = []
for p in sorted(glob.glob(f"{L}/*_val_corr.npy")) + [
    f"{L}/u4749_s42_h47w3_h49w3_val_base.npy"
]:
    nm = (
        os.path.basename(p)
        .replace("_val_corr.npy", "")
        .replace("_val_base.npy", "(BASE,no corr)")
    )
    a = np.load(p).astype(np.float64)
    nA = nv(a)
    n = nv(fz(a) + M)
    d = n - ref
    x = d[clean]
    rows.append(
        (
            x.mean(),
            f"{nm:34s} A {nA[clean].mean():.5f} ({nA[clean].mean() - refA[clean].mean():+.5f}) | blend d {x.mean():+.5f} se {x.std() / np.sqrt(len(x)):.5f} ({d[clean & ~d2].mean():+.5f} / {d[clean & d2].mean():+.5f}) corrA {np.mean((fz(a) * fz(U))[clean[fx]]):.4f}",
        )
    )
for _, r in sorted(rows, reverse=True):
    print(r, flush=True)
