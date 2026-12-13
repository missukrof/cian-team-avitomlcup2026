# H3: which recipe differences among the 21 existing full nets decorrelate their predictions (cd heads on val, clean)
import numpy as np, sys, os, torch, json

sys.path.insert(0, "work/fresh5_1118/src")
from ev5 import *

E = open("work/fresh2_1117/subs/f2_eq46_runs.txt").read().strip().split(",")
cd = [r for r in E if "_cd_full" in r]
cl = clean[fx]
keys = [
    "d",
    "nc",
    "nh",
    "hmax",
    "drop",
    "wd",
    "lr",
    "epochs",
    "budget",
    "cf",
    "xf",
    "xfr",
    "eta",
    "pos_w",
    "kappa",
    "lam",
    "ema",
    "seed",
    "i2v",
    "loss",
    "heads",
]
A = {}
for r in cd:
    name = r.split(":")[0]
    base = "full_" + name.split("_full_")[1].rsplit("_", 1)[0]
    tag = name.rsplit("_", 1)[1]
    try:
        a = torch.load(f"work/fresh_1113/runs/{base}/{tag}.pt", map_location="cpu")[
            "args"
        ]
    except Exception as e:
        a = {}
        print(base, "args err", str(e)[:80])
    A[r] = a
    print(f"{base:9s} {tag:4s}", " ".join(f"{k}={a.get(k)}" for k in keys), flush=True)
Z = {r: load(r) for r in cd}
nd = lambda z: ndcg_np(z, y, fx)[clean].mean()
C = np.array([[np.mean((Z[a] * Z[b])[cl]) for b in cd] for a in cd])
short = [r.split("_full_")[1].split("_")[0] for r in cd]
print("     " + " ".join(f"{s:>4s}" for s in short))
for i, s in enumerate(short):
    print(
        f"{s:>4s} "
        + " ".join(f"{int(round(C[i, j] * 1000)):4d}" for j in range(len(cd)))
        + f"  ndcg {nd(Z[cd[i]]):.4f}"
    )
