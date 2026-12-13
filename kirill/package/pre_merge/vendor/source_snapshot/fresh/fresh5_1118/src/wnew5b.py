# why n6x8 gave public +0.00024 vs val +0.0006: selection-free variants (ema / last instead of val-selected best), weight x8 and x4, z10 analog blend
import numpy as np, sys, json

sys.path.insert(0, "work/fresh5_1118/src")
from ev5 import *

T = open("work/fresh4_1118/src/t46_runs.txt").read().strip().split(",")
zA = fz(
    np.load(
        "work/avito_claude/research_claude/lastfeed/u4749_s42_h47w3_h49w3_val_corr.npy"
    ).astype(np.float64)
)


def nd(z):
    n = ndcg_np(z, y, fx)
    return n[clean].mean(), n[clean & ~d2].mean(), n[clean & d2].mean()


ST = sum(load(r) for r in T)
b = nd(zA + fz(ST))
print("base", *[f"{v:.5f}" for v in b], flush=True)
R = ["full5_a", "full5_b", "full5_c"]
for r in R:
    L = [
        json.loads(l)
        for l in open(f"work/fresh5_1118/runs/{r}/log.jsonl")
        if '"val_ndcg"' in l
    ]
    bst = max(L, key=lambda d: d["val_ndcg"])
    print(
        r,
        "best step",
        bst["step"],
        round(bst["val_ndcg"], 5),
        "last",
        L[-1]["step"],
        round(L[-1]["val_ndcg"], 5),
        flush=True,
    )
    for t in ["ema", "best", "last"]:
        print(
            f"   {t:5s} single", *[f"{v:.5f}" for v in nd(load(f"{r}:{t}"))], flush=True
        )
sets = {
    "best3": [f"{r}:best" for r in R],
    "last3": [f"{r}:last" for r in R],
    "ema3": [f"{r}:ema" for r in R],
    "ema+best": [f"{r}:{t}" for r in R for t in ["ema", "best"]],
    "ema+last": [f"{r}:{t}" for r in R for t in ["ema", "last"]],
}
for nm, rs in sets.items():
    SN = sum(load(r) for r in rs)
    k0 = 16 // len(rs) * len(rs) // len(rs)
    for k in [8, 16] if len(rs) == 3 else [4, 8]:
        f = nd(zA + fz(ST + k * SN))
        print(
            f"{nm:9s} x{k:<3d} blend {f[0] - b[0]:+.5f} ({f[1] - b[1]:+.5f} / {f[2] - b[2]:+.5f})",
            flush=True,
        )
