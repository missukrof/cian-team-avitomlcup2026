# can the ensemble be lightened? blend A + fz(mean(t46 subset) + mean(new subset)) on val (clean, by day), vs current n6x8 analog
import numpy as np, sys

sys.path.insert(0, "work/fresh5_1118/src")
from ev5 import *

T = open("work/fresh4_1118/src/t46_runs.txt").read().strip().split(",")
zA = fz(
    np.load(
        "work/avito_claude/research_claude/lastfeed/u4749_s42_h47w3_h49w3_val_corr.npy"
    ).astype(np.float64)
)
R = ["full5_a", "full5_b", "full5_c"]
N = [f"{r}:{t}" for r in R for t in ["ema", "best"]]
Z = {r: load(r) for r in T + N + [f"{r}:last" for r in R]}
print("loaded", flush=True)


def nd(z):
    n = ndcg_np(z, y, fx)
    return np.array([n[clean].mean(), n[clean & ~d2].mean(), n[clean & d2].mean()])


def mean(rs):
    return sum(Z[r] for r in rs) / len(rs)


def bl(ts, ns):
    return nd(zA + fz((mean(ts) if ts else 0) + (mean(ns) if ns else 0)))


ref = bl(T, N)
print("current n6x8 analog (all 46 + 6)", *[f"{v:.5f}" for v in ref], flush=True)


def show(tag, v):
    print(
        f"{tag:48s} {v[0] - ref[0]:+.5f} ({v[1] - ref[1]:+.5f} / {v[2] - ref[2]:+.5f})  abs {v[0]:.5f}",
        flush=True,
    )


show("A + t46 only (= c_t46_z10)", bl(T, []))
show("A + new6 only (no t46)", bl([], N))
rng = np.random.default_rng(0)
for k in [1, 2, 4, 8, 12, 16, 23, 32]:
    vs = [
        bl(list(rng.choice(T, k, replace=False)), N) for _ in range(8 if k < 23 else 5)
    ]
    v = np.mean(vs, 0)
    show(
        f"random {k} of t46 + new6 (mean of {len(vs)}, sd {np.std([x[0] for x in vs]):.5f})",
        v,
    )


# greedy forward selection of t46 heads chosen on day1 only, evaluated on day2 (honest)
def nd1(z):
    n = ndcg_np(z, y, fx)
    return n[clean & ~d2].mean()


sel = []
SNm = mean(N)
for step in range(12):
    best = max(
        (r for r in T if r not in sel),
        key=lambda r: nd1(zA + fz(mean(sel + [r]) + SNm)),
    )
    sel.append(best)
    v = bl(sel, N)
    show(f"greedy(d1) {len(sel):2d}: +{best}", v)
for tag, ns in [
    ("new: ema only", [f"{r}:ema" for r in R]),
    ("new: ema+last", [f"{r}:{t}" for r in R for t in ["ema", "last"]]),
    ("new: ema+best+last", [f"{r}:{t}" for r in R for t in ["ema", "best", "last"]]),
    ("new: a only (ema+best)", ["full5_a:ema", "full5_a:best"]),
    ("new: c only (ema+best)", ["full5_c:ema", "full5_c:best"]),
]:
    show(f"all 46 + {tag}", bl(T, ns))
