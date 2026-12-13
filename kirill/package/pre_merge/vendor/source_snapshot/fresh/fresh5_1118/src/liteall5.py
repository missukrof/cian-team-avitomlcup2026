# 19.11: val check of lightened full ensembles before building test subs. Base = noG analog: fz(A_full_corr) + fz(sum t46 + 8*sum new6).
# mine-lite: fixed random 12 of t46 (rng seed 0, first draw, NOT chosen on val) + new6 x2; A17: seed s0 per model, weights kept (ft x2, hm x6).
import numpy as np, sys

sys.path.insert(0, "work/fresh5_1118/src")
from ev5 import *

RD_ = "work/avito_claude/runs"
L = "work/avito_claude/research_claude/lastfeed"
base16 = [
    ("ftval_lagc2", 1),
    ("ftval_t4c4", 1),
    ("ftval_n3ac2_lo", 1),
    ("ftval_sslc3_lo", 1),
    ("ftval_s103c4_lo", 1),
    ("ftval_m17c3_lo", 2),
    ("ftval_m24c2_lo", 2),
    ("ftval_m28c3_lo", 1),
]
ALL = [(f"{n}_s{s}", w) for n, w in base16 for s in [0, 1]] + [
    (f"hm_fut2full_m{m}c3_s{s}", 1) for m in [30, 33] for s in range(6)
]
ALL += [
    (f"hm_fut2full_m{m}c3_s{s}", 6) for m in [37, 39, 41, 40, 42] for s in range(6)
] + [(f"hm_fut2full_m{m}c3_s{s}", 3) for m in [47, 49] for s in range(6)]
A17 = [
    (n, w * (2 if n.startswith("ftval") else 6)) for n, w in ALL if n.endswith("_s0")
]
print("A runs", len(ALL), "A17", len(A17), [f"{n}:{w}" for n, w in A17], flush=True)
cnt = np.bincount(fx)
off = np.r_[0, np.cumsum(cnt)]


def frank(s):
    oo = np.lexsort((s, fx))
    r = np.empty(len(s))
    r[oo] = np.arange(len(s)) - off[fx[oo]]
    return r / np.maximum(cnt[fx] - 1, 1)


RK = {}
ZK = {}
for n, _ in ALL:
    s = np.load(f"{RD_}/{n}/val_scores.npy").astype(np.float64)
    RK[n] = frank(s)
    ZK[n] = fz(s)


def RZ(runs):
    w = sum(x for _, x in runs)
    return sum(RK[n] * x for n, x in runs) / w, sum(ZK[n] * x for n, x in runs) / w


Rf, Zf = RZ(ALL)
Ac = np.load(f"{L}/u4749_s42_h47w3_h49w3_val_corr.npy").astype(np.float64)
FC = Ac - (Rf + 0.6 * Zf)


def Asub(runs):
    R, Z = RZ(runs)
    return FC + R + 0.6 * Z


T = open("work/fresh4_1118/src/t46_runs.txt").read().strip().split(",")
N = [f"{r}:{t}" for r in ["full5_a", "full5_b", "full5_c"] for t in ["ema", "best"]]
ZM = {r: load(r) for r in T + N}
print("loaded", flush=True)
T12 = list(np.random.default_rng(0).choice(T, 12, replace=False))
print("T12", ",".join(T12), flush=True)
open("work/fresh5_1118/src/lite12_runs.txt", "w").write(",".join(T12 + N * 2))


def Mpart(ts, k):
    return fz(sum(ZM[r] for r in ts) + k * sum(ZM[r] for r in N))


Mfull = Mpart(T, 8)
Mlite = Mpart(T12, 2)


def nv(z):
    return ndcg_np(z, y, fx)


ref = nv(fz(Ac) + Mfull)


def show(tag, a, M):
    n = nv(fz(a) + M)
    d = n - ref
    x = d[clean]
    print(
        f"{tag:34s} abs {n[clean].mean():.5f} d {x.mean():+.5f} se {x.std() / np.sqrt(len(x)):.5f} ({d[clean & ~d2].mean():+.5f} / {d[clean & d2].mean():+.5f})",
        flush=True,
    )


show("base noG (A70 + 46+6x8)", Ac, Mfull)
show("mine lite (A70 + 12+6x2)", Ac, Mlite)
show("A lite (A17 + 46+6x8)", Asub(A17), Mfull)
show("both lite (A17 + 12+6x2)", Asub(A17), Mlite)
for s in [1, 2, 3]:
    t = list(np.random.default_rng(s).choice(T, 12, replace=False))
    show(f"  both lite, other 12 draw seed {s}", Asub(A17), Mpart(t, 2))
