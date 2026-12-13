# lighten anchor A (u4749): subsets of Kirill's ~88 runs, evaluated in the full blend fz(A_sub) + M (M = n6x8 my part), val clean, by day.
# A_sub = A_full_valcorr - (R_full + 0.6 Z_full) + (R_sub + 0.6 Z_sub), R = weighted mean of within-feed rank in [0,1], Z = weighted mean of z (blend.py combine).
import numpy as np, sys

sys.path.insert(0, "work/fresh5_1118/src")
from ev5 import *

RD = "work/avito_claude/runs"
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
G = {"ft16": [(f"{n}_s{s}", w) for n, w in base16 for s in [0, 1]]}
G["m30_33"] = [(f"hm_fut2full_m{m}c3_s{s}", 1) for m in [30, 33] for s in range(6)]
G["m37_42"] = [
    (f"hm_fut2full_m{m}c3_s{s}", 6) for m in [37, 39, 41, 40, 42] for s in range(6)
]
G["m47"] = [(f"hm_fut2full_m47c3_s{s}", 3) for s in range(6)]
G["m49"] = [(f"hm_fut2full_m49c3_s{s}", 3) for s in range(6)]
ALL = [r for g in G.values() for r in g]
print("runs", len(ALL), "weight", sum(w for _, w in ALL), flush=True)
o = np.lexsort((np.arange(len(fx)), fx))
assert (np.diff(fx) >= 0).all()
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
    s = np.load(f"{RD}/{n}/val_scores.npy").astype(np.float64)
    RK[n] = frank(s)
    ZK[n] = fz(s)
print("loaded", flush=True)


def RZ(runs):
    w = sum(x for _, x in runs)
    return sum(RK[n] * x for n, x in runs) / w, sum(ZK[n] * x for n, x in runs) / w


Rf, Zf = RZ(ALL)
Ab = np.load(f"{L}/u4749_s42_h47w3_h49w3_val_base.npy").astype(np.float64)
Ac = np.load(f"{L}/u4749_s42_h47w3_h49w3_val_corr.npy").astype(np.float64)
res = Ab - (Rf + 0.6 * Zf)
print(
    "reproduce: base - (R+0.6Z): share |res|<1e-5",
    round(float(np.mean(np.abs(res) < 1e-5)), 4),
    "distinct values",
    np.unique(np.round(res, 4))[:8],
    flush=True,
)
FC = Ac - (Rf + 0.6 * Zf)
T = open("work/fresh4_1118/src/t46_runs.txt").read().strip().split(",")
N = [f"{r}:{t}" for r in ["full5_a", "full5_b", "full5_c"] for t in ["ema", "best"]]
M = fz(sum(load(r) for r in T) + 8 * sum(load(r) for r in N))


def Asub(runs):
    R, Z = RZ(runs)
    return FC + R + 0.6 * Z


def nv(z):
    return ndcg_np(z, y, fx)


ref = nv(fz(Ac) + M)
refA = nv(Ac)


def show(tag, runs):
    a = Asub(runs)
    nA = nv(a)
    n = nv(fz(a) + M)
    d = n - ref
    x = d[clean]
    print(
        f"{tag:40s} runs {len(runs):3d} | A alone {nA[clean].mean():.5f} ({nA[clean].mean() - refA[clean].mean():+.5f}) | blend d {x.mean():+.5f} se {x.std() / np.sqrt(len(x)):.5f} ({d[clean & ~d2].mean():+.5f} / {d[clean & d2].mean():+.5f})",
        flush=True,
    )


print(
    f"full A alone {refA[clean].mean():.5f}; blend zU+M {ref[clean].mean():.5f}",
    flush=True,
)
show("full (check = 0)", ALL)
for g in G:
    show(f"drop {g}", [r for k, v in G.items() if k != g for r in v])
for g in G:
    show(f"only {g}", G[g])
for k in [1, 2, 3]:
    sub = [
        (n, w * (2 if n.startswith("ftval") else 6) / k)
        for n, w in ALL
        if int(n[-1]) < k
    ]
    show(f"seeds s0..s{k - 1} per model (weights kept)", sub)
rng = np.random.default_rng(1)
for frac in [0.25, 0.5]:
    for i in range(3):
        idx = rng.choice(len(ALL), int(len(ALL) * frac), replace=False)
        show(f"random {int(frac * 100)}% #{i}", [ALL[j] for j in idx])
