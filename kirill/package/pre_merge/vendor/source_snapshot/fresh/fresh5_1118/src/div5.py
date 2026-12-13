# H3: correlation structure of the 46 heads and Kirill's base A on val; which axes of my recipes give diversity; blends with A by group.
import numpy as np, sys, os

sys.path.insert(0, "work/fresh5_1118/src")
from ev5 import *

E = open("work/fresh2_1117/subs/f2_eq46_runs.txt").read().strip().split(",")
zA = fz(
    np.load(
        "work/avito_claude/research_claude/lastfeed/u4749_s42_h47w3_h49w3_val_corr.npy"
    ).astype(np.float64)
)
cl = clean[fx]
cor = lambda a, b: float(np.mean((a * b)[cl]))


def nd(z):
    return ndcg_np(z, y, fx)[clean].mean()


Z = {r: load(r) for r in E}
names = list(Z)
P = {}
for r in E:
    name, tag = (r.split(":") + ["best"])[:2]
    p = np.load(f"{RD(name)}/val_pred_{tag}.npy").astype(np.float64)
    P[r] = (fz(p[:, 0]), fz(p[:, 1]))
C = np.array([[cor(Z[a], Z[b]) for b in names] for a in names])
iu = np.triu_indices(len(names), 1)
print(
    "heads",
    len(names),
    "mean pairwise corr",
    round(C[iu].mean(), 4),
    "min",
    round(C[iu].min(), 4),
    "max",
    round(C[iu].max(), 4),
)
print(
    "single head ndcg mean",
    round(np.mean([nd(Z[r]) for r in names]), 5),
    "| corr with A mean",
    round(np.mean([cor(Z[r], zA) for r in names]), 4),
)
import json


def has_f5(r):
    name = r.split(":")[0]
    a = json.load(open(f"{RD(name)}/log.jsonl")) if False else None
    ck = f"{RD(name)}/best.pt"
    return None


eq = lambda rs: fz(sum(Z[r] for r in rs))
G = {
    "all": names,
    "cd": [r for r in names if "_cd" in r],
    "ic": [r for r in names if "_ic" in r or "ist2c" in r],
    "e_": [r for r in names if r.startswith("e_")],
    "g_": [r for r in names if r.startswith("g_")],
}
f5h = (
    set(
        open("work/fresh4_1118/src/eq46_f5heads.txt")
        .read()
        .strip()
        .replace("\n", ",")
        .split(",")
    )
    if os.path.exists("work/fresh4_1118/src/eq46_f5heads.txt")
    else set()
)
G["f5w"] = [r for r in names if r in f5h or r.split(":")[0] in f5h]
G["nof5w"] = [r for r in names if r not in G["f5w"]]
ZG = {k: eq(v) for k, v in G.items() if v}
print("group: n, ndcg, corr with A, blend with A (w_mine .5)")
for k, z in ZG.items():
    print(
        f"  {k:6s} n={len(G[k]):2d} ndcg {nd(z):.5f} corrA {cor(z, zA):.4f} blendA {nd(z + zA):.5f}"
    )
for a, b in [("cd", "ic"), ("e_", "g_"), ("f5w", "nof5w")]:
    if a in ZG and b in ZG:
        print(
            f"  corr eq[{a}] vs eq[{b}]: {cor(ZG[a], ZG[b]):.4f}  blend {nd(ZG[a] + ZG[b]):.5f}"
        )
h = len(names) // 2
rng = np.random.default_rng(0)
pm = rng.permutation(names)
a_ = eq(pm[:h])
b_ = eq(pm[h:])
print(
    f"  random halves: corr {cor(a_, b_):.4f} ndcg {nd(a_):.5f} {nd(b_):.5f} blend {nd(a_ + b_):.5f}"
)
zc = fz(sum(P[r][0] for r in names))
zp = fz(sum(P[r][1] for r in names))
zM = ZG["all"]
print(
    f"click heads only ndcg {nd(zc):.5f} corrA {cor(zc, zA):.4f} | pos heads only ndcg {nd(zp):.5f} corrA {cor(zp, zA):.4f} corr(c,p) {cor(zc, zp):.4f}"
)
# what explains A's residual w.r.t. eq46
rho = cor(zM, zA)
rA = zA - rho * zM
print("rho", round(rho, 4), "residual std", round(float(rA[cl].std()), 4))
for k, z in list(ZG.items())[1:] + [("c", zc), ("p", zp)]:
    print(
        f"  corr(A residual, {k}-residual) {cor(rA, z - cor(z, zM) * zM) / (np.sqrt(np.mean((z - cor(z, zM) * zM)[cl] ** 2)) * rA[cl].std() + 1e-9):.4f}"
    )
for f in [
    "oof_gbdt_day2",
    "oof_val_cv_full3",
    "oof_linstack",
    "oof_i2v_g64",
    "oof_probe_base",
]:
    try:
        g = np.load(f"{D}/feat/{f}.npy").astype(np.float64)
        g = fz(g if g.ndim == 1 else g[:, 0])
        print(
            f"  {f:22s} ndcg {nd(g):.5f} corr eq46 {cor(g, zM):.4f} corr A {cor(g, zA):.4f} | +eq46+A 3-way (w .15) {nd(zM + zA + 0.3 * g):.5f} vs 2-way {nd(zM + zA):.5f}"
        )
    except Exception as e:
        print(f, "err", e)
# upper bound exercise: how much would a third component with the same strength and correlation add? simulate with A-like noise: skip
for w in [0.3, 0.4, 0.5, 0.6]:
    print(f"2-way w_mine {w}: {nd(w * zM + (1 - w) * zA):.5f}")
