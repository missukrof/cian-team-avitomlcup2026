# full-blend val analysis with the true anchor: A_test = z(u4749) + 0.2*z(GBDT cfrec_prev2). Val analog: OOF GBDT. Grid over GBDT weight and my-part weight.
import numpy as np, sys

sys.path.insert(0, "work/fresh5_1118/src")
from ev5 import *

F = "work/fresh_1113/data/feat"
# 1) check test anchor composition
K = np.load(F + "/test_v1_K.npy")
ft = K[:, 0]
s0 = np.r_[0, np.flatnonzero(np.diff(ft)) + 1]
c0 = np.diff(np.r_[s0, len(ft)])
iv = np.repeat(np.arange(len(s0)), c0)


def zt(x):
    x = np.asarray(x, np.float64)
    mu = np.add.reduceat(x, s0) / c0
    d = x - mu[iv]
    sd = np.sqrt(np.add.reduceat(d * d, s0) / c0)
    return d / (sd[iv] + 1e-9)


At = np.load(F + "/test_score_anchorA.npy").astype(np.float64)
Ut = np.load(F + "/test_his_base.npy").astype(np.float64)
Gt = np.load(
    F + "/test_as2_v1_X_covis2_ist2_prev_cf_svd64_f5dyn_pte_cfrec_prev2.npy"
).astype(np.float64)
for g in [0.0, 0.2]:
    print(
        f"test: corr(z anchorA, z(zU+{g}zG)) = {np.corrcoef(zt(At), zt(zt(Ut) + g * zt(Gt)))[0, 1]:.6f}",
        flush=True,
    )
print(
    "test anchorA per-feed std mean",
    float(
        np.sqrt(
            np.add.reduceat((At - (np.add.reduceat(At, s0) / c0)[iv]) ** 2, s0) / c0
        ).mean()
    ),
    flush=True,
)
# 2) val
T = open("work/fresh4_1118/src/t46_runs.txt").read().strip().split(",")
R = ["full5_a", "full5_b", "full5_c"]
N = [f"{r}:{t}" for r in R for t in ["ema", "best"]]
zU = fz(
    np.load(
        "work/avito_claude/research_claude/lastfeed/u4749_s42_h47w3_h49w3_val_corr.npy"
    ).astype(np.float64)
)
zG = fz(
    np.load(
        F + "/oof_as2_v1_X_covis2_ist2_prev_cf_svd64_f5dyn_pte_cfrec_prev2.npy"
    ).astype(np.float64)
)
M = fz(sum(load(r) for r in T) + 8 * sum(load(r) for r in N))
M0 = fz(sum(load(r) for r in T))


def nv(z):
    return ndcg_np(z, y, fx)


def show(tag, n, ref):
    d = n - ref
    x = d[clean]
    print(
        f"{tag:44s} {n[clean].mean():.5f}  d {x.mean():+.5f} se {x.std() / np.sqrt(len(x)):.5f} ({d[clean & ~d2].mean():+.5f} / {d[clean & d2].mean():+.5f})",
        flush=True,
    )


print(
    "singles: U",
    f"{nv(zU)[clean].mean():.5f}",
    "G",
    f"{nv(zG)[clean].mean():.5f}",
    "M",
    f"{nv(M)[clean].mean():.5f}",
    "corr U-G",
    f"{np.mean((zU * zG)[clean[fx]]):.3f}",
    "M-G",
    f"{np.mean((M * zG)[clean[fx]]):.3f}",
    flush=True,
)
cur = nv(fz(zU + 0.2 * zG) + M)
show("CURRENT n6x8 analog: z(U+0.2G) + M", cur, cur)
show("old val analog: zU + M (no GBDT)", nv(zU + M), cur)
show("c_t46_z10 analog: z(U+0.2G) + M0", nv(fz(zU + 0.2 * zG) + M0), cur)
for g in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7]:
    for m in [0.8, 1.0, 1.25, 1.5]:
        show(f"zU + {g}*zG + {m}*M", nv(zU + g * zG + m * M), cur)
