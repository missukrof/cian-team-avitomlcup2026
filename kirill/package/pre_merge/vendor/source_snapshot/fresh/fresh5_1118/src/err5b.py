# H4b: per-feed NDCG difference A - eq46 on clean val regressed on feed properties (multivariate OLS with t-stats)
import numpy as np, sys, os

sys.path.insert(0, "work/fresh5_1118/src")
from ev5 import *

zM = fz(np.load("work/fresh2_1117/subs/f2_eq46_stack_val.npy").astype(np.float64))
zA = fz(
    np.load(
        "work/avito_claude/research_claude/lastfeed/u4749_s42_h47w3_h49w3_val_corr.npy"
    ).astype(np.float64)
)
nM = ndcg_np(zM, y, fx)
nA = ndcg_np(zA, y, fx)
H = np.load(f"{D}/val/H.npy").astype(np.int64)
uid = np.load(f"{D}/val/user_id.npy")
het = np.load(f"{D}/val/h_etype.npy").astype(np.int64)
hes = np.load(f"{D}/val/h_esrc.npy").astype(np.int64)
hfx = np.repeat(np.arange(N), H)
Hc = np.maximum(H, 1)
sh = lambda m: np.bincount(hfx, m.astype(float), minlength=N) / Hc
I = np.load(f"{D}/feat/val_ist2.npy").astype(np.float64)
coldsh = np.bincount(fx, (I[:, 0] == 0).astype(float), minlength=N) / M
tru = np.isin(uid, np.unique(np.load(f"{D}/train/user_id.npy"))).astype(float)
npos = np.bincount(fx, y, minlength=N)
# recency-weighted share of rec clicks among the newest 20 events
pos_in_h = np.arange(len(hfx)) - np.repeat(np.r_[0, np.cumsum(H)[:-1]], H)
rec20 = np.bincount(
    hfx, ((het == 1) & (hes == 1) & (pos_in_h < 20)).astype(float), minlength=N
) / np.minimum(Hc, 20)
F = {
    "recshare": sh((het == 1) & (hes == 1)),
    "rec20": rec20,
    "searchview": sh((het == 1) & (hes == 2)),
    "et2": sh(het == 2),
    "et3": sh(het == 3),
    "et>=4": sh(het >= 4),
    "in_train": tru,
    "logH": np.log1p(H),
    "H=256": (H >= 256).astype(float),
    "logM": np.log(M),
    "coldsh": coldsh,
    "anon": (uid == 0).astype(float),
    "nclk>=2": (npos >= 2).astype(float),
    "day2": d2.astype(float),
}
m = clean & (npos > 0)
d = (nA - nM)[m]
print(
    "feeds",
    m.sum(),
    "mean A-eq46",
    round(d.mean(), 5),
    "se",
    round(d.std() / np.sqrt(m.sum()), 5),
)
print("univariate: slope per 1 sd, t")
for k, v in F.items():
    x = (v[m] - v[m].mean()) / (v[m].std() + 1e-9)
    b = (x * d).mean()
    t = b / (d.std() / np.sqrt(m.sum()))
    print(f"  {k:10s} {b:+.5f} t {t:+.2f}")
X = np.stack(
    [np.ones(m.sum())]
    + [(v[m] - v[m].mean()) / (v[m].std() + 1e-9) for v in F.values()],
    1,
)
beta, res, _, _ = np.linalg.lstsq(X, d, rcond=None)
r = d - X @ beta
s2 = r.var()
cov = s2 * np.linalg.inv(X.T @ X)
print("multivariate:")
[
    print(f"  {k:10s} {b:+.5f} t {b / np.sqrt(c):+.2f}")
    for k, b, c in zip(["const"] + list(F), beta, np.diag(cov))
]
# same for the blend gain: where does blending help most
nB = ndcg_np(zA + zM, y, fx)
g = (nB - 0.5 * (nA + nM))[m]
print("blend gain mean", round(g.mean(), 5))
for k, v in F.items():
    x = (v[m] - v[m].mean()) / (v[m].std() + 1e-9)
    b = (x * g).mean()
    t = b / (g.std() / np.sqrt(m.sum()))
    print(f"  {k:10s} {b:+.5f} t {t:+.2f}")
