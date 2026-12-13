"""07.11: covered vs uncovered candidates. The future-model adjustment is centered on covered rows (any later show within 4 d) and is 0 elsewhere,
so an uncovered candidate is treated as an average covered one. Here: CTR of covered vs uncovered rows (val), by half and by feed cold share;
a constant shift c added to covered rows (z05 base), honest by halves; the same for 'any later show ever' and 'any earlier show within 1 d';
and shift as a function of the number of later shows (0 / 1 / 2-3 / 4+ within 4 d, from leak4_X_val). research_fable/cover_shift.{log,json}."""

import json, os, sys, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
from blend import RUNS, future_flags
from train_nn import Split

va = Split("val")
nf = len(va)
y = np.asarray(va.a["c_y"]).astype(np.float64)
ts = np.asarray(va.a["timestamp"]).astype(np.int64)
fh, fc, _ = future_flags(va)
corr = 10.0 * fh - 0.5 * fc
fidr = np.repeat(np.arange(nf), va.n_cand)
pos_in = np.arange(len(y)) - va.c_off[fidr]
disc = 1.0 / np.log2(pos_in + 2.0)
npos = np.bincount(fidr, weights=y, minlength=nf)
cd = np.cumsum(1.0 / np.log2(np.arange(2, va.n_cand.max() + 2)))
idcg = np.where(npos > 0, cd[np.maximum(npos.astype(int) - 1, 0)], 1.0)


def ndcg(s):
    o = np.lexsort((y, -s, fidr))
    return np.where(
        npos > 0, np.bincount(fidr, weights=y[o] * disc, minlength=nf) / idcg, 1.0
    )


early_f = ts < np.median(ts)
early = early_f[fidr]
denom = np.maximum(va.n_cand - 1, 1)[fidr].astype(np.float64)


def rank_z(s):
    o = np.lexsort((pos_in, s, fidr))
    r = np.empty(len(s))
    r[o] = np.arange(len(s)) - va.c_off[fidr[o]]
    r = r / denom
    mu = np.bincount(fidr, weights=s, minlength=nf) / va.n_cand
    sd = (
        np.sqrt(
            np.maximum(
                np.bincount(fidr, weights=s * s, minlength=nf) / va.n_cand - mu * mu, 0
            )
        )
        + 1e-9
    )
    return r, (s - mu[fidr]) / sd[fidr]


W = {
    "lagc2": 2,
    "t4c4": 2,
    "n3ac2_lo": 2,
    "sslc3_lo": 2,
    "s103c4_lo": 2,
    "m17c3_lo": 4,
    "m24c2_lo": 4,
    "m28c3_lo": 2,
}
R, Z = 0.0, 0.0
for k, w_ in W.items():
    for i in (0, 1):
        r, z = rank_z(
            np.load(f"{RUNS}/ftval_{k}_s{i}/val_scores.npy").astype(np.float64)
        )
        R = R + w_ * r
        Z = Z + w_ * z
R, Z = R / (2 * sum(W.values())), Z / (2 * sum(W.values()))
X = np.load("research_fable/leak4_X_val.npy")
hv = np.isfinite(X[:, 5]) | (X[:, 21] > 0) | (X[:, 22] > 0)
n_later = np.nan_to_num(X[:, 21]) + np.nan_to_num(X[:, 22])
n_earlier = np.nan_to_num(X[:, 23])
ever = np.isfinite(X[:, 5])


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    return np.where(hv, av - av[hv].mean(), 0.0)


a34 = 0.5 * (load_adj("leak3") + load_adj("leak4"))
bE = np.load("research_fable/f5_bucket_ext_val.npy")
base_ctr = y.mean()
ext = np.zeros(len(y))
G = {
    "<30m": [0, 1, 2],
    "30m-24h": [3, 4, 5, 6, 7, 8],
    "1-2d": [9, 10, 11],
    "2-4d": [12, 13, 14],
}
KG = {"<30m": 0.1, "30m-24h": 0.07, "1-2d": 0.1, "2-4d": 0.1}
for g, ks in G.items():
    for b in ks:
        m = bE == b
        if m.sum() > 50:
            ext[m] = KG[g] * (y[m].mean() / base_ctr - 1)
base = R + 0.05 * Z + corr + ext + 0.05 * a34
n0 = ndcg(base)
out = {"ref": round(float(n0.mean()), 6)}
cold = np.load("runs/_cold_val.npy").astype(bool)
print(
    "CTR covered",
    round(float(y[hv].mean()), 5),
    "uncovered",
    round(float(y[~hv].mean()), 5),
    "| early: cov",
    round(float(y[hv & early].mean()), 5),
    "unc",
    round(float(y[~hv & early].mean()), 5),
    "| late: cov",
    round(float(y[hv & ~early].mean()), 5),
    "unc",
    round(float(y[~hv & ~early].mean()), 5),
    flush=True,
)
print(
    "CTR by later shows within 4 d: 0",
    round(float(y[n_later == 0].mean()), 5),
    "1",
    round(float(y[n_later == 1].mean()), 5),
    "2-3",
    round(float(y[(n_later >= 2) & (n_later <= 3)].mean()), 5),
    "4+",
    round(float(y[n_later >= 4].mean()), 5),
    "| shares",
    [
        round(float(m.mean()), 3)
        for m in [
            n_later == 0,
            n_later == 1,
            (n_later >= 2) & (n_later <= 3),
            n_later >= 4,
        ]
    ],
    flush=True,
)
print(
    "CTR by earlier shows within 1 d: 0",
    round(float(y[n_earlier == 0].mean()), 5),
    "1+",
    round(float(y[n_earlier > 0].mean()), 5),
    "share 1+",
    round(float((n_earlier > 0).mean()), 4),
    flush=True,
)
print(
    "cold: covered CTR",
    round(float(y[hv & cold].mean()), 5),
    "uncovered",
    round(float(y[~hv & cold].mean()), 5),
    "| warm: covered",
    round(float(y[hv & ~cold].mean()), 5),
    "uncovered",
    round(float(y[~hv & ~cold].mean()), 5),
    flush=True,
)
# within-feed: is a covered candidate more likely clicked than an uncovered one in the same feed? mean rank-in-feed of the blend by coverage
r_sub = R
print(
    "mean blend rank of covered",
    round(float(r_sub[hv].mean()), 4),
    "uncovered",
    round(float(r_sub[~hv].mean()), 4),
    "| positives: covered",
    round(float(r_sub[hv & (y > 0)].mean()), 4),
    "uncovered",
    round(float(r_sub[~hv & (y > 0)].mean()), 4),
    flush=True,
)


def honest_shift(mask, tag, grid):
    res = {}
    for c in grid:
        n = ndcg(base + c * mask)
        d = n - n0
        res[str(c)] = {
            "d": round(float(d.mean()), 6),
            "se": round(float(d.std() / np.sqrt(nf)), 6),
            "early": round(float(d[early_f].mean()), 6),
            "late": round(float(d[~early_f].mean()), 6),
        }
    print(tag, json.dumps(res), flush=True)
    out[tag] = res


grid = [-0.03, -0.02, -0.01, -0.005, 0.005, 0.01, 0.02, 0.03]
honest_shift(hv.astype(float), "shift covered (4 d)", grid)
honest_shift(ever.astype(float), "shift any later show ever", grid)
honest_shift((n_earlier > 0).astype(float), "shift earlier show within 1 d", grid)
honest_shift((n_later >= 4).astype(float), "shift 4+ later shows", grid)
honest_shift((hv & cold).astype(float), "shift covered cold", grid)
honest_shift((hv & ~cold).astype(float), "shift covered warm", grid)
json.dump(out, open("research_fable/cover_shift.json", "w"), indent=1)
print("done", flush=True)
