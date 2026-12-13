"""06.11: combine the train-learned future adjustment (leak3) with the blend in log-odds space instead of rank space:
p(y | blend rank position, n_cand group) fitted on one half of val (binned), final = logit(p) + k * adj, scored on the other half (both directions).
Also rank-space reference and the extended f5 buckets. research_fable/leak_cal.{log,json}. CPU, 4 threads, read-only."""

import json, os, sys, time

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import numpy as np
from blend import RUNS, feed_rank, future_flags
from train_nn import Split

t0 = time.time()
out = {}


def log(*a):
    print(*a, round(time.time() - t0), flush=True)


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


def grp(runs):
    return sum(
        feed_rank(va, np.load(f"{RUNS}/{r}/val_scores.npy").astype(np.float64))
        for r in runs
    ) / len(runs)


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
s_raw = sum(grp([f"ftval_{k}_s0", f"ftval_{k}_s1"]) * w for k, w in W.items()) / sum(
    W.values()
)
s_sub = s_raw + corr
n_sub = ndcg(s_sub)
early = ts < np.median(ts)
er = early[fidr]
adj = np.load("research_fable/leak3_adj_val.npy").astype(np.float64)
X = np.load("research_fable/leak3_X_val.npy")
hf = np.isfinite(X[:, 5]) | (X[:, 21] > 0) | (X[:, 22] > 0)
a0 = np.where(hf, adj - adj[hf].mean(), 0.0)
bE = np.load("research_fable/f5_bucket_ext_val.npy")
base_ctr = y.mean()
G = {
    "<30m": [0, 1, 2],
    "30m-24h": [3, 4, 5, 6, 7, 8],
    "1-2d": [9, 10, 11],
    "2-4d": [12, 13, 14],
}
KG = {"<30m": 0.1, "30m-24h": 0.07, "1-2d": 0.1, "2-4d": 0.1}
ext = np.zeros(len(y))
for g, ks in G.items():
    for b in ks:
        m = bE == b
        if m.sum() > 50:
            ext[m] = KG[g] * (y[m].mean() / base_ctr - 1)
# rank position of the blend within feed (0 = top), as a fraction, and n_cand group
o = np.lexsort((-s_sub, fidr))
rk = np.empty(len(y), np.int64)
rk[o] = np.arange(len(y)) - va.c_off[fidr[o]]
frac = rk / np.maximum(va.n_cand[fidr] - 1, 1)
ng = np.digitize(va.n_cand[fidr], [51, 101])
NB = 40
bins = np.minimum((frac * NB).astype(int), NB - 1)
cell = ng * NB + bins


def fit_map(mask):
    cnt = np.bincount(cell[mask], minlength=3 * NB)
    pos = np.bincount(cell[mask], weights=y[mask], minlength=3 * NB)
    p = (pos + 0.5) / (cnt + 1.0)
    return np.log(p / (1 - p))


def rep(n, tag):
    d = n - n_sub
    r = {
        "all": round(float(n.mean()), 6),
        "early": round(float(n[early].mean()), 6),
        "late": round(float(n[~early].mean()), 6),
        "d": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(nf)), 6),
    }
    log(tag, json.dumps(r))
    return r


res = {
    "rank_ext": rep(ndcg(s_sub + ext), "rank: sub + ext"),
    "rank_ext_adj05": rep(ndcg(s_sub + ext + 0.05 * a0), "rank: sub + ext + adj 0.05"),
}
# logit-space: mapping fitted on the other half (honest); the 1e-7 tie term of feed_rank is kept via s_raw
L = np.where(er, fit_map(~er)[cell], fit_map(er)[cell])
out["map_check"] = {
    "logit_top_bin_n<=50": round(float(fit_map(np.ones(len(y), bool))[0]), 3),
    "logit_bin20": round(float(fit_map(np.ones(len(y), bool))[20]), 3),
    "logit_last": round(float(fit_map(np.ones(len(y), bool))[NB - 1]), 3),
}
base_l = (
    L + 1e-3 * s_raw + corr * 100
)  # keep future flags dominant and the blend order inside a bin
res["logit_base"] = rep(ndcg(base_l), "logit: base (mapping only)")
for k in [0.25, 0.5, 0.75, 1.0, 1.5]:
    res[f"logit_adj_{k}"] = rep(ndcg(base_l + k * a0), f"logit: + adj k {k}")
    res[f"logit_adj_{k}_ext"] = rep(
        ndcg(base_l + k * a0 + 3.0 * ext), f"logit: + adj k {k} + ext x3"
    )
# hybrid: rank-space blend with the adjustment scaled by the local slope of the logit map (d rank / d logit)
out["res"] = res
json.dump(out, open("research_fable/leak_cal.json", "w"), indent=1, ensure_ascii=False)
log("done")
