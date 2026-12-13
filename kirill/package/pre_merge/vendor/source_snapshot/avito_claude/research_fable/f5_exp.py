"""06.11: bucket lifts of the extended f5 correction relative to the base model's expectation instead of the overall CTR.
Expected CTR of a row = mean label of val rows with the same within-feed rank bin of the blend (20 bins), taken from the other val half;
lift_exp(bucket) = sum(y) / sum(expected) - 1, lift_ctr(bucket) = mean(y) / base_ctr - 1 (as now). Honest by halves: lifts and the rank->CTR map
from the other half; k by groups as in sub_leak.py (ext_k). On top of sub, and on top of the sent candidate (sub + 0.04 avg(v3, v4)).
research_fable/f5_exp.{log,json}. CPU, read-only."""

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
s_sub = (
    sum(grp([f"ftval_{k}_s0", f"ftval_{k}_s1"]) * w_ for k, w_ in W.items())
    / sum(W.values())
    + corr
)
early_f = ts < np.median(ts)
early = early_f[fidr]


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0)


s_sent = s_sub + 0.04 * 0.5 * (load_adj("leak3") + load_adj("leak4"))
# within-feed rank of the blend in 20 bins -> expected CTR
r_sub = feed_rank(va, s_sub - corr)
rb = np.minimum((r_sub * 20).astype(int), 19)
bE = np.load("research_fable/f5_bucket_ext_val.npy")
bE = np.where(bE < 0, 18, bE)
G = {
    "<30m": [0, 1, 2],
    "30m-24h": [3, 4, 5, 6, 7, 8],
    "1-2d": [9, 10, 11],
    "2-4d": [12, 13, 14],
}
KG = {"<30m": 0.1, "30m-24h": 0.07, "1-2d": 0.1, "2-4d": 0.1}
names = [
    f"{g} {s}"
    for g in ["<30m", "30m-6h", "6-24h", "1-2d", "2-4d", ">4d"]
    for s in ["up", "down", "same"]
] + ["none"]


def lifts(fit_mask, kind):
    """kind ctr: mean(y)/base - 1; kind exp: sum(y)/sum(expected) - 1 with expected from the rank bin map on fit_mask."""
    L = np.zeros(19)
    if kind == "ctr":
        base = y[fit_mask].mean()
        for b in range(15):
            m = fit_mask & (bE == b)
            if m.sum() > 50:
                L[b] = y[m].mean() / base - 1
    else:
        ctr_bin = np.array([y[fit_mask & (rb == i)].mean() for i in range(20)])
        e = ctr_bin[rb]
        for b in range(15):
            m = fit_mask & (bE == b)
            if m.sum() > 50:
                L[b] = y[m].sum() / e[m].sum() - 1
    return L


def ext_from(L):
    k = np.zeros(19)
    for g, ks in G.items():
        for b in ks:
            k[b] = KG[g]
    return (k * L)[bE]


out["lifts"] = {}
for half, fit in [("fit_early", early), ("fit_late", ~early)]:
    Lc, Le = lifts(fit, "ctr"), lifts(fit, "exp")
    out["lifts"][half] = {
        names[b]: {
            "ctr": round(float(Lc[b]), 3),
            "exp": round(float(Le[b]), 3),
            "share": round(float((fit & (bE == b)).mean()), 4),
        }
        for b in range(15)
    }
    log(
        half,
        "lifts ctr vs exp:",
        " ".join(f"{names[b]}: {Lc[b]:+.2f}/{Le[b]:+.2f}" for b in range(15)),
    )


def honest(base_s, kind, scale=1.0):
    """NDCG of base + ext with lifts from the other half, per feed; returns all/early/late and the gain vs base."""
    n_base = ndcg(base_s)
    s = base_s.copy()
    for fit, ev in [(early, ~early), (~early, early)]:
        L = lifts(fit, kind)
        e = ext_from(L) * scale
        s[ev] = base_s[ev] + e[ev]
    n = ndcg(s)
    d = n - n_base
    return {
        "all": round(float(n.mean()), 6),
        "early": round(float(n[early_f].mean()), 6),
        "late": round(float(n[~early_f].mean()), 6),
        "d": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(nf)), 6),
    }


res = {}
for bn, bs in [("sub", s_sub), ("sent(sub+0.04avg34)", s_sent)]:
    for kind in ["ctr", "exp"]:
        for sc in [1.0, 1.5, 2.0] if kind == "exp" else [1.0]:
            r = honest(bs, kind, sc)
            res[f"{bn}|{kind}|x{sc}"] = r
            log(bn, kind, "x", sc, json.dumps(r))
out["res"] = res
json.dump(out, open("research_fable/f5_exp.json", "w"), indent=1, ensure_ascii=False)
log("done")
