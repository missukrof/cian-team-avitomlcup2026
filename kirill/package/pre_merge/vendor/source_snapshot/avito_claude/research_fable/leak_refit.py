"""06.11: LightGBM refit of the future model (leak4 A, trained on train) on val - leaf values re-estimated on val rows inside the existing trees
(Booster.refit, decay_rate), instead of adding trees (improve2.py). Honest by val halves: refit on one half, adj on the other; init_score = B.
Compare on the evaluated half: sub + ext + k * adj_v4 vs sub + ext + k * adj_refit, and with avg(v3, .) as in the sent candidate.
research_fable/leak_refit.{log,json}. CPU 4 threads, read-only."""

import json, os, sys, time

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import numpy as np
import lightgbm as lgb
from blend import RUNS, feed_rank, future_flags
from train_nn import Split

t0 = time.time()
out = {}


def log(*a):
    print(*a, round(time.time() - t0), flush=True)


V = sys.argv[1] if len(sys.argv) > 1 else "leak4"
FS = ["f1", "f2", "f3", "f4", "f5"]
NAMES = (
    FS
    + ["log_gap_next"]
    + [f"dn_{c}" for c in FS]
    + [f"dl1_{c}" for c in FS]
    + [f"dl4_{c}" for c in FS]
    + [
        "n_later_1d",
        "n_later_1_4d",
        "n_earlier_1d",
        "log_gap_next2",
        "dn2_f5",
        "dl2_f5",
        "dl2_f4",
        "n_later_6h",
        "t_to_end_d",
    ]
)
IX = {n: i for i, n in enumerate(NAMES)}
CUR = [IX[c] for c in FS] + [IX["t_to_end_d"]]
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


def load_adj(Vn):
    av = np.load(f"research_fable/{Vn}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{Vn}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0), hv


a3, _ = load_adj("leak3")
a4, hv = load_adj(V)
X = np.load(f"research_fable/{V}_X_val.npy")
mA = lgb.Booster(model_file=f"research_fable/{V}_A.txt")
mB = lgb.Booster(model_file=f"research_fable/{V}_B.txt")
initB = mB.predict(X[:, CUR], raw_score=True)
a_chk = mA.predict(X, raw_score=True)
log(
    "loaded",
    X.shape,
    "check vs saved",
    round(float(np.abs(a_chk - np.load(f"research_fable/{V}_adj_val.npy")).max()), 5),
)
base = ndcg(s_sub + ext)


def rep(a, tag):
    r = {}
    for k in [0.03, 0.04, 0.05]:
        n1 = ndcg(s_sub + ext + k * a)
        n2 = ndcg(s_sub + ext + k * 0.5 * (a3 + a))
        r[str(k)] = {
            "alone": {
                "early": round(float((n1 - base)[early_f].mean()), 6),
                "late": round(float((n1 - base)[~early_f].mean()), 6),
                "all": round(float(n1.mean()), 6),
            },
            "avg_v3": {
                "early": round(float((n2 - base)[early_f].mean()), 6),
                "late": round(float((n2 - base)[~early_f].mean()), 6),
                "all": round(float(n2.mean()), 6),
            },
        }
    log(tag, json.dumps(r))
    return r


out["v4_as_is"] = rep(a4, "v4 as is (gain over sub+ext by half)")
for decay in [0.9, 0.5, 0.0]:
    a_ref = np.zeros(len(y))
    for fit, ev, nm in [
        (early, ~early, "fit early -> late"),
        (~early, early, "fit late -> early"),
    ]:
        m = lgb.Booster(model_file=f"research_fable/{V}_A.txt")
        m = m.refit(X[fit], y[fit], decay_rate=decay, init_score=initB[fit])
        p = m.predict(X[ev], raw_score=True)
        c = p[hv[ev]].mean()
        a_ref[ev] = np.where(hv[ev], p - c, 0.0)
        log(
            nm,
            "decay",
            decay,
            "adj mean cov",
            round(float(c), 4),
            "std",
            round(float(p[hv[ev]].std()), 4),
            "corr with v4",
            round(float(np.corrcoef(p[hv[ev]], a4[ev][hv[ev]])[0, 1]), 3),
        )
    out[f"refit_decay{decay}"] = rep(
        a_ref, f"refit decay {decay} (each half from the other)"
    )
json.dump(
    out, open("research_fable/leak_refit.json", "w"), indent=1, ensure_ascii=False
)
log("done")
