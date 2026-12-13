"""06.11: continue boosting the train-learned future model (leak4 A on top of B) on val, OOF by halves: fit on one half (init_score = B raw,
init_model = A), score the other; adj' = A increment + new trees. Compare with the sent candidate (ext + 0.04 avg(v3, v4)) and with v4 alone.
Also: a fresh small model on val residuals (init_score = B + A). research_fable/improve2.{log,json}. CPU, 4 threads, PYTHONPATH=research_fable/pylib."""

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
    sum(grp([f"ftval_{k}_s0", f"ftval_{k}_s1"]) * w for k, w in W.items())
    / sum(W.values())
    + corr
)
early = ts < np.median(ts)
er = early[fidr]
X = np.load("research_fable/leak4_X_val.npy")
hf = np.isfinite(X[:, 5]) | (X[:, 21] > 0) | (X[:, 22] > 0)
NAMES = (
    ["f1", "f2", "f3", "f4", "f5", "log_gap_next"]
    + [f"dn_{c}" for c in "f1 f2 f3 f4 f5".split()]
    + [f"dl1_{c}" for c in "f1 f2 f3 f4 f5".split()]
    + [f"dl4_{c}" for c in "f1 f2 f3 f4 f5".split()]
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
CUR = [0, 1, 2, 3, 4, 29]
mB = lgb.Booster(model_file="research_fable/leak4_B.txt")
mA = lgb.Booster(model_file="research_fable/leak4_A.txt")
b_raw = mB.predict(X[:, CUR], raw_score=True)
a_inc = mA.predict(X, raw_score=True)
a4 = np.load("research_fable/leak4_adj_val.npy").astype(np.float64)
log("check saved adj == A inc", float(np.abs(a4 - a_inc).max()))


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0)


a3c, a4c = load_adj("leak3"), load_adj("leak4")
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
n_sent = ndcg(s_sub + ext + 0.04 * 0.5 * (a3c + a4c))


def rep(n, tag):
    d = n - n_sent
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
    "sent": rep(n_sent, "sent"),
    "v4_0.03": rep(ndcg(s_sub + 0.03 * a4c), "v4 alone 0.03"),
    "ext+v4_0.04": rep(ndcg(s_sub + ext + 0.04 * a4c), "ext + v4 0.04"),
}
P = dict(
    objective="binary",
    learning_rate=0.02,
    num_leaves=15,
    min_data_in_leaf=300,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=20,
    num_threads=4,
    verbose=-1,
    max_bin=127,
)
for rounds in [50, 150, 300]:
    adj_c = np.zeros(len(y))
    for fit_mask in [er, ~er]:
        ds = lgb.Dataset(
            X[fit_mask], y[fit_mask], init_score=b_raw[fit_mask], feature_name=NAMES
        )
        m = lgb.train(P, ds, rounds, init_model=mA)
        adj_c[~fit_mask] = m.predict(X[~fit_mask], raw_score=True)
    ac = np.where(hf, adj_c - adj_c[hf].mean(), 0.0)
    out[f"corr_cont{rounds}_v4"] = round(float(np.corrcoef(ac[hf], a4c[hf])[0, 1]), 3)
    for k in [0.03, 0.04, 0.05, 0.06]:
        res[f"cont{rounds}_{k}"] = rep(
            ndcg(s_sub + k * ac), f"continued {rounds} rounds, k {k}"
        )
        res[f"ext+cont{rounds}_{k}"] = rep(
            ndcg(s_sub + ext + k * ac), f"ext + continued {rounds}, k {k}"
        )
        res[f"ext+avg(cont{rounds},v3)_{k}"] = rep(
            ndcg(s_sub + ext + k * 0.5 * (ac + a3c)),
            f"ext + avg(cont{rounds}, v3), k {k}",
        )
# fresh residual model on val with the NN rank as a feature (OOF), small
o = np.lexsort((-(s_sub + ext), fidr))
rk = np.empty(len(y), np.int64)
rk[o] = np.arange(len(y)) - va.c_off[fidr[o]]
frac = rk / np.maximum(va.n_cand[fidr] - 1, 1)
X2 = np.column_stack([X, frac, a4c, va.n_hist[fidr], va.n_cand[fidr]]).astype(
    np.float32
)
N2 = NAMES + ["blend_frac", "adj_v4", "n_hist", "n_cand"]
for rounds in [100, 300]:
    adj_c = np.zeros(len(y))
    for fit_mask in [er, ~er]:
        ds = lgb.Dataset(
            X2[fit_mask],
            y[fit_mask],
            init_score=(b_raw + a_inc)[fit_mask],
            feature_name=N2,
        )
        m = lgb.train({**P, "num_leaves": 15}, ds, rounds)
        adj_c[~fit_mask] = m.predict(X2[~fit_mask], raw_score=True)
    imp = sorted(zip(N2, m.feature_importance("gain").round(0)), key=lambda x: -x[1])[
        :8
    ]
    log("fresh", rounds, imp)
    for k in [0.02, 0.04, 0.06]:
        res[f"ext+v4_0.04+fresh{rounds}_{k}"] = rep(
            ndcg(s_sub + ext + 0.04 * a4c + k * adj_c),
            f"ext + v4 0.04 + fresh {rounds} k {k}",
        )
out["res"] = res
json.dump(out, open("research_fable/improve2.json", "w"), indent=1, ensure_ascii=False)
log("done")
