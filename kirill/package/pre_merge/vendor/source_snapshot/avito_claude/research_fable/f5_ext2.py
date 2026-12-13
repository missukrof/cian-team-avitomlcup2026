"""06.11: f5-dynamics extension restricted to the gap groups that exist in public/private test: bucket shares by test part,
OOF gain on val by group subset, per-group k, lift stability by val half. Uses research_fable/f5_bucket_ext_{val,test}.npy from f5_ext.py.
research_fable/f5_ext2.{log,json}. CPU, 4 threads, read-only."""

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
    sum(grp([f"ftval_{k}_s0", f"ftval_{k}_s1"]) * w for k, w in W.items())
    / sum(W.values())
    + corr
)
n_sub = ndcg(s_sub)
log("sub %.6f" % n_sub.mean())
bE_v = np.load("research_fable/f5_bucket_ext_val.npy")
bE_t = np.load("research_fable/f5_bucket_ext_test.npy")
names = [
    f"{g} {s}"
    for g in ["<30m", "30m-6h", "6-24h", "1-2d", "2-4d", ">4d"]
    for s in ["up", "down", "same"]
]
m = np.load("research_fable/test_meta.npz")
nc_t, ts_t = m["n_cand"], m["ts"]
order = np.argsort(ts_t, kind="stable")
pub_f = np.zeros(len(nc_t), bool)
pub_f[order[: int(round(0.3 * len(nc_t)))]] = True
pub = np.repeat(pub_f, nc_t)
out["spans_days"] = {
    "val": round(float((ts.max() - ts.min()) / 86400), 2),
    "test": round(float((ts_t.max() - ts_t.min()) / 86400), 2),
    "val_end_to_test_start": round(float((ts_t.min() - ts.max()) / 86400), 2),
    "public_end_to_test_end": round(float((ts_t.max() - ts_t[pub_f].max()) / 86400), 2),
}
early = ts < np.median(ts)
er = early[fidr]
out["bucket_share"] = {
    names[k]: {
        "val": round(float((bE_v == k).mean()), 4),
        "val_early": round(float((bE_v[er] == k).mean()), 4),
        "val_late": round(float((bE_v[~er] == k).mean()), 4),
        "public": round(float((bE_t[pub] == k).mean()), 4),
        "private": round(float((bE_t[~pub] == k).mean()), 4),
    }
    for k in range(18)
}
log("spans", out["spans_days"])
log("shares", json.dumps(out["bucket_share"]))
base_ctr = y.mean()


def lifts(b, mask):
    bs = y[mask].mean()
    return np.r_[
        [
            y[mask & (b == k)].mean() / bs - 1 if (mask & (b == k)).sum() > 50 else 0.0
            for k in range(18)
        ],
        0.0,
    ]


L_e, L_l, L_a = lifts(bE_v, er), lifts(bE_v, ~er), lifts(bE_v, np.ones(len(y), bool))
out["lift_by_half"] = {
    names[k]: [
        round(float(L_e[k]), 3),
        round(float(L_l[k]), 3),
        round(float(L_a[k]), 3),
    ]
    for k in range(18)
}
oof_l = np.where(er, L_l[bE_v], L_e[bE_v])
ins_l = L_a[bE_v]
G = {
    "<30m": [0, 1, 2],
    "30m-24h": [3, 4, 5, 6, 7, 8],
    "1-2d": [9, 10, 11],
    "2-4d": [12, 13, 14],
    ">4d": [15, 16, 17],
}
gid = np.full(len(y), -1)
for gi, (g, ks) in enumerate(G.items()):
    gid[np.isin(bE_v, ks)] = gi


def corr_of(kg, oof=True):  # kg: dict group -> k
    L = oof_l if oof else ins_l
    k = np.zeros(len(y))
    for gi, g in enumerate(G):
        k[gid == gi] = kg.get(g, 0.0)
    return k * L


def rep(n, tag):
    d = n - n_sub
    r = {
        "all": round(float(n.mean()), 6),
        "early": round(float(n[early].mean()), 6),
        "late": round(float(n[~early].mean()), 6),
        "d_all": round(float(d.mean()), 6),
        "d_se": round(float(d.std() / np.sqrt(nf)), 6),
    }
    log(tag, json.dumps(r))
    return r


res = {}
res["base6_k0.07"] = rep(
    ndcg(s_sub + corr_of({"30m-24h": 0.07})), "6 buckets k 0.07 oof"
)
res["base6_k0.1"] = rep(ndcg(s_sub + corr_of({"30m-24h": 0.1})), "6 buckets k 0.1 oof")
for sub_name, groups in [
    ("+1-2d", ["1-2d"]),
    ("+1-2d+2-4d", ["1-2d", "2-4d"]),
    ("+<30m+1-2d+2-4d", ["<30m", "1-2d", "2-4d"]),
    ("+all", ["<30m", "1-2d", "2-4d", ">4d"]),
]:
    for k0 in [0.07, 0.1]:
        for k2 in [0.05, 0.1, 0.15, 0.2]:
            kg = {"30m-24h": k0, **{g: k2 for g in groups}}
            res[f"{sub_name} k0 {k0} kx {k2}"] = rep(
                ndcg(s_sub + corr_of(kg)), f"{sub_name} k0 {k0} kx {k2} oof"
            )
# per-group k fitted on one half, scored on the other
grid = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]
fit = {}
for fit_name, fmask in [("fit_early", early), ("fit_late", ~early)]:
    kg = {"30m-24h": 0.07}
    for g in ["<30m", "1-2d", "2-4d", ">4d", "30m-24h"]:
        bestk, bestv = None, -1
        for k in grid:
            v = ndcg(s_sub + corr_of({**kg, g: k}))[fmask].mean()
            if v > bestv:
                bestv, bestk = v, k
        kg[g] = bestk
    n = ndcg(s_sub + corr_of(kg))
    fit[fit_name] = {
        "k": kg,
        "fit": round(float(n[fmask].mean()), 6),
        "other": round(float(n[~fmask].mean()), 6),
        "sub_other": round(float(n_sub[~fmask].mean()), 6),
        "d_other": round(float((n - n_sub)[~fmask].mean()), 6),
    }
    log(fit_name, json.dumps(fit[fit_name]))
out["res"] = res
out["fit"] = fit
json.dump(out, open("research_fable/f5_ext2.json", "w"), indent=1, ensure_ascii=False)
log("done")
