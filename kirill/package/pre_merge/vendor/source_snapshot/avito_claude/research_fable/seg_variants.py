"""Per-segment NDCG on val of the seed117 c3 variants (raw snapshot, fine-tuned lo / no-mask / listmle / ssl-test) and of the old lines,
by history length, cold share, n_cand and val half; the blend with m17c3 replaced by each variant; where the fine-tuning gain sits.
Plus cold positives: category match with own history, f1-f5, category concentration. research_fable/seg_variants.{log,json}. CPU, read-only."""

import json, os, sys, time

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


R = {
    "lag": grp(["ftval_lagc2_s0", "ftval_lagc2_s1"]),
    "main": grp(["ftval_t4c4_s0", "ftval_t4c4_s1"]),
    "s103c3": grp(["ftval_sslc3_lo_s0", "ftval_sslc3_lo_s1"]),
    "s103c4": grp(["ftval_s103c4_lo_s0", "ftval_s103c4_lo_s1"]),
    "n3c2": grp(["ftval_n3ac2_lo_s0", "ftval_n3ac2_lo_s1"]),
    "m17c3": grp(["ftval_m17c3_lo_s0", "ftval_m17c3_lo_s1"]),
    "m17c3_nm": grp(["ftval_m17c3_nm_s0", "ftval_m17c3_nm_s1"]),
    "m17c3_mle": grp(["ftval_m17c3_mle_s0", "ftval_m17c3_mle_s1"]),
    "m17c3_sslt": grp(["ftval_m17c3_sslt_s0", "ftval_m17c3_sslt_s1"]),
    "raw_m17c3": grp(["seed117_pre1_nce3/snapshots/c3"]),
    "raw_lag_c3": grp(["seed102_lag/snapshots/c3"]),
    "raw_n3c3": grp(["seed108_ssl_nce3/snapshots/c3"]),
}
best = dict(lag=2, main=2, n3c2=2, s103c3=2, s103c4=2, m17c3=4)


def blend(w):
    return sum(R[k] * x for k, x in w.items()) / sum(w.values()) + corr


nb = ndcg(blend(best))
log("loaded, best %.5f" % nb.mean())
cold = np.load(f"{RUNS}/_cold_val.npy").astype(bool)
cs = np.bincount(fidr, weights=cold, minlength=nf) / va.n_cand
early = ts < np.median(ts)
segs = {
    "all": np.ones(nf, bool),
    "early": early,
    "late": ~early,
    "hist<=20": va.n_hist <= 20,
    "hist21-100": (va.n_hist > 20) & (va.n_hist <= 100),
    "hist101-255": (va.n_hist > 100) & (va.n_hist < 256),
    "hist>=256": va.n_hist >= 256,
    "cold<0.2": cs < 0.2,
    "cold0.2-0.35": (cs >= 0.2) & (cs < 0.35),
    "cold0.35-0.5": (cs >= 0.35) & (cs < 0.5),
    "cold>=0.5": cs >= 0.5,
    "ncand<=50": va.n_cand <= 50,
    "ncand51-100": (va.n_cand > 50) & (va.n_cand <= 100),
    "ncand>100": va.n_cand > 100,
}
out["seg_n"] = {s: int(m.sum()) for s, m in segs.items()}
nds = {k: ndcg(R[k] + corr) for k in R}
base_lm = ndcg((R["lag"] + R["main"]) / 2 + corr)
# (1) singles by segment, absolute and vs lag+main
out["single_abs"] = {
    k: {s: round(float(nds[k][m].mean()), 5) for s, m in segs.items()} for k in R
}
out["single_vs_lag_main"] = {
    k: {s: round(float((nds[k] - base_lm)[m].mean()), 5) for s, m in segs.items()}
    for k in R
}
log("singles", json.dumps({k: out["single_abs"][k]["all"] for k in R}))
# (2) fine-tuning gain by segment: ft lo - raw, nm - raw, mle - raw, nm - lo, mle - lo (seed117 c3)
pairs = {
    "lo-raw": ("m17c3", "raw_m17c3"),
    "nm-raw": ("m17c3_nm", "raw_m17c3"),
    "mle-raw": ("m17c3_mle", "raw_m17c3"),
    "sslt-raw": ("m17c3_sslt", "raw_m17c3"),
    "nm-lo": ("m17c3_nm", "m17c3"),
    "mle-lo": ("m17c3_mle", "m17c3"),
    "mle-nm": ("m17c3_mle", "m17c3_nm"),
    "raw_m17-raw_lag": ("raw_m17c3", "raw_lag_c3"),
    "raw_m17-raw_n3": ("raw_m17c3", "raw_n3c3"),
}
out["pair_diff"] = {}
for name, (a, b) in pairs.items():
    d = nds[a] - nds[b]
    out["pair_diff"][name] = {
        s: [
            round(float(d[m].mean()), 5),
            round(float(d[m].std() / np.sqrt(m.sum())), 5),
        ]
        for s, m in segs.items()
    }
log("pairs", json.dumps({k: v["all"] for k, v in out["pair_diff"].items()}))
# (3) blend with m17c3 replaced / complemented
variants = {
    "best": best,
    "nm_for_m17": {**{k: v for k, v in best.items() if k != "m17c3"}, "m17c3_nm": 4},
    "mle_for_m17": {**{k: v for k, v in best.items() if k != "m17c3"}, "m17c3_mle": 4},
    "best+mle2": {**best, "m17c3_mle": 2},
    "best+nm2": {**best, "m17c3_nm": 2},
    "best+mle2+nm2": {**best, "m17c3_mle": 2, "m17c3_nm": 2},
    "m17_mle_nm_each2": {
        **{k: v for k, v in best.items() if k != "m17c3"},
        "m17c3": 2,
        "m17c3_mle": 2,
        "m17c3_nm": 2,
    },
    "best+raw_m17_2": {**best, "raw_m17c3": 2},
}
out["blend_variants"] = {}
for name, w in variants.items():
    d = ndcg(blend(w)) - nb
    out["blend_variants"][name] = {
        s: [
            round(float(d[segs[s]].mean()), 5),
            round(float(d[segs[s]].std() / np.sqrt(segs[s].sum())), 5),
        ]
        for s in ["all", "early", "late", "hist21-100", "cold0.35-0.5"]
    }
    out["blend_variants"][name]["abs_all"] = round(float(ndcg(blend(w)).mean()), 5)
log(
    "blends",
    json.dumps({k: [v["abs_all"], v["all"]] for k, v in out["blend_variants"].items()}),
)
# (4) cold positives: category in own history, f1-f5, category concentration
cat = np.asarray(va.a["c_cat"]).astype(np.int64)
hcat = np.asarray(va.a["h_cat"]).astype(np.int64)
f_h = np.repeat(np.arange(nf), va.n_hist)
hk = np.unique((f_h << 32) | hcat)
ck = (fidr.astype(np.int64) << 32) | cat
idx = np.minimum(np.searchsorted(hk, ck), len(hk) - 1)
cat_in_hist = hk[idx] == ck
cf = np.asarray(va.a["c_f"]).astype(np.float64)
pos = y > 0
C = {}
for name, m in [
    ("cold_pos", pos & cold),
    ("warm_pos", pos & ~cold),
    ("cold_neg", ~pos & cold),
    ("warm_neg", ~pos & ~cold),
]:
    u, c = np.unique(cat[m], return_counts=True)
    top = np.argsort(-c)[:5]
    C[name] = {
        "n": int(m.sum()),
        "cat_in_own_hist": round(float(cat_in_hist[m].mean()), 4),
        "f_mean": [round(float(v), 3) for v in cf[m].mean(0)],
        "f_median": [round(float(v), 3) for v in np.median(cf[m], 0)],
        "top5_cat_share": round(float(c[top].sum() / c.sum()), 3),
        "n_cat": int(len(u)),
    }
# positive rate conditioned on cat_in_hist, cold vs warm
for name, m in [("cold", cold), ("warm", ~cold)]:
    C[f"{name}_pos_rate_cat_in_hist"] = round(float(y[m & cat_in_hist].mean()), 5)
    C[f"{name}_pos_rate_cat_not_in_hist"] = round(float(y[m & ~cat_in_hist].mean()), 5)
    C[f"{name}_share_cat_in_hist"] = round(float(cat_in_hist[m].mean()), 4)
# rank of cold positives by cat_in_hist under the best blend
o = np.lexsort((y, -blend(best), fidr))
rk = np.empty(len(y), np.int64)
rk[o] = np.arange(len(y)) - va.c_off[fidr[o]]
pct = rk / np.maximum(va.n_cand[fidr] - 1, 1)
for name, m in [
    ("cold_pos_cat_in_hist", pos & cold & cat_in_hist),
    ("cold_pos_cat_not", pos & cold & ~cat_in_hist),
    ("warm_pos_cat_in_hist", pos & ~cold & cat_in_hist),
    ("warm_pos_cat_not", pos & ~cold & ~cat_in_hist),
]:
    C[f"rank_pct_{name}"] = [int(m.sum()), round(float(pct[m].mean()), 4)]
out["cold_content"] = C
log("cold_content", json.dumps(C)[:1500])
json.dump(
    out, open("research_fable/seg_variants.json", "w"), indent=1, ensure_ascii=False
)
log("done")
