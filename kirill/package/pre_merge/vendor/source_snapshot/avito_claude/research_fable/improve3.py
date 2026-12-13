"""06.11: val labels as item memory for test. Time-consistent check on val: for rows of the late half, the item's shows and clicks
in the early half (smoothed CTR, bins by shows); lifts; NDCG on the late half on top of the sent candidate with k grid.
Also the same for cold items (not in train) only. research_fable/improve3.{log,json}. CPU, 4 threads."""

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
early = ts < np.median(ts)
er = early[fidr]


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
s_sent = s_sub + ext + 0.04 * 0.5 * (a3c + a4c)
n_sent = ndcg(s_sent)
item = np.asarray(va.a["c_item"]).astype(np.int64)
cold = np.load(f"{RUNS}/_cold_val.npy").astype(bool)
# item stats from the early half, applied to late rows
u, inv = np.unique(item, return_inverse=True)
shows_e = np.bincount(inv, weights=er.astype(float), minlength=len(u))
clicks_e = np.bincount(inv, weights=y * er, minlength=len(u))
sh, cl = shows_e[inv], clicks_e[inv]
late = ~er
out["late_rows_with_early_shows"] = round(float((sh[late] > 0).mean()), 4)
out["late_rows_cold_with_early_shows"] = round(float((sh[late & cold] > 0).mean()), 4)
prior = base_ctr
ctr_s = (cl + 20 * prior) / (sh + 20)  # smoothed
bins_sh = np.digitize(sh, [1, 3, 10, 30])
tab = {}
for b in range(5):
    m = late & (bins_sh == b)
    tab[f"shows_bin{b}"] = {
        "n": int(m.sum()),
        "share_late": round(float(m.sum() / late.sum()), 4),
        "ctr": round(float(y[m].mean()), 4) if m.any() else None,
        "lift": round(float(y[m].mean() / y[late].mean() - 1), 3) if m.any() else None,
    }
out["lift_by_early_shows"] = tab
log("by shows", json.dumps(tab))
# by smoothed CTR among items with >= 3 early shows
m3 = late & (sh >= 3)
q = np.quantile(ctr_s[m3], [0.25, 0.5, 0.75])
bc = np.digitize(ctr_s, q)
tab2 = {}
for b in range(4):
    m = m3 & (bc == b)
    tab2[f"ctr_q{b}"] = {
        "n": int(m.sum()),
        "ctr": round(float(y[m].mean()), 4),
        "lift": round(float(y[m].mean() / y[late].mean() - 1), 3),
    }
out["lift_by_early_ctr_q"] = tab2
out["ctr_q"] = q.round(4).tolist()
log("by ctr", json.dumps(tab2), q.round(4).tolist())


# additive correction on late rows: log-ratio of smoothed CTR to base, only where sh >= 1; k grid; report late-half NDCG
def rep_late(s, tag):
    n = ndcg(s)
    d = n - n_sent
    r = {
        "late": round(float(n[~early].mean()), 6),
        "sent_late": round(float(n_sent[~early].mean()), 6),
        "d_late": round(float(d[~early].mean()), 6),
        "se": round(float(d[~early].std() / np.sqrt((~early).sum())), 6),
    }
    log(tag, json.dumps(r))
    return r


res = {}
feat = np.where(sh >= 1, np.log(ctr_s / prior), 0.0)
for k in [0.01, 0.02, 0.04, 0.07, 0.1]:
    res[f"logratio_{k}"] = rep_late(s_sent + k * feat, f"log CTR ratio, k {k}")
    res[f"logratio_cold_{k}"] = rep_late(
        s_sent + k * np.where(cold, feat, 0.0), f"log CTR ratio cold only, k {k}"
    )
# bucket lifts by (shows bin x clicks>0) estimated on late itself would leak; instead lift from the early half mapping is what feat is
out["res"] = res
json.dump(out, open("research_fable/improve3.json", "w"), indent=1, ensure_ascii=False)
log("done")
