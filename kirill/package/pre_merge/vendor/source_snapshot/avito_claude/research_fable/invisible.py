"""08.11: positives that no line (34: 16 base + hm12 + h37) puts into its own top-10 - what they are, vs visible positives and vs all rows.
Best rank over lines, cold, n_cand, n_hist, f5 bucket, model coverage/sign, future flag, candidate position in the feed file, seen in other feeds' histories (val+test), category in own history.
research_fable/invisible.{log,json}. Read-only."""

import json, os, sys, time, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
from blend import RUNS, future_flags
from train_nn import Split

t0 = time.time()
OUT = {}


def log(*a):
    print(*a, f"[{time.time() - t0:.0f}s]", flush=True)


va = Split("val")
nf = len(va)
log("keys", sorted(va.a.keys()))
y = np.asarray(va.a["c_y"]).astype(np.float64)
fidr = np.repeat(np.arange(nf), va.n_cand)
pos_in = np.arange(len(y)) - va.c_off[fidr]
fh, fc, _ = future_flags(va)


def ranks(s):
    o = np.lexsort((y, -s, fidr))
    rk = np.empty(len(s), np.int64)
    rk[o] = np.arange(len(s)) - va.c_off[fidr[o]]
    return rk


NAMES = [
    f"ftval_{g}_s{i}"
    for g in [
        "lagc2",
        "t4c4",
        "n3ac2_lo",
        "sslc3_lo",
        "s103c4_lo",
        "m17c3_lo",
        "m24c2_lo",
        "m28c3_lo",
    ]
    for i in (0, 1)
] + [f"hm_fut2full_m{m}c3_s{i}" for m in (30, 33, 37) for i in range(6)]
best = np.full(len(y), 10**6, np.int64)
nt10 = np.zeros(len(y), np.int32)
for n in NAMES:
    rk = ranks(np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64))
    best = np.minimum(best, rk)
    nt10 += rk < 10
log("lines", len(NAMES))
P = y > 0
inv = P & (nt10 == 0)
vis = P & (nt10 > 0)
log(
    "positives",
    int(P.sum()),
    "invisible",
    int(inv.sum()),
    round(float(inv.sum() / P.sum()), 4),
)
br = best[inv]
OUT["best_rank_invisible"] = {
    "10-14": round(float(((br >= 10) & (br < 15)).mean()), 3),
    "15-19": round(float(((br >= 15) & (br < 20)).mean()), 3),
    "20-29": round(float(((br >= 20) & (br < 30)).mean()), 3),
    "30-49": round(float(((br >= 30) & (br < 50)).mean()), 3),
    "50+": round(float((br >= 50).mean()), 3),
    "median": int(np.median(br)),
}
log("best rank over 34 lines among invisible positives:", OUT["best_rank_invisible"])
cold = np.load("runs/_cold_val.npy").astype(bool)
nc = va.n_cand[fidr]
nh = np.asarray(va.n_hist)[fidr]
bE = np.load("research_fable/f5_bucket_ext_val.npy")
Xv = np.load("research_fable/leak4_X_val.npy")
hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
a4 = np.load("research_fable/leak4_adj_val.npy").astype(np.float64)
a4 = np.where(hv, a4 - a4[hv].mean(), 0.0)
h_item = np.asarray(va.a["h_item"])
c_item = np.asarray(va.a["c_item"])
# seen in any val/test history (not necessarily own feed)
te = Split("test")
seen_items = np.union1d(np.unique(h_item), np.unique(np.asarray(te.a["h_item"])))
seen = np.isin(c_item, seen_items)
inhist = np.zeros(len(y), bool)
for i in range(nf):
    hs = set(h_item[va.h_off[i] : va.h_off[i + 1]].tolist())
    cs = slice(va.c_off[i], va.c_off[i + 1])
    inhist[cs] = np.fromiter((x in hs for x in c_item[cs]), bool, va.n_cand[i])
# how many times the item appears as a candidate across val+test feeds (popularity of the candidate)
allc = np.concatenate([c_item, np.asarray(te.a["c_item"])])
u, cnt = np.unique(allc, return_counts=True)
ccount = cnt[np.searchsorted(u, c_item)]
relpos = pos_in / np.maximum(nc - 1, 1)


def desc(m):
    return {
        "n": int(m.sum()),
        "cold": round(float(cold[m].mean()), 3),
        "seen_in_any_history": round(float(seen[m].mean()), 3),
        "in_own_history": round(float(inhist[m].mean()), 4),
        "future_flag": round(float(fh[m].mean()), 4),
        "f5_bucket_not_none": round(float((bE[m] < 15).mean()), 3),
        "model_covered": round(float(hv[m].mean()), 3),
        "adj>0.2": round(float((a4[m] > 0.2).mean()), 3),
        "adj<-0.2": round(float((a4[m] < -0.2).mean()), 3),
        "ncand_median": int(np.median(nc[m])),
        "ncand>200": round(float((nc[m] > 200).mean()), 3),
        "ncand<=20": round(float((nc[m] <= 20).mean()), 3),
        "nhist_median": int(np.median(nh[m])),
        "cand_count_median": int(np.median(ccount[m])),
        "cand_count<=2": round(float((ccount[m] <= 2).mean()), 3),
        "relpos_in_file_mean": round(float(relpos[m].mean()), 3),
    }


OUT["invisible"] = desc(inv)
OUT["visible"] = desc(vis)
OUT["all_rows"] = desc(np.ones(len(y), bool))
OUT["negatives"] = desc(~P)
for k in ["invisible", "visible", "all_rows", "negatives"]:
    log(k, json.dumps(OUT[k]))
# within feeds: share of invisible positives by n_cand and cold
for nm, m in {
    "<=20": nc <= 20,
    "21-67": (nc > 20) & (nc <= 67),
    "68-200": (nc > 67) & (nc <= 200),
    ">200": nc > 200,
}.items():
    OUT[f"inv_share|ncand {nm}"] = round(float(inv[P & m].mean()), 3)
for nm, m in {"cold": cold, "warm": ~cold}.items():
    OUT[f"inv_share|{nm}"] = round(float(inv[P & m].mean()), 3)
for nm, m in {"seen": seen, "unseen": ~seen}.items():
    OUT[f"inv_share|{nm}"] = round(float(inv[P & m].mean()), 3)
for nm, m in {
    "count<=2": ccount <= 2,
    "3-10": (ccount > 2) & (ccount <= 10),
    ">10": ccount > 10,
}.items():
    OUT[f"inv_share|cand_count {nm}"] = round(float(inv[P & m].mean()), 3)
log(
    "share of invisible among positives by segment:",
    json.dumps({k: v for k, v in OUT.items() if k.startswith("inv_share")}),
)
# loss accounting: DCG lost by invisible positives in the final blend is not needed here; share of ideal DCG held by invisible positives (if they were at rank 1 each)
json.dump(OUT, open("research_fable/invisible.json", "w"), indent=1)
log("done")
