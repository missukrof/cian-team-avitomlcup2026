"""(A) contribution of lines to the best blend: greedy forward, leave-one-out, return from a k-th SSL line averaged over subsets;
(B) cold val/test candidates split by where else the item occurs (histories of val, of test, nowhere); (C) per-segment NDCG
difference m17c3 / n3c3 vs lag+main; (D) best by val day; (E) per-feed oracle over groups; (F) raw history length in one parquet part.
research_fable/lines_cold.{log,json}. CPU, read-only."""

import glob, itertools, json, os, sys, time

os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import numpy as np
import pyarrow.parquet as pq
from blend import RUNS, feed_rank, future_flags
from train_nn import Split

t0 = time.time()
out = {}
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


G = {
    "lag": ["ftval_lagc2_s0", "ftval_lagc2_s1"],
    "main": ["ftval_t4c4_s0", "ftval_t4c4_s1"],
    "s103c3": ["ftval_sslc3_lo_s0", "ftval_sslc3_lo_s1"],
    "s103c4": ["ftval_s103c4_lo_s0", "ftval_s103c4_lo_s1"],
    "n3c2": ["ftval_n3ac2_lo_s0", "ftval_n3ac2_lo_s1"],
    "n3c3": ["ftval_n3ac3_lo_s0", "ftval_n3ac3_lo_s1"],
    "m17c2": ["ftval_m17c2_lo_s0", "ftval_m17c2_lo_s1"],
    "m17c3": ["ftval_m17c3_lo_s0", "ftval_m17c3_lo_s1"],
}
R = {
    k: sum(
        feed_rank(va, np.load(f"{RUNS}/{r}/val_scores.npy").astype(np.float64))
        for r in v
    )
    / len(v)
    for k, v in G.items()
}
keys = list(G)


def score(w):
    return ndcg(sum(R[k] * x for k, x in w.items() if x) / sum(w.values()) + corr)


best = dict(lag=2, main=2, n3c2=2, s103c3=2, s103c4=2, m17c3=4)
nb = score(best)
print("loaded %d best %.5f" % (round(time.time() - t0), nb.mean()), flush=True)
# (A) lines
A = {}
w = {}
order = []
for step in range(len(keys)):
    cand = {k: score({**w, k: 2}).mean() for k in keys if k not in w}
    k = max(cand, key=cand.get)
    w[k] = 2
    order.append((k, round(cand[k], 5)))
A["greedy_equal"] = order
A["loo"] = {k: round(float((score({**best, k: 0}) - nb).mean()), 5) for k in best}
ssl = ["s103c3", "s103c4", "n3c2", "n3c3", "m17c2", "m17c3"]
byk = {}
for k in range(1, 7):
    vals = [
        score({"lag": 2, "main": 2, **{s: 2 for s in sub}}).mean()
        for sub in itertools.combinations(ssl, k)
    ]
    byk[k] = [round(float(np.mean(vals)), 5), round(float(np.max(vals)), 5)]
A["ssl_k_lines_mean_max"] = byk
# correlation of per-feed ndcg between groups
nds = {k: ndcg(R[k] + corr) for k in keys}
A["feed_ndcg_corr"] = {
    a: {b: round(float(np.corrcoef(nds[a], nds[b])[0, 1]), 3) for b in keys}
    for a in keys
}
# rank correlation of scores within feeds (candidate level), m17c3 vs others
A["rank_corr_to_m17c3"] = {
    k: round(float(np.corrcoef(R["m17c3"], R[k])[0, 1]), 4) for k in keys
}
out["A"] = A
print("A", json.dumps(A["loo"]), byk, round(time.time() - t0), flush=True)
# (E) oracle
M = np.stack([nds[k] for k in keys])
out["E_oracle"] = {
    "best_blend": round(float(nb.mean()), 5),
    "per_feed_best_group": round(float(M.max(0).mean()), 5),
    "per_feed_best_group_vs_blend": round(float(np.maximum(M.max(0), nb).mean()), 5),
}
# (D) by day / hour MSK
day = (ts + 3 * 3600) // 86400
hr = ((ts + 3 * 3600) % 86400) // 3600
out["D_by_day"] = {
    str(int(d)): [int((day == d).sum()), round(float(nb[day == d].mean()), 5)]
    for d in np.unique(day)
}
out["D_by_hour4"] = {
    str(int(h)): [
        int(((hr // 4) == h).sum()),
        round(float(nb[(hr // 4) == h].mean()), 5),
    ]
    for h in range(6)
}
# (C) segments: diff vs lag+main
base_lm = ndcg((R["lag"] + R["main"]) / 2 + corr)
cold = np.load("research_fable/_cold_val.npy")
cs = np.bincount(fidr, weights=cold, minlength=nf) / va.n_cand
segs = {
    "cold<0.2": cs < 0.2,
    "cold0.2-0.35": (cs >= 0.2) & (cs < 0.35),
    "cold0.35-0.5": (cs >= 0.35) & (cs < 0.5),
    "cold>=0.5": cs >= 0.5,
    "hist<=20": va.n_hist <= 20,
    "hist21-100": (va.n_hist > 20) & (va.n_hist <= 100),
    "hist101-255": (va.n_hist > 100) & (va.n_hist < 256),
    "hist>=256": va.n_hist >= 256,
    "ncand<=50": va.n_cand <= 50,
    "ncand51-100": (va.n_cand > 50) & (va.n_cand <= 100),
    "ncand>100": va.n_cand > 100,
}
C = {}
for name, g in [
    ("m17c3", nds["m17c3"]),
    ("n3c3", nds["n3c3"]),
    ("s103c4", nds["s103c4"]),
    ("best", nb),
]:
    C[name] = {
        s: [int(m.sum()), round(float((g - base_lm)[m].mean()), 5)]
        for s, m in segs.items()
    }
out["C_vs_lag_main"] = C
print("C", json.dumps(C["best"]), flush=True)
# (B) cold candidates by where the item occurs elsewhere
te = Split("test")
hv = np.unique(np.asarray(va.a["h_item"]))
ht = np.unique(np.asarray(te.a["h_item"]))
ci = np.asarray(va.a["c_item"])
cti = np.asarray(te.a["c_item"])
in_hv, in_ht = np.isin(ci, hv), np.isin(ci, ht)
# candidate of other val feeds
u, cnt = np.unique(ci, return_counts=True)
other_val = np.isin(ci, u[cnt > 1])
o = np.lexsort((y, -(sum(R[k] * x for k, x in best.items()) / 14 + corr), fidr))
pos = np.empty(len(y), np.int64)
pos[o] = np.arange(len(y)) - va.c_off[fidr[o]]
pct = pos / np.maximum(va.n_cand[fidr] - 1, 1)
B = {}
for name, m in [
    ("cold", cold),
    ("cold_in_val_hist", cold & in_hv),
    ("cold_in_test_hist", cold & in_ht),
    ("cold_in_other_val_feed", cold & other_val),
    ("cold_nowhere", cold & ~in_hv & ~in_ht & ~other_val),
    ("warm", ~cold),
    ("warm_in_val_hist", ~cold & in_hv),
]:
    p = (y > 0) & m
    B[name] = {
        "share_cand": round(float(m.mean()), 4),
        "pos_rate": round(float(y[m].mean()), 5),
        "pos_rank_pct": round(float(pct[p].mean()), 4),
        "all_rank_pct": round(float(pct[m].mean()), 4),
        "pos_top5": round(float((pos[p] < 5).mean()), 4),
    }
ct = np.load(f"{RUNS}/_cold_test.npy")
tpub = np.asarray(te.a["timestamp"]) <= np.quantile(np.asarray(te.a["timestamp"]), 0.3)
tpubr = np.repeat(tpub, te.n_cand)
cti_in_ht = np.isin(cti, ht)
cti_in_hv = np.isin(cti, hv)
ut, cntt = np.unique(cti, return_counts=True)
other_t = np.isin(cti, ut[cntt > 1])
B["test"] = {
    "cold": round(float(ct.mean()), 4),
    "cold_public": round(float(ct[tpubr].mean()), 4),
    "cold_private": round(float(ct[~tpubr].mean()), 4),
    "cold_in_test_hist": round(float((ct & cti_in_ht).mean()), 4),
    "cold_in_val_hist": round(float((ct & cti_in_hv).mean()), 4),
    "cold_in_other_test_feed": round(float((ct & other_t).mean()), 4),
    "cold_nowhere": round(float((ct & ~cti_in_ht & ~cti_in_hv & ~other_t).mean()), 4),
    "cold_nowhere_public": round(
        float((ct & ~cti_in_ht & ~cti_in_hv & ~other_t)[tpubr].mean()), 4
    ),
    "cold_nowhere_private": round(
        float((ct & ~cti_in_ht & ~cti_in_hv & ~other_t)[~tpubr].mean()), 4
    ),
}
out["B_cold_where"] = B
print("B", json.dumps(B), round(time.time() - t0), flush=True)
# (F) raw history length in one val part
try:
    f = sorted(
        glob.glob(
            "work/avito_jupyter_bundle/work/data/competition/val/impressions/part-*.parquet"
        )
    )[0]
    t = pq.read_table(f)
    cols = t.column_names
    hcol = [c for c in cols if "hist" in c.lower()]
    F = {"columns": cols, "rows": t.num_rows}
    for c in hcol[:3]:
        col = t[c].combine_chunks()
        try:
            ln = np.diff(col.offsets.to_numpy())
            F[c + "_len_q"] = [int(x) for x in np.quantile(ln, [0.5, 0.9, 0.99, 1.0])]
        except Exception as e:
            F[c] = str(type(col))
    out["F_raw"] = F
except Exception as e:
    out["F_raw"] = str(e)
print("F", json.dumps(out["F_raw"])[:800], flush=True)
json.dump(out, open("research_fable/lines_cold.json", "w"), indent=1)
print("DONE", round(time.time() - t0), flush=True)
