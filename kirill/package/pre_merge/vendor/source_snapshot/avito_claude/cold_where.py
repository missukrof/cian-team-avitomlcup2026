"""Where the best ensemble loses on val: positives that are cold (not a train candidate) vs warm, brand-new (first seen in this feed)
vs older, by item stats; mean rank percentile of positives and NDCG of feeds whose positives are all cold / all warm / mixed.
python cold_where.py --runs ftval_t4c4_s1,seed102_lag/snapshots/c3,ftval_lagc2_s1
"""

import argparse
import json

import numpy as np

from blend import combine
from train_nn import Split, ndcg_feed

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
args = ap.parse_args()
va = Split("val", stats=True)
st = np.asarray(va.st).astype(np.float64)
y = np.asarray(va.a["c_y"]).astype(np.float64)
s, _ = combine(va, "val", [(x, 1.0) for x in args.runs.split(",")], True)
nf = len(va)
fid = np.repeat(np.arange(nf), va.n_cand)
r = np.empty(len(s))
for i in range(nf):
    a, b = va.c_off[i], va.c_off[i + 1]
    r[a:b] = s[a:b].argsort(kind="stable").argsort() / max(b - a - 1, 1)
cold = st[:, 0] == 0
nohist = st[:, 16] == 0
pos = y > 0
out = {
    "pos_rank": {
        "cold": round(float(r[pos & cold].mean()), 4),
        "warm": round(float(r[pos & ~cold].mean()), 4),
        "cold_nohist": round(float(r[pos & cold & nohist].mean()), 4),
        "cold_hist": round(float(r[pos & cold & ~nohist].mean()), 4),
        "warm_nohist": round(float(r[pos & ~cold & nohist].mean()), 4),
    },
    "neg_rank": {
        "cold": round(float(r[~pos & cold].mean()), 4),
        "warm": round(float(r[~pos & ~cold].mean()), 4),
    },
    "share_pos_cold": round(float(cold[pos].mean()), 4),
    "share_rows_cold": round(float(cold.mean()), 4),
    "share_pos_cold_nohist": round(float((cold & nohist)[pos].mean()), 4),
}
pc = np.bincount(fid, weights=(pos & cold).astype(float))
pw = np.bincount(fid, weights=(pos & ~cold).astype(float))
nd = np.array(
    [
        ndcg_feed(s[va.c_off[i] : va.c_off[i + 1]], y[va.c_off[i] : va.c_off[i + 1]])
        for i in range(nf)
    ]
)
grp = np.where(
    (pc > 0) & (pw == 0),
    "all_cold",
    np.where((pw > 0) & (pc == 0), "all_warm", "mixed"),
)
out["feeds"] = {
    g: [int((grp == g).sum()), round(float(nd[grp == g].mean()), 4)]
    for g in ["all_cold", "all_warm", "mixed"]
}


# AUC-like: within feeds, P(pos ranked above neg) for cold pos vs warm neg etc.
def pair(pm, nm):
    v = []
    for i in range(nf):
        a, b = va.c_off[i], va.c_off[i + 1]
        p, n = s[a:b][pm[a:b]], s[a:b][nm[a:b]]
        if len(p) and len(n):
            v.append((p[:, None] > n[None, :]).mean())
    return round(float(np.mean(v)), 4), len(v)


out["pairwise_auc"] = {
    "cold_pos>cold_neg": pair(pos & cold, ~pos & cold),
    "warm_pos>warm_neg": pair(pos & ~cold, ~pos & ~cold),
    "cold_pos>warm_neg": pair(pos & cold, ~pos & ~cold),
    "warm_pos>cold_neg": pair(pos & ~cold, ~pos & cold),
}
print(json.dumps(out, ensure_ascii=False))
