"""Blend weights of the SSL-era members, honest by time halves: weights chosen by coordinate descent on one half of val
(early/late by median time), scored on the other; current best (l4_m17c3x2_best) as reference. Plus V11 share on V11 feeds.
research_fable/blend_cv.log / blend_cv.json. CPU, read-only on runs."""

import glob, json, os, sys, time

os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import numpy as np
import pyarrow.parquet as pq
from blend import RUNS, feed_rank, future_flags
from train_nn import Split

t0 = time.time()
va = Split("val")
nf = len(va)
y = np.asarray(va.a["c_y"]).astype(np.float64)
ts = np.asarray(va.a["timestamp"]).astype(np.int64)
fh, fc, _ = future_flags(va)
corr = 10.0 * fh - 0.5 * fc
fidr = np.repeat(np.arange(nf), va.n_cand)
# vectorised NDCG (ties: negatives first, as ndcg_feed)
pos_in = np.arange(len(y)) - va.c_off[fidr]
disc = 1.0 / np.log2(pos_in + 2.0)
npos = np.bincount(fidr, weights=y, minlength=nf)
cd = np.cumsum(1.0 / np.log2(np.arange(2, va.n_cand.max() + 2)))
idcg = np.where(npos > 0, cd[np.maximum(npos.astype(int) - 1, 0)], 1.0)


def ndcg(s):
    o = np.lexsort((y, -s, fidr))
    dcg = np.bincount(fidr, weights=y[o] * disc, minlength=nf)
    return np.where(npos > 0, dcg / idcg, 1.0)


G = {
    "lag": ["ftval_lagc2_s0", "ftval_lagc2_s1"],
    "main": ["ftval_t4c4_s0", "ftval_t4c4_s1"],
    "s103c2": ["ftval_sslc2_lo_s0", "ftval_sslc2_lo_s1"],
    "s103c3": ["ftval_sslc3_lo_s0", "ftval_sslc3_lo_s1"],
    "s103c4": ["ftval_s103c4_lo_s0", "ftval_s103c4_lo_s1"],
    "n3c2": ["ftval_n3ac2_lo_s0", "ftval_n3ac2_lo_s1"],
    "n3c3": ["ftval_n3ac3_lo_s0", "ftval_n3ac3_lo_s1"],
    "m17c2": ["ftval_m17c2_lo_s0", "ftval_m17c2_lo_s1"],
    "m17c3": ["ftval_m17c3_lo_s0", "ftval_m17c3_lo_s1"],
    "raw_m17c3": ["seed117_pre1_nce3/snapshots/c3"],
    "raw_m17c2": ["seed117_pre1_nce3/snapshots/c2"],
    "raw_n3c3": ["seed108_ssl_nce3/snapshots/c3"],
    "raw_s103c4": ["seed103_ssl/snapshots/c4"],
    "s102c3": ["seed102_lag/snapshots/c3"],
    "ao": ["ftval_adapt6k_o_s0", "ftval_adapt6k_o_s1"],
}
R = {
    k: sum(
        feed_rank(va, np.load(f"{RUNS}/{r}/val_scores.npy").astype(np.float64))
        for r in v
    )
    / len(v)
    for k, v in G.items()
}
print("loaded", round(time.time() - t0), flush=True)
keys = list(G)


def score(w):
    s = sum(R[k] * w[k] for k in keys if w[k]) / sum(w.values())
    return ndcg(s + corr)


best = dict.fromkeys(keys, 0.0)
best.update(
    lag=2, main=2, n3c2=2, s103c3=2, s103c4=2, m17c3=4
)  # l4_m17c3x2_best (pairs of 1 = 2 per group)
early = ts < np.median(ts)
res = {"single": {}}
for k in keys:
    nd = R[k] + corr
    n = ndcg(nd)
    res["single"][k] = [float(n.mean()), float(n[~early].mean())]
    print(
        "single %-10s all %.5f late %.5f" % (k, n.mean(), n[~early].mean()), flush=True
    )
nb = score(best)
res["best"] = [float(nb.mean()), float(nb[early].mean()), float(nb[~early].mean())]
print("best all %.5f early %.5f late %.5f" % tuple(res["best"]), flush=True)
GRID = [0, 0.5, 1, 2, 3, 4, 6, 8]


def fit(mask, w0):
    w = dict(w0)
    cur = score(w)[mask].mean()
    for it in range(3):
        moved = False
        for k in keys:
            bestv, bestx = cur, w[k]
            for x in GRID:
                if x == w[k]:
                    continue
                w2 = dict(w)
                w2[k] = x
                if sum(w2.values()) == 0:
                    continue
                v = score(w2)[mask].mean()
                if v > bestv + 1e-6:
                    bestv, bestx = v, x
            if bestx != w[k]:
                w[k] = bestx
                cur = bestv
                moved = True
        if not moved:
            break
    return w, cur


out = {}
for name, fitm in [("fit_early", early), ("fit_late", ~early)]:
    w, v = fit(fitm, best)
    nd = score(w)
    d = nd - nb
    ev = ~fitm
    out[name] = {
        "w": {k: x for k, x in w.items() if x},
        "fit_gain": float((nd - nb)[fitm].mean()),
        "oos_gain": float(d[ev].mean()),
        "oos_se": float(d[ev].std() / np.sqrt(ev.sum())),
    }
    print(name, out[name], round(time.time() - t0), flush=True)
res["cv"] = out
# simple variants of best, all val / late half diff to best
V = {
    "best+m17c2": dict(best, m17c2=2),
    "best+m17c2x4": dict(best, m17c2=4),
    "best_m17c3x6": dict(best, m17c3=6),
    "best-lag-main": dict(best, lag=0, main=0),
    "best_lag_main_half": dict(best, lag=1, main=1),
    "best+raw_m17c3": dict(best, raw_m17c3=2),
    "best+n3c3": dict(best, n3c3=2),
    "best+n3c3+m17c2": dict(best, n3c3=2, m17c2=2),
    "ssl_only_eq": dict(
        dict.fromkeys(keys, 0.0), n3c2=2, n3c3=2, s103c3=2, s103c4=2, m17c2=2, m17c3=2
    ),
    "m17_n3_only": dict(dict.fromkeys(keys, 0.0), n3c3=2, m17c2=2, m17c3=2),
}
res["variants"] = {}
for k, w in V.items():
    nd = score(w)
    d = nd - nb
    res["variants"][k] = [
        float(nd.mean()),
        float(d.mean()),
        float(d[~early].mean()),
        float(d.std() / np.sqrt(nf)),
    ]
    print(
        "var %-20s all %.5f d %+.5f d_late %+.5f se %.5f" % (k, *res["variants"][k]),
        flush=True,
    )
json.dump(res, open("research_fable/blend_cv.json", "w"), indent=1)
print("DONE", round(time.time() - t0), flush=True)
