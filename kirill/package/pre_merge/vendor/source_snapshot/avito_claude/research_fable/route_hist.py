"""(1) honest subset selection: best equal-weight subset of groups chosen on one time half, scored on the other;
(2) routing by history length: weight of lag+main relative to the SSL lines per n_hist bucket, chosen on one half, scored on the other;
(3) V11 share by n_hist bucket on the V11 feeds. research_fable/route_hist.{log,json}. CPU, read-only."""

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
early = ts < np.median(ts)
halves = [("fit_early", early), ("fit_late", ~early)]
print("loaded", round(time.time() - t0), flush=True)
# (1) subsets
subs = {}
for k in range(1, 5):
    for sub in itertools.combinations(keys, k):
        subs[sub] = score({s: 1 for s in sub})
S1 = {}
for name, m in halves:
    bs = max(subs, key=lambda s: subs[s][m].mean())
    d = subs[bs] - nb
    S1[name] = {
        "subset": list(bs),
        "fit_gain": round(float(d[m].mean()), 5),
        "oos_gain": round(float(d[~m].mean()), 5),
        "oos_se": round(float(d[~m].std() / np.sqrt((~m).sum())), 5),
    }
pair = subs[("s103c4", "m17c3")] - nb
S1["pair_s103c4_m17c3"] = {
    "all": round(float(pair.mean()), 5),
    "early": round(float(pair[early].mean()), 5),
    "late": round(float(pair[~early].mean()), 5),
    "se": round(float(pair.std() / np.sqrt(nf)), 5),
}
out["subsets"] = S1
print("subsets", json.dumps(S1), round(time.time() - t0), flush=True)
# (2) routing by history length: s = (1-a) * ssl_mix + a * lm_mix, a per bucket
ssl = (2 * R["n3c2"] + 2 * R["s103c3"] + 2 * R["s103c4"] + 4 * R["m17c3"]) / 10
lm = (R["lag"] + R["main"]) / 2
nh = va.n_hist
buckets = {
    "0-20": nh <= 20,
    "21-100": (nh > 20) & (nh <= 100),
    "101-255": (nh > 100) & (nh < 256),
    "256": nh >= 256,
}
AS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7]
ar = np.repeat(np.zeros(nf), va.n_cand)
cache = {
    a: ndcg((1 - a) * ssl + a * lm + corr) for a in AS
}  # global a (a = 2/7 ~ 0.286 is the current best)
out["global_a"] = {str(a): round(float(cache[a].mean()), 5) for a in AS}
R2 = {}
for name, m in halves:
    chosen = {}
    nd = np.zeros(nf)
    for b, bm in buckets.items():
        a = max(AS, key=lambda a: cache[a][m & bm].mean())
        chosen[b] = a
        nd[bm] = cache[a][bm]
    d = nd - nb
    R2[name] = {
        "a_per_bucket": chosen,
        "fit_gain": round(float(d[m].mean()), 5),
        "oos_gain": round(float(d[~m].mean()), 5),
        "oos_se": round(float(d[~m].std() / np.sqrt((~m).sum())), 5),
    }
R2["bucket_table"] = {
    b: {str(a): round(float(cache[a][bm].mean()), 5) for a in AS}
    for b, bm in buckets.items()
}
R2["bucket_feeds"] = {b: int(bm.sum()) for b, bm in buckets.items()}
out["route_hist"] = R2
print("route", json.dumps(R2), round(time.time() - t0), flush=True)
# same routing by cold share
cold = np.load("research_fable/_cold_val.npy")
cs = np.bincount(fidr, weights=cold, minlength=nf) / va.n_cand
cb = {
    "<0.2": cs < 0.2,
    "0.2-0.35": (cs >= 0.2) & (cs < 0.35),
    "0.35-0.5": (cs >= 0.35) & (cs < 0.5),
    ">=0.5": cs >= 0.5,
}
R3 = {}
for name, m in halves:
    chosen = {}
    nd = np.zeros(nf)
    for b, bm in cb.items():
        a = max(AS, key=lambda a: cache[a][m & bm].mean())
        chosen[b] = a
        nd[bm] = cache[a][bm]
    d = nd - nb
    R3[name] = {
        "a_per_bucket": chosen,
        "fit_gain": round(float(d[m].mean()), 5),
        "oos_gain": round(float(d[~m].mean()), 5),
        "oos_se": round(float(d[~m].std() / np.sqrt((~m).sum())), 5),
    }
out["route_cold"] = R3
print("route_cold", json.dumps(R3), flush=True)
# (3) V11 share by hist bucket
fid = np.asarray(va.a["feed_id"]).astype(np.int64)
k_own = np.repeat(fid, va.n_cand) << 32 | np.asarray(va.a["c_item"]).astype(np.int64)
vr = np.zeros(len(k_own))
fold = np.full(nf, -1)
for j, path in enumerate(sorted(glob.glob("ext/v11_val/*.parquet"))):
    t = pq.read_table(path)
    k = t["feed_id"].to_numpy().astype(np.int64) << 32 | t["item_id"].to_numpy().astype(
        np.int64
    )
    o = np.argsort(k)
    idx = np.minimum(np.searchsorted(k[o], k_own), len(k) - 1)
    hit = k[o][idx] == k_own
    v11 = np.where(hit, t["score"].to_numpy().astype(np.float64)[o][idx], np.nan)
    full = np.bincount(fidr, weights=hit, minlength=nf) == va.n_cand
    for i in np.where(full & (fold < 0))[0]:
        a_, b_ = va.c_off[i], va.c_off[i + 1]
        x = v11[a_:b_]
        fold[i] = j
        vr[a_:b_] = np.argsort(np.argsort(x)) / max(b_ - a_ - 1, 1) + 1e-6 * (
            x - x.mean()
        ) / (x.std() + 1e-9)
sel = fold >= 0
nets = sum(R[k] * x for k, x in best.items()) / 14
V = {}
for v in [0.0, 0.1, 0.2]:
    nd = ndcg((1 - v) * nets + v * vr + corr)
    V[str(v)] = {b: round(float(nd[sel & bm].mean()), 5) for b, bm in buckets.items()}
    V[str(v)]["cold>=0.35"] = round(float(nd[sel & (cs >= 0.35)].mean()), 5)
    V[str(v)]["cold<0.35"] = round(float(nd[sel & (cs < 0.35)].mean()), 5)
out["v11_by_bucket"] = V
print("v11", json.dumps(V), flush=True)
json.dump(out, open("research_fable/route_hist.json", "w"), indent=1)
print("DONE", round(time.time() - t0), flush=True)
