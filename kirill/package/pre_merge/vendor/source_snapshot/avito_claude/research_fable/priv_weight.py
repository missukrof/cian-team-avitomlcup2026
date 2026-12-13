"""Val NDCG of candidate blends reweighted to look like the private part of test (last 70% of test feeds by time) and like public:
cells = cold share of the feed (4) x history length (4) x n_cand (3); weight = share of the cell in private (public) / share in val.
Blends: best, no-mask / listmle replacements and additions, all SSL lines no-mask, heavier pretrained lines, V11 share 0.1 on the V11 feeds.
research_fable/priv_weight.{log,json}. CPU, read-only."""

import glob, json, os, sys, time

os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import numpy as np
import pyarrow.parquet as pq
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
    "n3c3": grp(["ftval_n3ac3_lo_s0", "ftval_n3ac3_lo_s1"]),
    "m17c3": grp(["ftval_m17c3_lo_s0", "ftval_m17c3_lo_s1"]),
    "m17c3_nm": grp(["ftval_m17c3_nm_s0", "ftval_m17c3_nm_s1"]),
    "m17c3_mle": grp(["ftval_m17c3_mle_s0", "ftval_m17c3_mle_s1"]),
    "s103c3_nm": grp(["ftval_sslc3_nm_s0", "ftval_sslc3_nm_s1"]),
    "s103c4_nm": grp(["ftval_s103c4_nm_s0", "ftval_s103c4_nm_s1"]),
    "n3c2_nm": grp(["ftval_n3ac2_nm_s0", "ftval_n3ac2_nm_s1"]),
}


def blend(w):
    return sum(R[k] * x for k, x in w.items()) / sum(w.values()) + corr


# cells
cold_v = np.load(f"{RUNS}/_cold_val.npy").astype(float)
cs_v = np.bincount(fidr, weights=cold_v, minlength=nf) / va.n_cand
m = np.load("research_fable/test_meta.npz")
nc_t, ts_t, nh_t = m["n_cand"], m["ts"], m["n_hist"]
cold_t = np.load(f"{RUNS}/_cold_test.npy").astype(float)
fid_t = np.repeat(np.arange(len(nc_t)), nc_t)
cs_t = np.bincount(fid_t, weights=cold_t, minlength=len(nc_t)) / nc_t
order = np.argsort(ts_t, kind="stable")
pub = np.zeros(len(nc_t), bool)
pub[order[: int(round(0.3 * len(nc_t)))]] = True


def cell(cs, nh, nc):
    a = np.digitize(cs, [0.2, 0.35, 0.5])
    b = np.digitize(nh, [21, 101, 256])
    c = np.digitize(nc, [51, 101])
    return a * 12 + b * 3 + c


cv = cell(cs_v, va.n_hist, va.n_cand)
ct = cell(cs_t, nh_t, nc_t)
sv = np.bincount(cv, minlength=48) / nf


def weights(mask):
    st = np.bincount(ct[mask], minlength=48) / mask.sum()
    w = np.where(sv > 0, st / np.maximum(sv, 1e-9), 0.0)[cv]
    return w / w.mean()


w_priv, w_pub = weights(~pub), weights(pub)
out["cells"] = {
    "val_share": [round(float(x), 4) for x in sv],
    "private_share": [
        round(float(x), 4) for x in np.bincount(ct[~pub], minlength=48) / (~pub).sum()
    ],
    "public_share": [
        round(float(x), 4) for x in np.bincount(ct[pub], minlength=48) / pub.sum()
    ],
}
out["cold_share_mean"] = {
    "val": round(float(cs_v.mean()), 4),
    "public": round(float(cs_t[pub].mean()), 4),
    "private": round(float(cs_t[~pub].mean()), 4),
}
out["hist_mean"] = {
    "val": round(float(va.n_hist.mean()), 1),
    "public": round(float(nh_t[pub].mean()), 1),
    "private": round(float(nh_t[~pub].mean()), 1),
}
out["ncand_mean"] = {
    "val": round(float(va.n_cand.mean()), 1),
    "public": round(float(nc_t[pub].mean()), 1),
    "private": round(float(nc_t[~pub].mean()), 1),
}
out["w_priv_range"] = [round(float(w_priv.min()), 3), round(float(w_priv.max()), 3)]
log(
    "weights",
    out["cold_share_mean"],
    out["hist_mean"],
    out["ncand_mean"],
    out["w_priv_range"],
)
best = dict(lag=2, main=2, n3c2=2, s103c3=2, s103c4=2, m17c3=4)
nob = {k: v for k, v in best.items() if k != "m17c3"}
variants = {
    "best": best,
    "nm_for_m17": {**nob, "m17c3_nm": 4},
    "mle_for_m17": {**nob, "m17c3_mle": 4},
    "best+nm2": {**best, "m17c3_nm": 2},
    "best+mle2": {**best, "m17c3_mle": 2},
    "all_nm": dict(lag=2, main=2, n3c2_nm=2, s103c3_nm=2, s103c4_nm=2, m17c3_nm=4),
    "all_nm+lo": {**best, "n3c2_nm": 2, "s103c3_nm": 2, "s103c4_nm": 2, "m17c3_nm": 4},
    "m17x6": {**best, "m17c3": 6},
    "m17x6_nm2": {**best, "m17c3": 6, "m17c3_nm": 2},
    "lag_main_1": {**best, "lag": 1, "main": 1},
    "lag_main_0": {k: v for k, v in best.items() if k not in ("lag", "main")},
    "ssl_only_eq": dict(n3c2=2, n3c3=2, s103c3=2, s103c4=2, m17c3=2),
    "pretrained_heavy": dict(
        lag=1, main=1, n3c2=2, s103c3=1, s103c4=2, m17c3=6, m17c3_nm=2
    ),
}
nb = ndcg(blend(best))
early = ts < np.median(ts)
res = {}
for name, w in variants.items():
    n = ndcg(blend(w))
    d = n - nb
    res[name] = {
        "all": round(float(n.mean()), 5),
        "late": round(float(n[~early].mean()), 5),
        "priv_w": round(float(np.average(n, weights=w_priv)), 5),
        "pub_w": round(float(np.average(n, weights=w_pub)), 5),
        "d_all": round(float(d.mean()), 5),
        "d_priv_w": round(float(np.average(d, weights=w_priv)), 5),
        "d_priv_se": round(
            float(
                np.sqrt(
                    np.average((d - np.average(d, weights=w_priv)) ** 2, weights=w_priv)
                    / nf
                )
            ),
            5,
        ),
        "d_pub_w": round(float(np.average(d, weights=w_pub)), 5),
    }
    log(name, res[name])
out["variants"] = res
json.dump(
    out, open("research_fable/priv_weight.json", "w"), indent=1, ensure_ascii=False
)
log("done")
