"""Audit of submitted blends: per-feed val NDCG (later-feed correction as in blend.py) for every submission with a known public,
plus V11-feed NDCG at the submission's own V11 share. Writes research_fable/sub_audit.npz and sub_audit.json. CPU only, read-only."""

import glob, json, os, sys, time

os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import numpy as np
import pyarrow.parquet as pq
from blend import RUNS, feed_rank, future_flags
from train_nn import Split, ndcg_feed

OUT = "research_fable"
PUB = {  # public NDCG (journal zhurnal.md)
    "night_s12000_nn": 0.37493,
    "night_s12000_nn05_v11_05": 0.37643,
    "night_dcn_mlm_c1_nn05_v11_05": 0.37762,
    "recent_old_nn05_v11_05": 0.37848,
    "ens3_c2_lag_s102c1_nn05_v11_05": 0.37945,
    "t4_ftc4x2_s102c3_nn075_v11_025": 0.3837647269,
    "l4_lagc2x2_c4x2_s102c3_nn075_v11_025_r": 0.383926,
    "l4_lagc2x2_c4x2_s102c3_ao2_nn075_v11_025": 0.3838923965,
    "h100_sslc2lo_rep_v11p10": 0.3858577701,
    "h100_sslc2c3lo_rep_v11p10": 0.3861164808,
    "h100_n3ac2_c3lo_v11p10": 0.3866200578,
    "l4_m17c3x2_best_v11p10": 0.3880279662,
}
EXTRA = [
    "h100_n3ac2_c3c4_v11p10",
    "l4_n3ac2c3x2_v11p10",
    "l4_n3ac3x2_s103c3c4_v11p10",
]  # built, not submitted
t0 = time.time()
va = Split("val")
nf = len(va)
y = np.asarray(va.a["c_y"]).astype(np.float64)
ts = np.asarray(va.a["timestamp"])
fh, fc, _ = future_flags(va)
corr = 10.0 * fh - 0.5 * fc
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
    for i in range(nf):
        a, b = va.c_off[i], va.c_off[i + 1]
        if fold[i] < 0 and hit[a:b].all():
            fold[i] = j
            x = v11[a:b]
            vr[a:b] = np.argsort(np.argsort(x)) / max(b - a - 1, 1) + 1e-6 * (
                x - x.mean()
            ) / (x.std() + 1e-9)
sel = fold >= 0
print("v11 feeds", sel.sum(), round(time.time() - t0), flush=True)
cache = {}


def fr(name):
    if name not in cache:
        cache[name] = feed_rank(
            va, np.load(f"{RUNS}/{name}/val_scores.npy").astype(np.float64)
        )
    return cache[name]


def nd_of(s, mask=None):
    return np.array(
        [
            ndcg_feed(
                s[va.c_off[i] : va.c_off[i + 1]], y[va.c_off[i] : va.c_off[i + 1]]
            )
            if (mask is None or mask[i])
            else np.nan
            for i in range(nf)
        ]
    )


res, arrs = {}, {}
for name in list(PUB) + EXTRA:
    d = json.load(open(f"submissions/{name}.json"))
    runs = [(r, float(w)) for r, w in d["runs"]]
    wsum = sum(w for _, w in runs)
    ex = d.get("extra") or ""
    wv = float(ex.rsplit(":", 1)[1]) if ex else 0.0
    share = wv / (wsum + wv)
    nets = sum(fr(r) * w for r, w in runs) / wsum
    nd = nd_of(nets + corr)
    ndv = nd_of((1 - share) * nets + share * vr + corr, sel) if share > 0 else nd.copy()
    ndv10 = nd_of(0.9 * nets + 0.1 * vr + corr, sel)
    nd0 = nd_of(nets + corr, sel)
    arrs[name] = nd
    arrs[name + "|v11own"] = ndv
    arrs[name + "|v11_01"] = ndv10
    res[name] = {
        "public": PUB.get(name),
        "v11_share": round(share, 4),
        "n_runs": len(runs),
        "val_all": float(nd.mean()),
        "v11feeds_nets": float(np.nanmean(nd0)),
        "v11feeds_own": float(np.nanmean(ndv)),
        "v11feeds_01": float(np.nanmean(ndv10)),
    }
    print(name, res[name], round(time.time() - t0), flush=True)
vo = nd_of(vr + corr, sel)
arrs["V11_only"] = vo
res["V11_only"] = {"public": 0.37257, "v11feeds_own": float(np.nanmean(vo))}
np.savez_compressed(
    f"{OUT}/sub_audit.npz", ts=ts, fold=fold, n_cand=va.n_cand, n_hist=va.n_hist, **arrs
)
json.dump(res, open(f"{OUT}/sub_audit.json", "w"), indent=1)
print("DONE", round(time.time() - t0), flush=True)
