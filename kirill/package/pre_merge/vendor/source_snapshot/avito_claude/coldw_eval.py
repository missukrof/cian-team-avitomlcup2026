"""Val reweighted to the test mix of feed cold share (cold = item never a train candidate nor in a train history).
Saves per-candidate cold flags (logs/../runs/_cold_{val,test}.npy) for reuse, prints the cold-share histograms, and for a set of
blends (with the later-feed correction) the plain and reweighted val NDCG, with the difference to the base blend. logs/coldw_eval.json"""

import json
import os
import sys
import time

import numpy as np

import blend as B
from train_nn import Split, ndcg_feed

t0 = time.time()
va, te = Split("val"), Split("test")
CV, CT = "runs/_cold_val.npy", "runs/_cold_test.npy"
if not (os.path.exists(CV) and os.path.exists(CT)):
    tr = Split("train")
    known = np.unique(
        np.concatenate(
            [
                np.unique(np.asarray(tr.a["c_item"])),
                np.unique(np.asarray(tr.a["h_item"])),
            ]
        )
    )
    np.save(CV, ~np.isin(np.asarray(va.a["c_item"]), known))
    np.save(CT, ~np.isin(np.asarray(te.a["c_item"]), known))
cv, ct = np.load(CV), np.load(CT)
print("cold flags", round(time.time() - t0), flush=True)
sv = np.add.reduceat(cv.astype(np.float64), va.c_off[:-1]) / np.maximum(va.n_cand, 1)
st = np.add.reduceat(ct.astype(np.float64), te.c_off[:-1]) / np.maximum(te.n_cand, 1)
edges = np.linspace(0, 1, 11)
hv = np.histogram(sv, edges)[0] / len(sv)
ht = np.histogram(st, edges)[0] / len(st)
bv = np.clip(np.digitize(sv, edges) - 1, 0, 9)
w = np.where(hv[bv] > 0, ht[bv] / np.maximum(hv[bv], 1e-12), 0)
w = w / w.mean()
ess = w.sum() ** 2 / (w**2).sum()
N = "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1"
C2, C3 = (
    "ftval_sslc2_lo_s0:1,ftval_sslc2_lo_s1:1",
    "ftval_sslc3_lo_s0:2,ftval_sslc3_lo_s1:2",
)
CFG = {
    "base": f"{N},seed102_lag/snapshots/c3:2",
    "lag_only": N,
    "best": f"{N},{C2},{C3}",
    "best_ssl_x2": f"{N},ftval_sslc2_lo_s0:2,ftval_sslc2_lo_s1:2,ftval_sslc3_lo_s0:4,ftval_sslc3_lo_s1:4",
    "best_ssl_x3": f"{N},ftval_sslc2_lo_s0:3,ftval_sslc2_lo_s1:3,ftval_sslc3_lo_s0:6,ftval_sslc3_lo_s1:6",
    "ssl_only": f"{C2},{C3}",
    "best_ssl_half": f"{N},ftval_sslc2_lo_s0:0.5,ftval_sslc2_lo_s1:0.5,ftval_sslc3_lo_s0:1,ftval_sslc3_lo_s1:1",
}
for a in sys.argv[1:]:
    k, v = a.split("=", 1)
    CFG[k] = v
y = np.asarray(va.a["c_y"]).astype(np.float64)
res = {
    "hist_val": hv.round(4).tolist(),
    "hist_test": ht.round(4).tolist(),
    "ess": round(float(ess)),
    "blends": {},
}
nd0 = None
for k, v in CFG.items():
    runs = [
        (x.split(":")[0], float(x.split(":")[1]) if ":" in x else 1.0)
        for x in v.split(",")
    ]
    s, _ = B.combine(va, "val", runs, True)
    nd = np.array(
        [
            ndcg_feed(
                s[va.c_off[i] : va.c_off[i + 1]], y[va.c_off[i] : va.c_off[i + 1]]
            )
            for i in range(len(va))
        ]
    )
    if nd0 is None:
        nd0 = nd
    d = nd - nd0
    dw = d * w
    res["blends"][k] = {
        "plain": round(nd.mean(), 5),
        "test_mix": round((nd * w).mean(), 5),
        "plain_minus_base": round(d.mean(), 5),
        "test_mix_minus_base": round(dw.mean(), 5),
        "se_test_mix": round(dw.std() / np.sqrt(ess), 5),
    }
    print(k, res["blends"][k], round(time.time() - t0), flush=True)
json.dump(res, open("logs/coldw_eval.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "blends"}))
