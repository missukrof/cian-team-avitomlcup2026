"""Probe: popularity calibration on top of the best ensemble (val). Buckets by (train candidates, other users' histories);
an additive score shift per bucket is fitted by coordinate search on one time half of val and reported on the other.
python pop_calib.py --runs ftval_t4c4_s1,seed102_lag/snapshots/c3,ftval_lagc2_s1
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
base, _ = combine(va, "val", [(x, 1.0) for x in args.runs.split(",")], True)
early = np.asarray(va.a["timestamp"]) < np.median(np.asarray(va.a["timestamp"]))
fid = np.repeat(np.arange(len(va)), va.n_cand)
bc = np.digitize(st[:, 0], [0.5, 5.5, 50.5])  # train candidates: 0 / 1-5 / 6-50 / >50
bh = np.digitize(st[:, 16], [0.5, 10.5])  # other users' histories: 0 / 1-10 / >10
bucket = bc * 3 + bh
NB = 12


def nd(s, feeds):
    return np.array(
        [
            ndcg_feed(
                s[va.c_off[i] : va.c_off[i + 1]], y[va.c_off[i] : va.c_off[i + 1]]
            )
            for i in feeds
        ]
    )


def fit(feeds_mask):
    feeds = np.flatnonzero(feeds_mask)
    w = np.zeros(NB)
    cur = nd(base, feeds).mean()
    for _ in range(2):
        for k in range(1, NB):
            best = (cur, w[k])
            for v in w[k] + np.array([-0.06, -0.03, -0.01, 0.01, 0.03, 0.06]):
                ww = w.copy()
                ww[k] = v
                m = nd(base + ww[bucket], feeds).mean()
                if m > best[0]:
                    best = (m, v)
            cur, w[k] = best
    return w


b0 = nd(base, range(len(va)))
w_e, w_l = fit(early), fit(~early)
s_cross = np.where(np.repeat(early, va.n_cand), base + w_l[bucket], base + w_e[bucket])
d = nd(s_cross, range(len(va))) - b0
print(
    json.dumps(
        {
            "base": round(float(b0.mean()), 5),
            "gain": round(float(d.mean()), 5),
            "se": round(float(d.std() / np.sqrt(len(d))), 5),
            "w_fit_early": [round(float(x), 3) for x in w_e],
            "w_fit_late": [round(float(x), 3) for x in w_l],
            "bucket_share": [round(float((bucket == k).mean()), 3) for k in range(NB)],
        },
        ensure_ascii=False,
    )
)
