"""Probe: blend weights per candidate segment instead of one weight per net. Segments: train candidates 0 / >0 x other users'
histories 0 / >0 (4 segments). Within-feed ranks of every net are mixed with per-segment weights, plus the later-feed correction.
Weights are fitted by coordinate search on one time half of val and scored on the other (cross-fitted), against equal weights.
python seg_blend.py --runs ftval_t4c4_s0,ftval_t4c4_s1,ftval_lagc2_s0,ftval_lagc2_s1,seed102_lag/snapshots/c3
"""

import argparse
import json

import numpy as np

from blend import RUNS, feed_rank, future_flags
from train_nn import Split, ndcg_feed

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
args = ap.parse_args()
names = args.runs.split(",")
va = Split("val", stats=True)
st = np.asarray(va.st)
y = np.asarray(va.a["c_y"]).astype(np.float64)
R = np.stack(
    [
        feed_rank(va, np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64))
        for n in names
    ],
    1,
)
fh, fc, _ = future_flags(va)
corr = 10.0 * fh - 0.5 * fc
seg = (st[:, 0] > 0).astype(int) * 2 + (st[:, 16] > 0).astype(int)
NS, K = 4, len(names)
early = np.asarray(va.a["timestamp"]) < np.median(np.asarray(va.a["timestamp"]))


def score(W):
    return (R * W[seg]).sum(1) / W[seg].sum(1) + corr


def nd(s, feeds):
    return np.array(
        [
            ndcg_feed(
                s[va.c_off[i] : va.c_off[i + 1]], y[va.c_off[i] : va.c_off[i + 1]]
            )
            for i in feeds
        ]
    )


def fit(mask):
    feeds = np.flatnonzero(mask)
    W = np.ones((NS, K))
    cur = nd(score(W), feeds).mean()
    for _ in range(2):
        for g in range(NS):
            for k in range(K):
                best = (cur, W[g, k])
                for m in (0.0, 0.5, 2.0, 3.0):
                    WW = W.copy()
                    WW[g, k] = W[g, k] * m if m else 0.0
                    if WW[g].sum() == 0:
                        continue
                    v = nd(score(WW), feeds).mean()
                    if v > best[0] + 1e-6:
                        best = (v, WW[g, k])
                cur, W[g, k] = best
    return W


b0 = nd(score(np.ones((NS, K))), range(len(va)))
We, Wl = fit(early), fit(~early)
s_cross = np.where(np.repeat(early, va.n_cand), score(Wl), score(We))
d = nd(s_cross, range(len(va))) - b0
print(
    json.dumps(
        {
            "base_equal": round(float(b0.mean()), 6),
            "gain": round(float(d.mean()), 6),
            "se": round(float(d.std() / np.sqrt(len(d))), 6),
            "nets": names,
            "seg_share": [round(float((seg == g).mean()), 3) for g in range(NS)],
            "W_fit_early": We.round(2).tolist(),
            "W_fit_late": Wl.round(2).tolist(),
        },
        ensure_ascii=False,
    )
)
