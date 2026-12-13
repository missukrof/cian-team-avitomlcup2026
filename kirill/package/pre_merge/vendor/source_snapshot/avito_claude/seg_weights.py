"""Probe: ensemble weight of the second net depending on a feed segment (history length, feed size, uid0).
Weight per segment tuned on one time half of val, reported on the other; compared with one global weight.
python seg_weights.py --a ftval_mainc3_lr3_e1,ftval_mainc3_lr3_e1_s1 --b seed102_lag/snapshots/c3
"""

import argparse
import json

import numpy as np

from blend import feed_rank, future_flags
from train_nn import RUNS, Split, ndcg_feed

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True)
args = ap.parse_args()
va = Split("val")
ra = np.mean(
    [
        feed_rank(va, np.load(f"{RUNS}/{r}/val_scores.npy").astype(np.float64))
        for r in args.a.split(",")
    ],
    0,
)
rb = np.mean(
    [
        feed_rank(va, np.load(f"{RUNS}/{r}/val_scores.npy").astype(np.float64))
        for r in args.b.split(",")
    ],
    0,
)
fh, fc, _ = future_flags(va)
corr = 10.0 * fh - 0.5 * fc
y = np.asarray(va.a["c_y"]).astype(np.float64)
early = np.asarray(va.a["timestamp"]) < np.median(np.asarray(va.a["timestamp"]))
W = np.linspace(0, 1, 11)
nd = np.zeros((len(W), len(va)))
for j, w in enumerate(W):
    s = (1 - w) * ra + w * rb + corr
    nd[j] = [
        ndcg_feed(s[va.c_off[i] : va.c_off[i + 1]], y[va.c_off[i] : va.c_off[i + 1]])
        for i in range(len(va))
    ]


def cross(seg):
    out = np.zeros(len(va))
    for g in np.unique(seg):
        for fit, ev in ((early, ~early), (~early, early)):
            m_fit, m_ev = (seg == g) & fit, (seg == g) & ev
            j = int(np.argmax(nd[:, m_fit].mean(1))) if m_fit.any() else 5
            out[m_ev] = nd[j, m_ev]
    return out


glob = cross(np.zeros(len(va), int))
res = {
    "w_curve": [round(float(x), 5) for x in nd.mean(1)],
    "global_cross": round(float(glob.mean()), 5),
}
nh, ncand = va.n_hist, va.n_cand
uid0 = np.asarray(va.a["user_id"]) == 0
segs = {
    "hist": np.digitize(nh, [50, 150, 230]),
    "cand": np.digitize(ncand, [30, 60, 120]),
    "uid0": uid0.astype(int),
    "hist_x_cand": np.digitize(nh, [100, 230]) * 3 + np.digitize(ncand, [40, 100]),
}
for k, seg in segs.items():
    s = cross(seg)
    d = s - glob
    best = {
        int(g): float(W[int(np.argmax(nd[:, seg == g].mean(1)))])
        for g in np.unique(seg)
    }
    res[k] = {
        "cross": round(float(s.mean()), 5),
        "gain": round(float(d.mean()), 5),
        "se": round(float(d.std() / np.sqrt(len(d))), 5),
        "best_w_all": best,
    }
print(json.dumps(res, ensure_ascii=False, indent=1))
