"""Val item statistics as if train ended N days earlier -> PACK/val/c_stats_aged<N>.npy.
Columns 0 (train candidate feeds) and 3-5 (train labels) are recomputed from train feeds older than max(train time) - N days;
the other columns are copied from c_stats.npy. This gives val the train-to-target gap of test (val 2-5 days, test 6-10).
python aged_stats.py --days 4
"""

import argparse
import json

import numpy as np

from stats import PACK, load

ap = argparse.ArgumentParser()
ap.add_argument("--days", type=float, required=True)
args = ap.parse_args()
tr, va = load("train"), load("val")
ts = np.repeat(np.asarray(tr["timestamp"]).astype(np.int64), np.asarray(tr["n_cand"]))
keep = ts <= ts.max() - args.days * 86400
it = np.asarray(tr["c_item"]).astype(np.int64)
y = np.asarray(tr["c_y"]).astype(np.float64)
pc = np.minimum(np.asarray(tr["c_pos"]).astype(np.int64), 1023)
rate = np.bincount(pc, weights=y, minlength=1024) / np.maximum(
    np.bincount(pc, minlength=1024), 1
)
exam = rate / rate[0]
for p in range(51, 1024):
    exam[p] = min(exam[p], exam[p - 1]) if exam[p] > 0 else exam[p - 1]
e = exam[pc]
prior_rate = y.sum() / e.sum()
it, y, e, ts_feed = (
    it[keep],
    y[keep],
    e[keep],
    np.asarray(tr["timestamp"]).astype(np.int64),
)
u, inv, cnt = np.unique(it, return_inverse=True, return_counts=True)
P, E = np.bincount(inv, weights=y), np.bincount(inv, weights=e)
vi = np.asarray(va["c_item"]).astype(np.int64)
idx = np.minimum(np.searchsorted(u, vi), len(u) - 1)
hit = u[idx] == vi
out = np.load(f"{PACK}/val/c_stats.npy").copy()
out[:, 0] = np.where(hit, cnt[idx], 0)
out[:, 3] = np.where(hit, P[idx], 0.0)
out[:, 4] = np.where(hit, E[idx], 0.0)
out[:, 5] = (out[:, 3] + 2.0 * prior_rate) / (out[:, 4] + 2.0) / prior_rate
name = f"c_stats_aged{args.days:g}.npy"
np.save(f"{PACK}/val/{name}", out.astype(np.float32))
te = np.load(f"{PACK}/test/c_stats.npy", mmap_mode="r")
print(
    json.dumps(
        {
            "file": name,
            "train_rows_kept": round(float(keep.mean()), 3),
            "train_end": int(ts_feed.max()),
            "cut": int(ts.max() - args.days * 86400),
            "cold_val_aged": round(float((out[:, 0] == 0).mean()), 3),
            "cold_val": round(
                float(
                    (
                        np.load(f"{PACK}/val/c_stats.npy", mmap_mode="r")[:, 0] == 0
                    ).mean()
                ),
                3,
            ),
            "cold_test": round(float((np.asarray(te[:, 0]) == 0).mean()), 3),
        }
    )
)
