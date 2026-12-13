"""Blend weight of the lag line vs the old-stats line on val scored with normal and with aged (test-like) item statistics.
python aged_blend.py --a ft7_c4_normal_s0 --b ft7_lag_normal_s0
"""

import argparse
import json

import numpy as np

from blend import feed_rank
from train_nn import RUNS, Split, ndcg_feed

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True)
args = ap.parse_args()
va = Split("val")
y = np.asarray(va.a["c_y"]).astype(np.float64)
out = {}
for mode, suf in (("normal", ""), ("aged", "_c_stats_aged4")):
    ra = feed_rank(
        va, np.load(f"{RUNS}/{args.a}/val_scores{suf}.npy").astype(np.float64)
    )
    rb = feed_rank(
        va, np.load(f"{RUNS}/{args.b}/val_scores{suf}.npy").astype(np.float64)
    )
    out[mode] = {}
    for w in [0, 0.25, 0.5, 0.75, 1]:
        s = (1 - w) * ra + w * rb
        out[mode][w] = round(
            float(
                np.mean(
                    [
                        ndcg_feed(
                            s[va.c_off[i] : va.c_off[i + 1]],
                            y[va.c_off[i] : va.c_off[i + 1]],
                        )
                        for i in range(len(va))
                    ]
                )
            ),
            5,
        )
print(json.dumps(out))
