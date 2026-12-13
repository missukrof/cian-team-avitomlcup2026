"""Probe: item age = feed time minus the first time the item was a candidate anywhere (train, val, test feeds).
Prints the share of items never shown in train by val time quartile and test time deciles (how far the cold share grows),
contact-rate lift by age bucket in val, and the cross-half gain of adding w * z(feature) to the best ensemble.
python age_probe.py --runs ftval_t4c4_s1,seed102_lag/snapshots/c3,ftval_lagc2_s1
"""

import argparse
import json

import numpy as np
import pandas as pd

from blend import combine
from train_nn import Split, ndcg_feed

PACK = "work/tmp/avito_claude/packed"


def col(split, k):
    return np.load(f"{PACK}/{split}/{k}.npy", mmap_mode="r")


def rows_ts(split):
    return np.repeat(
        np.asarray(col(split, "timestamp")).astype(np.int64),
        np.asarray(col(split, "n_cand")),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    args = ap.parse_args()
    first = None
    for s in ["train", "val", "test"]:
        g = (
            pd.DataFrame(
                {"i": np.asarray(col(s, "c_item")).astype(np.int64), "t": rows_ts(s)}
            )
            .groupby("i")["t"]
            .min()
        )
        first = g if first is None else pd.concat([first, g]).groupby(level=0).min()
        print(json.dumps({"split": s, "items": int(len(first))}), flush=True)
    tr_first = (
        pd.DataFrame(
            {
                "i": np.asarray(col("train", "c_item")).astype(np.int64),
                "t": rows_ts("train"),
            }
        )
        .groupby("i")["t"]
        .min()
    )

    for s in ["val", "test"]:
        it = np.asarray(col(s, "c_item")).astype(np.int64)
        t = rows_ts(s)
        cold = ~np.isin(it, tr_first.index.to_numpy())
        qs = np.quantile(t, np.linspace(0, 1, 11 if s == "test" else 5))
        b = np.clip(np.searchsorted(qs, t, side="right") - 1, 0, len(qs) - 2)
        print(
            json.dumps(
                {
                    "split": s,
                    "cold_share_by_time": [
                        round(float(cold[b == k].mean()), 3) for k in range(len(qs) - 1)
                    ],
                    "day0": str(pd.to_datetime(qs[0], unit="s")),
                    "day_end": str(pd.to_datetime(qs[-1], unit="s")),
                }
            ),
            flush=True,
        )

    va = Split("val")
    it = np.asarray(col("val", "c_item")).astype(np.int64)
    t = rows_ts("val")
    age = (t - first.reindex(it).to_numpy()) / 86400.0
    y = np.asarray(va.a["c_y"]).astype(np.float64)
    edges = [0, 0.04, 0.5, 1, 2, 4, 8, 16, 1e9]
    b = np.digitize(age, edges[1:-1])
    print(
        json.dumps(
            {
                "age_days_lift": {
                    f"{edges[k]}-{edges[k + 1]}": [
                        round(float((b == k).mean()), 4),
                        round(float(y[b == k].mean() / y.mean()), 3),
                    ]
                    for k in range(len(edges) - 1)
                }
            }
        ),
        flush=True,
    )

    base, _ = combine(va, "val", [(x, 1.0) for x in args.runs.split(",")], True)
    early = np.asarray(va.a["timestamp"]) < np.median(np.asarray(va.a["timestamp"]))

    def nd(s):
        return np.array(
            [
                ndcg_feed(
                    s[va.c_off[i] : va.c_off[i + 1]], y[va.c_off[i] : va.c_off[i + 1]]
                )
                for i in range(len(va))
            ]
        )

    b0 = nd(base)
    print(json.dumps({"base": round(float(b0.mean()), 5)}), flush=True)
    F = {
        "log_age": np.log1p(age),
        "age_lt_12h": (age < 0.5).astype(float),
        "age_lt_2d": (age < 2).astype(float),
    }
    for k, x in F.items():
        x = (x - x.mean()) / (x.std() + 1e-9)
        grid = {w: nd(base + w * x) for w in [-0.03, -0.01, -0.003, 0.003, 0.01, 0.03]}
        be = max(grid, key=lambda w: grid[w][early].mean())
        bl = max(grid, key=lambda w: grid[w][~early].mean())
        d = np.where(early, grid[bl], grid[be]) - b0
        print(
            json.dumps(
                {
                    "feature": k,
                    "w_early": be,
                    "w_late": bl,
                    "gain": round(float(d.mean()), 5),
                    "se": round(float(d.std() / np.sqrt(len(d))), 5),
                    "by_w": {
                        w: round(float(v.mean() - b0.mean()), 5)
                        for w, v in grid.items()
                    },
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
