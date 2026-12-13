"""Probe: time-local item popularity on top of the best ensemble (val).

For a val candidate row (item i, feed time t), counts over val+test feeds (the target-period pool, as test would see it):
  cand_*   - feeds with i as a candidate and time in a window around t (own feed excluded)
  hist_*   - feed histories (other feeds) containing i, feed time in the window; event type split: any / h_et==et
Windows: (t-1d, t], (t, t+1d], (t-6h, t+6h], (t, t+3d]. Feature added as net + w * log1p(x), w tuned on one time half, reported on the other.
python time_probe.py --runs ftval_mainc3_lr3_e1,ftval_mainc3_lr3_e1_s1,seed102_lag/snapshots/c3
"""

import argparse
import json

import numpy as np

from blend import combine
from train_nn import Split, ndcg_feed

PACK = "work/tmp/avito_claude/packed"
SH = np.int64(32)


def col(split, k):
    return np.load(f"{PACK}/{split}/{k}.npy", mmap_mode="r")


def occ(splits, kind):
    """(item, time) of candidate (kind='c') or history (kind='h') occurrences, keyed item<<32 | time; sorted."""
    ks = []
    for s in splits:
        n = np.asarray(col(s, f"n_{'cand' if kind == 'c' else 'hist'}"))
        t = np.repeat(np.asarray(col(s, "timestamp")).astype(np.int64), n)
        it = np.asarray(col(s, f"{kind}_item")).astype(np.int64)
        ks.append((it << SH) | (t - T0))
    return np.sort(np.concatenate(ks))


def count(keys, item, lo, hi):
    """occurrences with time in (lo, hi]"""
    return (
        np.searchsorted(keys, (item << SH) | (hi - T0), side="right")
        - np.searchsorted(keys, (item << SH) | (lo - T0), side="right")
    ).astype(np.float32)


def main():
    global T0
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    args = ap.parse_args()
    T0 = int(np.asarray(col("val", "timestamp")).min()) - 30 * 86400
    va = Split("val")
    item = np.asarray(col("val", "c_item")).astype(np.int64)
    t = np.repeat(np.asarray(col("val", "timestamp")).astype(np.int64), va.n_cand)
    ck = occ(["val", "test"], "c")
    hk = occ(["val", "test"], "h")
    D, H = 86400, 3600
    W = {
        "past1d": (-D, 0),
        "fut1d": (0, D),
        "pm6h": (-6 * H, 6 * H),
        "fut3d": (0, 3 * D),
    }
    F = {}
    for w, (a, b) in W.items():
        c = count(ck, item, t + a, t + b)
        if a < 0 <= b:
            c = c - 1  # own feed
        F[f"cand_{w}"] = c
        F[f"hist_{w}"] = count(hk, item, t + a, t + b)
    F["cand_fut_ratio"] = (F["cand_fut1d"] + 1) / (F["cand_past1d"] + 1)
    F["hist_fut_ratio"] = (F["hist_fut1d"] + 1) / (F["hist_past1d"] + 1)
    for k, v in F.items():
        print(
            json.dumps(
                {
                    "feature": k,
                    "nonzero": round(float((v > 0).mean()), 3),
                    "mean": round(float(v.mean()), 2),
                }
            ),
            flush=True,
        )

    runs = [(x, 1.0) for x in args.runs.split(",")]
    base, _ = combine(va, "val", runs, True)
    y = np.asarray(va.a["c_y"]).astype(np.float64)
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
    for k, v in F.items():
        x = np.log(v) if k.endswith("ratio") else np.log1p(v)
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
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
