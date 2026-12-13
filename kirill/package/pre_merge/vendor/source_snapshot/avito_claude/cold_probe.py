"""Probe: does the ensemble mis-order items unseen in train against seen ones?

Groups of val candidates: seen = candidate in some train feed (c_stats col 0 > 0).
Prints contact rate per group, within-feed pairwise AUC for (pos group, neg group), and the cross-fitted gain of a bonus
b * unseen added to the ensemble ranks (b tuned on one half of val by time). Also the same for a slope on log train count.

python cold_probe.py --nets a/snapshots/c1,b/snapshots/c2
"""

import argparse
import json

import numpy as np

from blend import RUNS, evaluate, feed_rank, future_flags
from train_nn import Split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", required=True)
    ap.add_argument("--out", default="logs/cold_probe.json")
    args = ap.parse_args()
    va = Split("val", True)
    y = np.asarray(va.a["c_y"]).astype(bool)
    nets = args.nets.split(",")
    ens = sum(
        feed_rank(va, np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64))
        for n in nets
    ) / len(nets)
    fh, fc, _ = future_flags(va)
    s0 = ens + 10.0 * fh - 0.5 * fc
    _, nd = evaluate(va, s0)
    st = np.asarray(va.st)
    seen = st[:, 0] > 0
    trpos = st[:, 3] > 0
    res = {
        "rate": {
            "seen": float(y[seen].mean()),
            "unseen": float(y[~seen].mean()),
            "share_unseen": float((~seen).mean()),
            "pos_share_unseen": float(y[~seen].sum() / y.sum()),
            "seen_trpos": float(y[trpos].mean()),
            "seen_no_trpos": float(y[seen & ~trpos].mean()),
        }
    }
    # pairwise AUC within feeds by group
    cnt = {
        k: [0.0, 0.0] for k in ["ss", "su", "us", "uu"]
    }  # pos group + neg group: [correct, total]
    for i in range(len(va)):
        r = slice(va.c_off[i], va.c_off[i + 1])
        s, yy, g = s0[r], y[r], seen[r]
        for pg, pn in [(True, "s"), (False, "u")]:
            ps = s[yy & (g == pg)]
            if not len(ps):
                continue
            for ng, nn in [(True, "s"), (False, "u")]:
                ns = np.sort(s[~yy & (g == ng)])
                if not len(ns):
                    continue
                c = np.searchsorted(ns, ps, side="left") + 0.5 * (
                    np.searchsorted(ns, ps, side="right")
                    - np.searchsorted(ns, ps, side="left")
                )
                cnt[pn + nn][0] += c.sum()
                cnt[pn + nn][1] += len(ps) * len(ns)
    res["auc"] = {k: round(v[0] / v[1], 4) for k, v in cnt.items() if v[1]}
    print(json.dumps(res, indent=1), flush=True)
    vts = np.asarray(va.a["timestamp"])
    early = vts < np.median(vts)

    def cross(feat, grid):
        g = {b: evaluate(va, s0 + b * feat)[1] for b in grid}
        be = max(g, key=lambda b: g[b][early].mean())
        bl = max(g, key=lambda b: g[b][~early].mean())
        d = np.where(early, g[bl], g[be]) - nd
        return {
            "b_early": be,
            "b_late": bl,
            "gain": round(float(d.mean()), 5),
            "se": round(float(d.std() / np.sqrt(len(d))), 5),
            "by_b": {b: round(float((g[b] - nd).mean()), 5) for b in g},
        }

    res["bonus_unseen"] = cross(
        (~seen).astype(float), [-0.05, -0.02, 0.01, 0.02, 0.05, 0.1]
    )
    res["slope_logcount"] = cross(
        -np.log1p(st[:, 0]), [-0.01, -0.003, 0.003, 0.01, 0.03]
    )
    print(
        json.dumps({k: res[k] for k in ["bonus_unseen", "slope_logcount"]}, indent=1),
        flush=True,
    )
    json.dump(res, open(args.out, "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
