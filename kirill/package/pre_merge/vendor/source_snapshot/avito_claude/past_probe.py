"""Probe: was the candidate already shown to the same user in an earlier feed (train/val pool), and with what label?
Flags per val candidate: pc_any (candidate in an earlier feed of the user), pc_pos (and contacted there), pc_neg (shown, not contacted);
contact rate per flag, share already in the current history, and gain over the ensemble (net + w * flag, cross halves).
python past_probe.py --runs ftval_mainc3_lr3_e1,ftval_mainc3_lr3_e1_s1,seed102_lag/snapshots/c3
"""

import argparse
import json
from collections import defaultdict

import numpy as np

from blend import combine
from train_nn import Split, ndcg_feed

PACK = "work/tmp/avito_claude/packed"


def col(split, k):
    return np.load(f"{PACK}/{split}/{k}.npy", mmap_mode="r")


ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
args = ap.parse_args()
va = Split("val")
vu = np.asarray(col("val", "user_id")).astype(np.int64)
vts = np.asarray(col("val", "timestamp")).astype(np.int64)
users = set(vu[vu != 0].tolist())
# earlier feeds of val users: (ts, split, feed index)
feeds = defaultdict(list)
for s in ["train", "val"]:
    u = np.asarray(col(s, "user_id")).astype(np.int64)
    t = np.asarray(col(s, "timestamp")).astype(np.int64)
    idx = np.flatnonzero(np.isin(u, list(users)))
    for i in idx:
        feeds[int(u[i])].append((int(t[i]), s, int(i)))
off = {
    s: np.r_[0, np.cumsum(np.asarray(col(s, "n_cand"), np.int64))]
    for s in ["train", "val"]
}
hoff = np.r_[0, np.cumsum(np.asarray(col("val", "n_hist"), np.int64))]
items = {s: np.asarray(col(s, "c_item")) for s in ["train", "val"]}
ys = {s: np.asarray(col(s, "c_y")) for s in ["train", "val"]}
hit = np.asarray(col("val", "h_item"))
n = int(va.c_off[-1])
pc_pos, pc_neg, in_hist = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
n_with = 0
for f in range(len(va)):
    u = int(vu[f])
    a, b = int(va.c_off[f]), int(va.c_off[f + 1])
    c = items["val"][a:b]
    in_hist[a:b] = np.isin(c, hit[hoff[f] : hoff[f + 1]])
    if u == 0:
        continue
    prev = [(s, i) for t, s, i in feeds[u] if t < vts[f]]
    if not prev:
        continue
    n_with += 1
    pos, neg = set(), set()
    for s, i in prev:
        it, yy = items[s][off[s][i] : off[s][i + 1]], ys[s][off[s][i] : off[s][i + 1]]
        pos.update(it[yy > 0].tolist())
        neg.update(it[yy == 0].tolist())
    pc_pos[a:b] = np.fromiter((x in pos for x in c), bool, len(c))
    pc_neg[a:b] = np.fromiter((x in neg for x in c), bool, len(c)) & ~pc_pos[a:b]
y = np.asarray(va.a["c_y"]).astype(np.float64)
rep = {
    "val_feeds": len(va),
    "feeds_with_earlier": n_with,
    "base_rate": round(float(y.mean()), 4),
}
for k, m in {
    "pc_pos": pc_pos,
    "pc_neg": pc_neg,
    "in_hist": in_hist,
    "pc_neg_not_hist": pc_neg & ~in_hist,
}.items():
    rep[k] = {
        "rows": int(m.sum()),
        "rate": round(float(y[m].mean()), 4) if m.any() else None,
        "share_in_hist": round(float(in_hist[m].mean()), 3) if m.any() else None,
    }
print(json.dumps(rep, indent=1), flush=True)

base, _ = combine(va, "val", [(r, 1.0) for r in args.runs.split(",")], True)
early = vts < np.median(vts)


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
for k, x in {"pc_pos": pc_pos, "pc_neg": pc_neg}.items():
    grid = {w: nd(base + w * x) for w in [-1.0, -0.3, -0.1, -0.03, 0.03, 0.1, 0.3, 1.0]}
    be = max(grid, key=lambda w: grid[w][early].mean())
    bl = max(grid, key=lambda w: grid[w][~early].mean())
    d = np.where(early, grid[bl], grid[be]) - b0
    print(
        json.dumps(
            {
                "flag": k,
                "w_early": be,
                "w_late": bl,
                "gain": round(float(d.mean()), 5),
                "se": round(float(d.std() / np.sqrt(len(d))), 5),
                "by_w": {
                    w: round(float(g.mean() - b0.mean()), 5) for w, g in grid.items()
                },
            }
        ),
        flush=True,
    )
