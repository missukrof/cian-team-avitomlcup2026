"""Which part of V11 complements our nets: its NN, the LightGBM teacher T (train-only, so out-of-sample on every early val feed),
R, or the sum. Rank-blend each part into the base blend with share v, on the V11 fold feeds and (T only) on all early val feeds.
python v11_parts.py
"""

import os
import glob

import numpy as np
import pyarrow.parquet as pq

from blend import RUNS, feed_rank, future_flags
from train_nn import Split, ndcg_feed

B = os.path.join(os.environ.get("SHARED_ROOT", "../../.."), "kirill/avito_ml_cup_2026_backup/runs_next/")
BASE = [
    ("ftval_lagc2_s0", 1),
    ("ftval_lagc2_s1", 1),
    ("ftval_t4c4_s0", 1),
    ("ftval_t4c4_s1", 1),
    ("seed102_lag/snapshots/c3", 2),
]
va = Split("val")
nf = len(va)
fid = np.repeat(np.arange(nf), va.n_cand)
k_own = np.repeat(
    np.asarray(va.a["feed_id"]).astype(np.int64), va.n_cand
) << 32 | np.asarray(va.a["c_item"]).astype(np.int64)
y = np.asarray(va.a["c_y"]).astype(np.float64)
ts = np.asarray(va.a["timestamp"])
fh, fc, _ = future_flags(va)
corr = 10.0 * fh - 0.5 * fc


def align(t, col, out, cover):
    k = t["feed_id"].to_numpy().astype(np.int64) << 32 | t["item_id"].to_numpy().astype(
        np.int64
    )
    o = np.argsort(k)
    idx = np.minimum(np.searchsorted(k[o], k_own), len(k) - 1)
    hit = k[o][idx] == k_own
    full = (np.bincount(fid, weights=hit, minlength=nf) == va.n_cand) & ~cover
    m = full[fid]
    out[m] = t[col].to_numpy().astype(np.float64)[o][idx][m]
    cover |= full
    return full


P = {c: np.zeros(len(y)) for c in ["v11", "nn", "R", "teacher"]}
fold = np.full(nf, -1)
cov = {c: np.zeros(nf, bool) for c in P}
for j, name in enumerate(["early_50_75", "early_75_100", "original_tune"]):
    t = pq.read_table(f"{B}score_magnitude_v1/{name}/predictions.parquet")
    f = align(t, "nn_score", P["nn"], cov["nn"])
    fold[f] = j
    t2 = pq.read_table(f"ext/v11_val/{name}.parquet")
    align(t2, "score", P["v11"], cov["v11"])
    align(t2, "existing_R_centered", P["R"], cov["R"])
align(
    pq.read_table(f"{B}model_attribution_v1/teacher_reused_prefix.parquet"),
    "teacher_score",
    P["teacher"],
    cov["teacher"],
)
print(
    "cover",
    {c: int(v.sum()) for c, v in cov.items()},
    "teacher time pct up to %.2f" % ((ts <= ts[cov["teacher"]].max()).mean()),
    flush=True,
)
nets = sum(
    feed_rank(va, np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64)) * w
    for n, w in BASE
) / sum(w for _, w in BASE)
R = {c: feed_rank(va, v) for c, v in P.items()}
R["nn+teacher_rank"] = (R["nn"] + R["teacher"]) / 2


def show(label, sel, parts):
    print(label, "feeds", int(sel.sum()), flush=True)
    idx = np.where(sel)[0]
    for c in parts:
        row = []
        for v in (0.0, 0.1, 0.2, 0.25, 0.3, 0.4):
            s = (1 - v) * nets + v * R[c] + corr
            nd = np.array(
                [
                    ndcg_feed(
                        s[va.c_off[i] : va.c_off[i + 1]],
                        y[va.c_off[i] : va.c_off[i + 1]],
                    )
                    for i in idx
                ]
            )
            row.append(f"{v}:{nd.mean():.5f}")
        alone = np.array(
            [
                ndcg_feed(
                    R[c][va.c_off[i] : va.c_off[i + 1]]
                    + corr[va.c_off[i] : va.c_off[i + 1]],
                    y[va.c_off[i] : va.c_off[i + 1]],
                )
                for i in idx
            ]
        )
        print(f"  {c:16s} alone {alone.mean():.5f} |", " ".join(row), flush=True)


show(
    "V11 folds (val 25-70%)",
    fold >= 0,
    ["v11", "nn", "teacher", "R", "nn+teacher_rank"],
)
show("teacher only, val 0-25% (no V11 fold)", cov["teacher"] & (fold < 0), ["teacher"])
show("teacher, all early val", cov["teacher"], ["teacher"])
