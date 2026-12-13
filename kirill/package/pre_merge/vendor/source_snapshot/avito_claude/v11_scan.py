"""Single additions to the best blend WITH V11 (share 0.25, as in the submission), on the val feeds that have saved V11 predictions:
every run at weights 0.5/1/2 (base weight sum 6); gain per V11 fold (time 25-37%, 37-50%, 50-70% of val) and its standard error.
python v11_scan.py > logs/v11_scan.log
"""

import glob
import os

import pyarrow.parquet as pq

import numpy as np

from blend import future_flags
from train_nn import RUNS, Split

BASE = [
    ("ftval_lagc2_s0", 1),
    ("ftval_lagc2_s1", 1),
    ("ftval_t4c4_s0", 1),
    ("ftval_t4c4_s1", 1),
    ("seed102_lag/snapshots/c3", 2),
]
va = Split("val")
nf = len(va)
y = np.asarray(va.a["c_y"]).astype(np.float64)
fid = np.repeat(np.arange(nf), va.n_cand)
ts = np.asarray(va.a["timestamp"])
early = ts < np.median(ts)
fh, fc, _ = future_flags(va)
npos = np.bincount(fid, weights=y, minlength=nf)
disc_all = 1.0 / np.log2(np.arange(2, int(va.n_cand.max()) + 2))
idcg = np.array([disc_all[: int(k)].sum() for k in npos])


def ndcg(s):
    o = np.lexsort((y, -s, fid))
    p = np.arange(len(s)) - va.c_off[fid[o]]
    dcg = np.bincount(fid[o], weights=y[o] * disc_all[p], minlength=nf)
    return np.where(npos > 0, dcg / np.maximum(idcg, 1e-9), 1.0)


def frank(s):
    """Within-feed rank in [0, 1] + 1e-7 * z-score tie-break, as blend.feed_rank."""
    o = np.lexsort((s, fid))
    r = np.empty(len(s))
    r[o] = np.arange(len(s)) - va.c_off[fid[o]]
    cnt = va.n_cand[fid].astype(np.float64)
    mu = np.bincount(fid, weights=s, minlength=nf)[fid] / cnt
    sd = np.sqrt(
        np.maximum(np.bincount(fid, weights=s * s, minlength=nf)[fid] / cnt - mu**2, 0)
    )
    return r / np.maximum(cnt - 1, 1) + 1e-7 * (s - mu) / (sd + 1e-9)


V = 0.25
fidv = np.asarray(va.a["feed_id"]).astype(np.int64)
k_own = np.repeat(fidv, va.n_cand) << 32 | np.asarray(va.a["c_item"]).astype(np.int64)
v11 = np.full(len(y), np.nan)
fold = np.full(nf, -1)
for j, path in enumerate(sorted(glob.glob("ext/v11_val/*.parquet"))):
    t = pq.read_table(path)
    k = t["feed_id"].to_numpy().astype(np.int64) << 32 | t["item_id"].to_numpy().astype(
        np.int64
    )
    o = np.argsort(k)
    idx = np.minimum(np.searchsorted(k[o], k_own), len(k) - 1)
    hit = k[o][idx] == k_own
    full = np.bincount(fid, weights=hit, minlength=nf) == va.n_cand
    new = full & (fold < 0)
    fold[new] = j
    m = new[fid]
    v11[m] = t["score"].to_numpy().astype(np.float64)[o][idx][m]
sel = fold >= 0
vr = frank(np.where(np.isfinite(v11), v11, 0.0))
paths = sorted(
    set(
        glob.glob(f"{RUNS}/*/val_scores.npy")
        + glob.glob(f"{RUNS}/*/snapshots/*/val_scores.npy")
    )
)
R = {}
for p in paths:
    name = os.path.relpath(os.path.dirname(p), RUNS)
    s = np.load(p)
    if len(s) != len(y) or not np.isfinite(s).all():
        continue
    R[name] = frank(s.astype(np.float64))
print(
    "runs",
    len(R),
    "v11 feeds",
    sel.sum(),
    [int((fold == j).sum()) for j in range(3)],
    flush=True,
)
cur = sum(R[n] * w for n, w in BASE)
wsum = sum(w for _, w in BASE)
fut = 10.0 * fh - 0.5 * fc
nd0 = ndcg((1 - V) * cur / wsum + V * vr + fut)
print(
    "base+v11",
    round(nd0[sel].mean(), 6),
    "folds",
    [round(nd0[fold == j].mean(), 5) for j in range(3)],
    flush=True,
)
rows = []
for n, r in R.items():
    for w in (0.5, 1.0, 2.0):
        v = ndcg((1 - V) * (cur + w * r) / (wsum + w) + V * vr + fut)
        d = v - nd0
        g = [d[fold == j].mean() for j in range(3)]
        rows.append(
            (np.mean(g[:2]), n, w, g, d[sel].mean(), d[sel].std() / np.sqrt(sel.sum()))
        )
rows.sort(reverse=True)
for g01, n, w, g, ga, se in rows[:25]:
    print(
        f"{n:40s} w{w} folds {g[0]:+.5f} {g[1]:+.5f} {g[2]:+.5f} all {ga:+.5f} se {se:.5f}",
        flush=True,
    )
