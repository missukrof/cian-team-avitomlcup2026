"""Greedy additions to the best blend over every run with val scores: each step tries every run at weights 0.5/1/2 (base weight
sum 6), picks the best on one val time half and reports it on the other half (both directions). Fast vectorised NDCG.
python greedy_blend.py > logs/greedy_blend.log
"""

import glob
import os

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
print("runs", len(R), flush=True)
cur = sum(R[n] * w for n, w in BASE)
wsum = sum(w for _, w in BASE)
fut = 10.0 * fh - 0.5 * fc
nd0 = ndcg(cur / wsum + fut)
print("base", round(nd0.mean(), 6), flush=True)
singles = sorted(((ndcg(r + fut).mean(), n) for n, r in R.items()), reverse=True)[:15]
print("top singles", [(n, round(v, 5)) for v, n in singles], flush=True)
for half_name, sel, ev in [("pick_early", early, ~early), ("pick_late", ~early, early)]:
    c, ws, nd = cur.copy(), wsum, nd0.copy()
    for step in range(3):
        best = None
        for n, r in R.items():
            for w in (0.5, 1.0, 2.0):
                v = ndcg((c + w * r) / (ws + w) + fut)
                g = v[sel].mean() - nd[sel].mean()
                if best is None or g > best[0]:
                    best = (g, n, w, v)
        g, n, w, v = best
        if g <= 0:
            print(half_name, step, "no gain", flush=True)
            break
        d = v[ev] - nd[ev]
        print(
            half_name,
            step,
            n,
            w,
            "gain_pick",
            round(g, 6),
            "gain_other",
            round(d.mean(), 6),
            "se",
            round(d.std() / np.sqrt(len(d)), 6),
            flush=True,
        )
        c, ws, nd = c + w * R[n], ws + w, v
