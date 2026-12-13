"""How V11 enters the blend: within-feed rank (as now) vs z-score vs softmax-probability, on the val feeds with V11 predictions.
python v11_mode.py
"""

import glob

import numpy as np
import pyarrow.parquet as pq

from blend import RUNS, feed_rank, future_flags
from train_nn import Split, ndcg_feed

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
fidv = np.asarray(va.a["feed_id"]).astype(np.int64)
k_own = np.repeat(fidv, va.n_cand) << 32 | np.asarray(va.a["c_item"]).astype(np.int64)
y = np.asarray(va.a["c_y"]).astype(np.float64)
fh, fc, _ = future_flags(va)
corr = 10.0 * fh - 0.5 * fc
v11 = np.zeros(len(y))
fold = np.full(nf, -1)
for j, path in enumerate(sorted(glob.glob("ext/v11_val/*.parquet"))):
    t = pq.read_table(path)
    k = t["feed_id"].to_numpy().astype(np.int64) << 32 | t["item_id"].to_numpy().astype(
        np.int64
    )
    o = np.argsort(k)
    idx = np.minimum(np.searchsorted(k[o], k_own), len(k) - 1)
    hit = k[o][idx] == k_own
    full = (np.bincount(fid, weights=hit, minlength=nf) == va.n_cand) & (fold < 0)
    fold[full] = j
    m = full[fid]
    v11[m] = t["score"].to_numpy().astype(np.float64)[o][idx][m]
sel = np.where(fold >= 0)[0]
cnt = va.n_cand[fid].astype(np.float64)


def per_feed_z(s):
    mu = np.bincount(fid, weights=s, minlength=nf)[fid] / cnt
    sd = (
        np.sqrt(
            np.maximum(
                np.bincount(fid, weights=s * s, minlength=nf)[fid] / cnt - mu**2, 0
            )
        )
        + 1e-9
    )
    return (s - mu) / sd


def softp(s, T=1.0):
    e = np.exp((s - np.maximum.reduceat(s, va.c_off[:-1])[fid]) / T)
    return e / np.bincount(fid, weights=e, minlength=nf)[fid]


nets = sum(
    feed_rank(va, np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64)) * w
    for n, w in BASE
) / sum(w for _, w in BASE)
nets_z = per_feed_z(nets)
r11 = feed_rank(va, v11)
z11 = per_feed_z(v11)
modes = {
    "rank": (nets, r11),
    "z_both": (nets_z, z11),
    "rank_nets+z11/3.46": (nets, z11 / 3.46),
    "rank_nets+p11": (nets, softp(v11)),
    "rank_nets+sqrt_rank11": (nets, r11**2),
}
for name, (a, b) in modes.items():
    row = []
    for v in (0.1, 0.2, 0.25, 0.3, 0.4):
        s = (1 - v) * a + v * b + corr * (1 if name != "z_both" else 100)
        nd = np.array(
            [
                ndcg_feed(
                    s[va.c_off[i] : va.c_off[i + 1]], y[va.c_off[i] : va.c_off[i + 1]]
                )
                for i in sel
            ]
        )
        f = fold[sel]
        row.append(
            f"{v}: {nd.mean():.5f} ({nd[f < 2].mean():.5f}/{nd[f == 2].mean():.5f})"
        )
    print(f"{name:22s}", " | ".join(row), flush=True)
