"""Where V11 helps: on the val feeds with saved V11 predictions, NDCG of nets + share v of V11 by fold time window and by feed cold
share; base blend vs base with the SSL fine-tunes.
python v11_cold.py [name=run:w,run:w ...]   (extra blends; with arguments only those are scored, plus base)
"""

import glob
import sys

import numpy as np
import pyarrow.parquet as pq

from blend import RUNS, feed_rank, future_flags
from train_nn import Split, ndcg_feed

L = [
    ("ftval_lagc2_s0", 1),
    ("ftval_lagc2_s1", 1),
    ("ftval_t4c4_s0", 1),
    ("ftval_t4c4_s1", 1),
]
BL = {
    "base": L + [("seed102_lag/snapshots/c3", 2)],
    "rep102ft": L + [("ftval_sslc1_s0", 1), ("ftval_sslc1_s1", 1)],
    "base+sslft": L
    + [("seed102_lag/snapshots/c3", 2), ("ftval_sslc1_s0", 1), ("ftval_sslc1_s1", 1)],
}
if len(sys.argv) > 1:
    BL = {
        "base": BL["base"],
        **{
            a.split("=")[0]: [
                (x.rsplit(":", 1)[0], float(x.rsplit(":", 1)[1]))
                for x in a.split("=")[1].split(",")
            ]
            for a in sys.argv[1:]
        },
    }
VS = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4]
va = Split("val", stats=True)
nf = len(va)
fidr = np.repeat(np.arange(nf), va.n_cand)
cold = (
    np.bincount(fidr, weights=(np.asarray(va.st)[:, 0] == 0), minlength=nf) / va.n_cand
)
ts = np.asarray(va.a["timestamp"])
fid = np.asarray(va.a["feed_id"]).astype(np.int64)
k_own = np.repeat(fid, va.n_cand) << 32 | np.asarray(va.a["c_item"]).astype(np.int64)
y = np.asarray(va.a["c_y"]).astype(np.float64)
fh, fc, _ = future_flags(va)
corr = 10.0 * fh - 0.5 * fc
vr = np.zeros(len(k_own))
fold = np.full(nf, -1)
names = []
for j, path in enumerate(sorted(glob.glob("ext/v11_val/*.parquet"))):
    names.append(path.split("/")[-1])
    t = pq.read_table(path)
    k = t["feed_id"].to_numpy().astype(np.int64) << 32 | t["item_id"].to_numpy().astype(
        np.int64
    )
    o = np.argsort(k)
    idx = np.minimum(np.searchsorted(k[o], k_own), len(k) - 1)
    hit = k[o][idx] == k_own
    v11 = np.where(hit, t["score"].to_numpy().astype(np.float64)[o][idx], np.nan)
    for i in range(nf):
        a, b = va.c_off[i], va.c_off[i + 1]
        if fold[i] < 0 and hit[a:b].all():
            fold[i] = j
            x = v11[a:b]
            vr[a:b] = np.argsort(np.argsort(x)) / max(b - a - 1, 1) + 1e-6 * (
                x - x.mean()
            ) / (x.std() + 1e-9)
for j, n in enumerate(names):
    m = fold == j
    print(
        n,
        "feeds",
        m.sum(),
        "time pct %.2f-%.2f" % ((ts[m].min() > ts).mean(), (ts[m].max() >= ts).mean()),
        "cold %.3f" % cold[m].mean(),
    )
sel = fold >= 0
cb = np.zeros(nf, int)
cb[sel] = np.digitize(cold[sel], np.quantile(cold[sel], [0.5]))
for name, runs in BL.items():
    nets = sum(
        feed_rank(va, np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64)) * w
        for n, w in runs
    ) / sum(w for _, w in runs)
    nd = {}
    for v in VS:
        s = (1 - v) * nets + v * vr + corr
        nd[v] = np.array(
            [
                ndcg_feed(
                    s[va.c_off[i] : va.c_off[i + 1]], y[va.c_off[i] : va.c_off[i + 1]]
                )
                if sel[i]
                else 0
                for i in range(nf)
            ]
        )
    print(name)
    for lab, m in [
        ("all", sel),
        ("fold0+1", (fold == 0) | (fold == 1)),
        ("fold2", fold == 2),
        ("warm half", sel & (cb == 0)),
        ("cold half", sel & (cb == 1)),
    ]:
        print(f"  {lab:10s}", " ".join(f"{v}:{nd[v][m].mean():.5f}" for v in VS))
