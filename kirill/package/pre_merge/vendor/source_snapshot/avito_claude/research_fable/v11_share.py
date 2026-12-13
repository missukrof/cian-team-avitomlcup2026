"""V11 share for the current best blend and variants, on val feeds with saved V11 predictions (3 folds), plain mean and
weighted to the public cold share (w_pub.npy). research_fable/v11_share.{log,json}. CPU, read-only on runs."""

import glob, json, os, sys, time

os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import numpy as np
import pyarrow.parquet as pq
from blend import RUNS, feed_rank, future_flags
from train_nn import Split

t0 = time.time()
va = Split("val")
nf = len(va)
y = np.asarray(va.a["c_y"]).astype(np.float64)
ts = np.asarray(va.a["timestamp"]).astype(np.int64)
fh, fc, _ = future_flags(va)
corr = 10.0 * fh - 0.5 * fc
fidr = np.repeat(np.arange(nf), va.n_cand)
pos_in = np.arange(len(y)) - va.c_off[fidr]
disc = 1.0 / np.log2(pos_in + 2.0)
npos = np.bincount(fidr, weights=y, minlength=nf)
cd = np.cumsum(1.0 / np.log2(np.arange(2, va.n_cand.max() + 2)))
idcg = np.where(npos > 0, cd[np.maximum(npos.astype(int) - 1, 0)], 1.0)


def ndcg(s):
    o = np.lexsort((y, -s, fidr))
    dcg = np.bincount(fidr, weights=y[o] * disc, minlength=nf)
    return np.where(npos > 0, dcg / idcg, 1.0)


fid = np.asarray(va.a["feed_id"]).astype(np.int64)
k_own = np.repeat(fid, va.n_cand) << 32 | np.asarray(va.a["c_item"]).astype(np.int64)
vr = np.zeros(len(k_own))
fold = np.full(nf, -1)
for j, path in enumerate(sorted(glob.glob("ext/v11_val/*.parquet"))):
    t = pq.read_table(path)
    k = t["feed_id"].to_numpy().astype(np.int64) << 32 | t["item_id"].to_numpy().astype(
        np.int64
    )
    o = np.argsort(k)
    idx = np.minimum(np.searchsorted(k[o], k_own), len(k) - 1)
    hit = k[o][idx] == k_own
    v11 = np.where(hit, t["score"].to_numpy().astype(np.float64)[o][idx], np.nan)
    full = np.bincount(fidr, weights=hit, minlength=nf) == va.n_cand
    for i in np.where(full & (fold < 0))[0]:
        a, b = va.c_off[i], va.c_off[i + 1]
        x = v11[a:b]
        fold[i] = j
        vr[a:b] = np.argsort(np.argsort(x)) / max(b - a - 1, 1) + 1e-6 * (
            x - x.mean()
        ) / (x.std() + 1e-9)
sel = fold >= 0
wp = np.load("research_fable/w_pub.npy")
print(
    "v11 feeds",
    sel.sum(),
    "folds",
    np.bincount(fold[sel]),
    round(time.time() - t0),
    flush=True,
)
G = {
    "lag": ["ftval_lagc2_s0", "ftval_lagc2_s1"],
    "main": ["ftval_t4c4_s0", "ftval_t4c4_s1"],
    "s103c3": ["ftval_sslc3_lo_s0", "ftval_sslc3_lo_s1"],
    "s103c4": ["ftval_s103c4_lo_s0", "ftval_s103c4_lo_s1"],
    "n3c2": ["ftval_n3ac2_lo_s0", "ftval_n3ac2_lo_s1"],
    "n3c3": ["ftval_n3ac3_lo_s0", "ftval_n3ac3_lo_s1"],
    "m17c2": ["ftval_m17c2_lo_s0", "ftval_m17c2_lo_s1"],
    "m17c3": ["ftval_m17c3_lo_s0", "ftval_m17c3_lo_s1"],
}
R = {
    k: sum(
        feed_rank(va, np.load(f"{RUNS}/{r}/val_scores.npy").astype(np.float64))
        for r in v
    )
    / len(v)
    for k, v in G.items()
}
best = dict(lag=2, main=2, n3c2=2, s103c3=2, s103c4=2, m17c3=4)
extra = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
B = {
    "best": best,
    "best+m17c2": dict(best, m17c2=2),
    "best_lag_main_half": dict(best, lag=1, main=1),
    "best+n3c3+m17c2": dict(best, n3c3=2, m17c2=2),
    **extra,
}
VS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]
res = {}
base = None
for name, w in B.items():
    nets = sum(R[k] * x for k, x in w.items()) / sum(w.values())
    res[name] = {}
    for v in VS:
        nd = ndcg((1 - v) * nets + v * vr + corr)
        if base is None:
            base = nd
        d = (nd - base)[sel]
        r = {
            "v11": float(nd[sel].mean()),
            "pubw": float(np.average(nd[sel], weights=wp[sel])),
            "f0": float(nd[fold == 0].mean()),
            "f1": float(nd[fold == 1].mean()),
            "f2": float(nd[fold == 2].mean()),
            "d_best0": float(d.mean()),
            "se": float(d.std() / np.sqrt(sel.sum())),
        }
        res[name][v] = r
        print(
            "%-20s v=%.2f v11 %.5f pubw %.5f f0 %.5f f1 %.5f f2 %.5f d %+.5f se %.5f"
            % (name, v, *r.values()),
            flush=True,
        )
json.dump(res, open("research_fable/v11_share.json", "w"), indent=1)
print("DONE", round(time.time() - t0), flush=True)
