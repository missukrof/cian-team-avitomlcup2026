"""08.11: would the neighbour's val scores (Mimo, time-halves protocol, no leak corrections) add to our best blend n7b_h12_h37w6?
blend = our models part (mean rank + z) + w * sd * within-feed z of Mimo + our leak corrections (once). Grid of w on val halves. CPU, read-only."""

import json, os, sys

os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import numpy as np, pyarrow.parquet as pq
import blend as B
from train_nn import Split

va = Split("val")
n = int(va.c_off[-1])
nf = len(va)
fid = np.repeat(np.arange(nf), va.n_cand)
key = (
    np.repeat(np.asarray(va.a["feed_id"]).astype(np.int64), va.n_cand) << 32
) | np.asarray(va.a["c_item"]).astype(np.int64)
t = pq.read_table("ext_mimo/mimo_val_scores_timehalves.parquet")
k = (t["feed_id"].to_numpy().astype(np.int64) << 32) | t["item_id"].to_numpy().astype(
    np.int64
)
ko, oo = np.argsort(key), np.argsort(k)
assert len(k) == n and np.array_equal(key[ko], k[oo])
m = np.empty(n)
m[ko] = t["score"].to_numpy().astype(np.float64)[oo]
ts = np.asarray(va.a["timestamp"]).astype(np.int64)
print(
    "median ts",
    int(np.median(ts)),
    "feeds below 1790106752",
    int((ts < 1790106752).sum()),
    "at",
    int((ts == 1790106752).sum()),
    flush=True,
)


def fz(x):
    mu = np.bincount(fid, weights=x, minlength=nf) / va.n_cand
    d = x - mu[fid]
    sd = np.sqrt(np.bincount(fid, weights=d * d, minlength=nf) / va.n_cand)
    return d / np.maximum(sd[fid], 1e-9)


zm = fz(m)
print("mimo alone", B.evaluate(va, m), flush=True)
s = np.load("research_claude/adj/n7b_w6_z_val.npy").astype(np.float64)
corr = np.load("research_claude/adj/n7b_w6_corr_val.npy").astype(np.float64)
print(
    "ours models only",
    B.evaluate(va, s),
    "\nours full",
    B.evaluate(va, s + corr),
    flush=True,
)
print(
    "corr(ours models, mimo) within-feed z",
    round(float(np.corrcoef(fz(s), zm)[0, 1]), 4),
    flush=True,
)
sd = s.std()
res = {}
for w in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]:
    r, _ = B.evaluate(va, s + w * sd * zm + corr)
    res[w] = r
    print("w", w, r, flush=True)
json.dump(
    {str(k): v for k, v in res.items()},
    open("research_claude/mimo_check.json", "w"),
    indent=1,
)
print("DONE")
