"""Where the best blend loses on val: positives on cold vs warm candidates (cold = item never seen in train candidates or
histories, research_fable/_cold_val.npy), rank percentile of positives, NDCG by feed cold share. research_fable/cold_diag.log."""

import os, sys

os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import numpy as np
from blend import RUNS, feed_rank, future_flags
from train_nn import Split

va = Split("val")
nf = len(va)
y = np.asarray(va.a["c_y"]).astype(np.float64)
fh, fc, _ = future_flags(va)
corr = 10.0 * fh - 0.5 * fc
fidr = np.repeat(np.arange(nf), va.n_cand)
cold = np.load("research_fable/_cold_val.npy")
G = {
    "lag": (["ftval_lagc2_s0", "ftval_lagc2_s1"], 2),
    "main": (["ftval_t4c4_s0", "ftval_t4c4_s1"], 2),
    "n3c2": (["ftval_n3ac2_lo_s0", "ftval_n3ac2_lo_s1"], 2),
    "s103c3": (["ftval_sslc3_lo_s0", "ftval_sslc3_lo_s1"], 2),
    "s103c4": (["ftval_s103c4_lo_s0", "ftval_s103c4_lo_s1"], 2),
    "m17c3": (["ftval_m17c3_lo_s0", "ftval_m17c3_lo_s1"], 4),
}
s = (
    sum(
        w
        * sum(
            feed_rank(va, np.load(f"{RUNS}/{r}/val_scores.npy").astype(np.float64))
            for r in rs
        )
        / len(rs)
        for rs, w in G.values()
    )
    / 14
    + corr
)
o = np.lexsort((y, -s, fidr))
pos = np.empty(len(s), np.int64)
pos[o] = np.arange(len(s)) - va.c_off[fidr[o]]
pct = pos / np.maximum(va.n_cand[fidr] - 1, 1)  # 0 = top
print("candidates %d, cold share %.3f, positives %d" % (len(y), cold.mean(), y.sum()))
for lab, m in [("cold", cold), ("warm", ~cold)]:
    print(
        "%s: positive rate %.4f, share of positives %.3f, mean rank pct of positives %.3f, median %.3f, top-1 share %.3f, top-5 share %.3f"
        % (
            lab,
            y[m].mean(),
            y[m].sum() / y.sum(),
            pct[(y > 0) & m].mean(),
            np.median(pct[(y > 0) & m]),
            (pos[(y > 0) & m] == 0).mean(),
            (pos[(y > 0) & m] < 5).mean(),
        )
    )
# rank pct of all cold vs warm candidates (does the model push cold down?)
print(
    "mean rank pct of all candidates: cold %.3f warm %.3f"
    % (pct[cold].mean(), pct[~cold].mean())
)
# DCG contribution and gap to ideal by positive type
disc = 1.0 / np.log2(pos + 2.0)
npos = np.bincount(fidr, weights=y, minlength=nf)
cd = np.cumsum(1.0 / np.log2(np.arange(2, va.n_cand.max() + 2)))
idcg = np.where(npos > 0, cd[np.maximum(npos.astype(int) - 1, 0)], 1.0)
nd = np.where(npos > 0, np.bincount(fidr, weights=y * disc, minlength=nf) / idcg, 1.0)
print("NDCG all %.5f" % nd.mean())
cs = np.bincount(fidr, weights=cold, minlength=nf) / va.n_cand
pc = np.bincount(fidr, weights=y * cold, minlength=nf) / np.maximum(npos, 1)
for lo, hi in [(0, 0.15), (0.15, 0.3), (0.3, 0.45), (0.45, 1.01)]:
    m = (cs >= lo) & (cs < hi)
    print(
        "feed cold share %.2f-%.2f: feeds %d NDCG %.5f, positives cold share %.3f, n_cand %.0f"
        % (
            lo,
            hi,
            m.sum(),
            nd[m].mean(),
            pc[m & (npos > 0)].mean(),
            va.n_cand[m].mean(),
        )
    )
# what if cold positives got the warm positives' rank distribution: swap-free proxy = NDCG of feeds whose positives are all warm vs all cold
for lab, m in [
    ("all positives warm", (npos > 0) & (pc == 0)),
    ("all positives cold", (npos > 0) & (pc == 1)),
    ("mixed", (npos > 0) & (pc > 0) & (pc < 1)),
    ("no positives", npos == 0),
]:
    print("%-20s feeds %d NDCG %.5f" % (lab, m.sum(), nd[m].mean()))
