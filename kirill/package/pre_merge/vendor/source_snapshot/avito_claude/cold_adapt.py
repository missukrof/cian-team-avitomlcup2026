"""Feed-adaptive blend: weight of the SSL fine-tunes depends on the feed's cold share (test feeds are colder than val).
Weights chosen per cold-share bin on one time half, scored on the other; compared with one global weight chosen the same way.
python cold_adapt.py
"""

import numpy as np

from blend import evaluate, feed_rank, future_flags
from train_nn import Split

RUNS = "work/avito_claude/runs"
L = ["ftval_lagc2_s0", "ftval_lagc2_s1", "ftval_t4c4_s0", "ftval_t4c4_s1"]
S = ["ftval_sslc1_s0", "ftval_sslc1_s1"]
va = Split("val", stats=True)
nf = len(va)
fid = np.repeat(np.arange(nf), va.n_cand)
cold = (
    np.bincount(fid, weights=(np.asarray(va.st)[:, 0] == 0), minlength=nf) / va.n_cand
)
ts = np.asarray(va.a["timestamp"])
early = ts < np.median(ts)
fh, fc, _ = future_flags(va)
rk = lambda n: feed_rank(va, np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64))
Ls = sum(rk(n) for n in L)
Sm = sum(rk(n) for n in S) / len(S)
B102 = rk("seed102_lag/snapshots/c3")
WS = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0]


def nd_for(w_s, w_b):
    tot = (Ls + w_s * Sm + w_b * B102) / (4 + w_s + w_b)
    return evaluate(va, tot + 10.0 * fh - 0.5 * fc)[1]


base = nd_for(0.0, 2.0)
print("base %.6f rep102ft %.6f" % (base.mean(), nd_for(2.0, 0.0).mean()))
for wb in (0.0, 2.0):
    nds = {w: nd_for(w, wb) for w in WS}
    for nb in (1, 2, 4):
        edges = np.quantile(cold, np.linspace(0, 1, nb + 1)[1:-1])
        cb = np.digitize(cold, edges)
        res = np.zeros(nf)
        picks = []
        for pick in (early, ~early):
            for k in range(nb):
                m = cb == k
                bw = max(WS, key=lambda w: nds[w][pick & m].mean())
                picks.append(bw)
                res[~pick & m] = nds[bw][~pick & m]
        d = res - base
        print(
            f"w102={wb} bins={nb} picks(early-chosen, late-chosen)={picks} cross {res.mean():.6f} gain {d.mean():+.6f} se {d.std() / np.sqrt(nf):.6f}"
        )
    print("  by w:", " ".join(f"{w}:{nds[w].mean():.5f}" for w in WS))
    for k in range(4):
        m = np.digitize(cold, np.quantile(cold, [0.25, 0.5, 0.75])) == k
        print(
            f"  cold q{k} ({cold[m].mean():.2f}):",
            " ".join(f"{w}:{nds[w][m].mean() - base[m].mean():+.5f}" for w in WS),
        )
