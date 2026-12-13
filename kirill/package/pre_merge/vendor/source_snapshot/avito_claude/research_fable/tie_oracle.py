"""06.11: upper bound of what float32 line scores could add: ties inside each line broken by the label (oracle) vs by candidate order (current) vs against the label."""

import json, os, sys, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
from blend import RUNS, feed_rank, future_flags
from train_nn import Split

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
    return np.where(
        npos > 0, np.bincount(fidr, weights=y[o] * disc, minlength=nf) / idcg, 1.0
    )


early_f = ts < np.median(ts)


def rep(s, tag):
    n = ndcg(s)
    r = {
        "all": round(float(n.mean()), 6),
        "early": round(float(n[early_f].mean()), 6),
        "late": round(float(n[~early_f].mean()), 6),
    }
    print(tag, json.dumps(r), flush=True)
    return r


denom = np.maximum(va.n_cand - 1, 1)[fidr].astype(np.float64)


def rank_tb(s, tb):
    """rank in [0,1] within feed, ties broken by tb ascending (then candidate order)."""
    o = np.lexsort((pos_in, tb, s, fidr))
    r = np.empty(len(s))
    r[o] = np.arange(len(s)) - va.c_off[fidr[o]]
    return r / denom


W = {
    "lagc2": 2,
    "t4c4": 2,
    "n3ac2_lo": 2,
    "sslc3_lo": 2,
    "s103c4_lo": 2,
    "m17c3_lo": 4,
    "m24c2_lo": 4,
    "m28c3_lo": 2,
}
S = {
    k: [
        np.load(f"{RUNS}/ftval_{k}_s{i}/val_scores.npy").astype(np.float64)
        for i in (0, 1)
    ]
    for k in W
}


def blend(tb):
    return (
        sum(rank_tb(s, tb) * w_ for k, w_ in W.items() for s in S[k])
        / (2 * sum(W.values()))
        + corr
    )


# tied pairs with mixed labels per line
for k in ["m17c3_lo"]:
    s = S[k][0]
    o = np.lexsort((s, fidr))
    same = (s[o][1:] == s[o][:-1]) & (fidr[o][1:] == fidr[o][:-1])
    mixed = same & (y[o][1:] != y[o][:-1])
    print(
        k,
        "adjacent tied pairs",
        int(same.sum()),
        "with mixed labels",
        int(mixed.sum()),
        "positives in val",
        int(y.sum()),
        flush=True,
    )
out = {
    "current(order)": rep(blend(pos_in * 0.0), "ties by candidate order (current)"),
    "oracle(label up)": rep(blend(y), "ties: positives ranked above (oracle bound)"),
    "worst(label down)": rep(blend(-y), "ties: positives ranked below (worst)"),
}
s_blend = blend(pos_in * 0.0)
o = np.lexsort((s_blend, fidr))
print(
    "tied adjacent pairs in the 16-line blend",
    int(((s_blend[o][1:] == s_blend[o][:-1]) & (fidr[o][1:] == fidr[o][:-1])).sum()),
)
json.dump(out, open("research_fable/tie_oracle.json", "w"), indent=1)
