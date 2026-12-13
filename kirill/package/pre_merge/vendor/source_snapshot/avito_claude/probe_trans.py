"""Probe: same-split cross-user history counts added to the network score, one coefficient tuned on val."""

import numpy as np
from train_nn import Split, ndcg_feed
from blend import future_flags

va = Split("val")
s = np.load("work/avito_claude/runs/scr_recent_lag/snapshots/c1/val_scores.npy").astype(
    np.float64
)
y = np.asarray(va.a["c_y"]).astype(np.float64)
nc, nh = va.n_cand.astype(np.int64), va.n_hist.astype(np.int64)
ts = np.asarray(va.a["timestamp"]).astype(np.int64)
users = np.asarray(va.a["user_id"]).astype(np.int64)
ci = np.asarray(va.a["c_item"]).astype(np.int64)
hi = np.asarray(va.a["h_item"]).astype(np.int64)
f_c = np.repeat(np.arange(len(va)), nc)
f_h = np.repeat(np.arange(len(va)), nh)
# (item, feed) pairs from histories, one per feed; then per candidate count other-user feeds before / after
pairs = np.unique((hi << 32) | f_h)
p_item, p_feed = pairs >> 32, pairs & 0xFFFFFFFF
o = np.lexsort((ts[p_feed], p_item))
p_item, p_feed = p_item[o], p_feed[o]
p_ts = ts[p_feed]
start = np.searchsorted(p_item, ci, "left")
stop = np.searchsorted(p_item, ci, "right")
key = (p_item << 32) | p_ts
q = (ci << 32) | ts[f_c]
before = np.searchsorted(key, q, "left") - start
after = stop - np.searchsorted(key, q, "right")
own = np.zeros(
    len(ci), bool
)  # own feed counted in 'before/after'? own feed has ts == t -> excluded by left/right split


def z(sc):
    out = np.empty_like(sc)
    for i in range(len(va)):
        a, b = va.c_off[i], va.c_off[i + 1]
        x = sc[a:b]
        out[a:b] = (x - x.mean()) / (x.std() + 1e-9)
    return out


def nd(sc):
    return np.mean(
        [
            ndcg_feed(
                sc[va.c_off[i] : va.c_off[i + 1]], y[va.c_off[i] : va.c_off[i + 1]]
            )
            for i in range(len(va))
        ]
    )


fh, fc, _ = future_flags(va)
base = z(s)
corr = 10.0 * fh - 0.5 * fc
print(
    "share of candidates with other-user history feeds before",
    round(float((before > 0).mean()), 3),
    "after",
    round(float((after > 0).mean()), 3),
)
print(
    "network",
    round(nd(base), 5),
    "network + future correction",
    round(nd(base + corr), 5),
)
for name, g in [("before", before), ("after", after), ("both", before + after)]:
    lg = np.log1p(g.astype(np.float64))
    res = [(b, round(nd(base + corr + b * lg), 5)) for b in [0.02, 0.05, 0.1, 0.2, 0.4]]
    print(name, res, flush=True)
