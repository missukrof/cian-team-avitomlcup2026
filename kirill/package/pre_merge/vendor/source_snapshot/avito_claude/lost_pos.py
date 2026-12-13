"""Positives the best blend ranks low: who they are. Positives split by blend rank percentile (bottom 30% / middle / top 20%);
for each group the mean of candidate attributes, next to all negatives. Plus feed centrality (mean cosine to the other
candidates) as an additive probe.
python lost_pos.py > logs/lost_pos.json
"""

import json
import sys

import numpy as np

from blend import combine, evaluate, feed_rank
from train_nn import Split

BASE = [
    ("ftval_lagc2_s0", 1),
    ("ftval_lagc2_s1", 1),
    ("ftval_t4c4_s0", 1),
    ("ftval_t4c4_s1", 1),
    ("seed102_lag/snapshots/c3", 2),
]
log = lambda *a: print(*a, file=sys.stderr, flush=True)
va = Split("val", stats=True)
nf = len(va)
y = np.asarray(va.a["c_y"]).astype(np.float64)
fid = np.repeat(np.arange(nf), va.n_cand)
st = np.asarray(va.st).astype(np.float64)
c_emb, h_emb = np.asarray(va.a["c_emb"]), np.asarray(va.a["h_emb"])
c_cat, h_cat, h_et = (
    np.asarray(va.a["c_cat"]),
    np.asarray(va.a["h_cat"]),
    np.asarray(va.a["h_et"]),
)
cf = np.asarray(va.a["c_f"]).astype(np.float64)
E = np.asarray(va.emb).astype(np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-6
U = np.asarray(va.a["user_emb"]).astype(np.float32)
U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-6
n = len(y)
A = {
    k: np.zeros(n)
    for k in [
        "cos5",
        "cos_all",
        "cat_in_hist",
        "cat_share",
        "cent_mean",
        "cent_cat",
        "ucos",
    ]
}
A["ucos"] = (E[np.maximum(c_emb, 0)] * U[fid]).sum(1)
for i in range(nf):
    a, b = va.c_off[i], va.c_off[i + 1]
    ha, hb = va.h_off[i], va.h_off[i + 1]
    V = E[np.maximum(c_emb[a:b], 0)]
    S = V @ V.T
    m = b - a
    A["cent_mean"][a:b] = (S.sum(1) - 1) / max(m - 1, 1)
    A["cent_cat"][a:b] = (
        (c_cat[a:b][:, None] == c_cat[a:b][None, :]).sum(1) - 1
    ) / max(m - 1, 1)
    if hb > ha:
        A["cat_in_hist"][a:b] = np.isin(c_cat[a:b], h_cat[ha:hb])
        A["cat_share"][a:b] = (c_cat[a:b][:, None] == h_cat[ha:hb][None, :]).mean(1)
        he = h_emb[ha:hb]
        ok = he >= 0
        if ok.any():
            Sh = V @ E[he[ok]].T
            A["cos5"][a:b] = Sh[:, :5].max(1)
            A["cos_all"][a:b] = Sh.max(1)
A["cold_train"] = (st[:, 0] == 0).astype(float)
A["hist_users0"] = (st[:, 16] == 0).astype(float)
A["log_train_cand"] = np.log1p(st[:, 0])
A["log_hist_users"] = np.log1p(st[:, 16])
for k in range(5):
    A[f"f{k + 1}"] = cf[:, k]
A["feed_ncand"] = va.n_cand[fid].astype(float)
A["feed_nhist"] = va.n_hist[fid].astype(float)
log("attrs")
tot, _ = combine(va, "val", BASE, True)
_, nd0 = evaluate(va, tot)
rp = feed_rank(va, tot)
p = y > 0
grp = {
    "pos_bottom30": p & (rp < 0.3),
    "pos_mid": p & (rp >= 0.3) & (rp < 0.8),
    "pos_top20": p & (rp >= 0.8),
    "neg_all": ~p,
    "neg_top20": ~p & (rp >= 0.8),
}
out = {
    "share_of_pos": {
        k: round(float(v.sum() / p.sum()), 4)
        for k, v in grp.items()
        if k.startswith("pos")
    }
}
out["means"] = {
    a: {g: round(float(v[m].mean()), 4) for g, m in grp.items()} for a, v in A.items()
}
ts = np.asarray(va.a["timestamp"])
early = ts < np.median(ts)
for k in ["cent_mean", "cent_cat"]:
    for sgn in (1, -1):
        fr = feed_rank(va, sgn * A[k])
        nds = {w: evaluate(va, tot + w * fr)[1] for w in (0.02, 0.05, 0.1, 0.2)}
        be = max(nds, key=lambda w: nds[w][early].mean())
        bl = max(nds, key=lambda w: nds[w][~early].mean())
        d = np.zeros(nf)
        if nds[be][early].mean() > nd0[early].mean():
            d[~early] = nds[be][~early] - nd0[~early]
        if nds[bl][~early].mean() > nd0[~early].mean():
            d[early] = nds[bl][early] - nd0[early]
        out[f"add_{'+' if sgn > 0 else '-'}{k}"] = {
            "gain_by_w": {
                w: round(float(v.mean() - nd0.mean()), 6) for w, v in nds.items()
            },
            "cross_gain": round(float(d.mean()), 6),
            "se": round(float(d.std() / np.sqrt(nf)), 6),
        }
print(json.dumps(out, indent=1))
