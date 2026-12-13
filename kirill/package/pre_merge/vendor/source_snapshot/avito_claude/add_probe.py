"""Additive probe: best blend (+future correction) + w * within-feed rank of a candidate x history content feature.
w is picked on one val time half and scored on the other (cross_gain, se over feeds). Also lift in 50 blend-rank bins.
python add_probe.py > logs/add_probe.json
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
c_emb, h_emb = np.asarray(va.a["c_emb"]), np.asarray(va.a["h_emb"])
c_cat, h_cat, h_et = (
    np.asarray(va.a["c_cat"]),
    np.asarray(va.a["h_cat"]),
    np.asarray(va.a["h_et"]),
)
E = np.asarray(va.emb).astype(np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-6
n = len(y)
F = {
    k: np.zeros(n, np.float32)
    for k in [
        "cos1",
        "cos3",
        "cos5",
        "cos10",
        "cos32",
        "cos_all",
        "n90_all",
        "n80_10",
        "mean_top3",
        "cat_last",
        "cat_share10",
        "cat_share_all",
        "cos_cat_last",
    ]
}
for e in range(1, 11):
    F[f"cos_et{e}"] = np.zeros(n, np.float32)
for i in range(nf):
    a, b = va.c_off[i], va.c_off[i + 1]
    ha, hb = va.h_off[i], va.h_off[i + 1]
    if hb == ha:
        continue
    he = h_emb[ha:hb]
    ok = he >= 0
    hc = h_cat[ha:hb]
    cc = c_cat[a:b]
    F["cat_last"][a:b] = cc == hc[0]
    F["cat_share10"][a:b] = (cc[:, None] == hc[None, :10]).mean(1)
    F["cat_share_all"][a:b] = (cc[:, None] == hc[None, :]).mean(1)
    if not ok.any():
        continue
    S = E[np.maximum(c_emb[a:b], 0)] @ E[np.maximum(he, 0)].T
    S[:, ~ok] = -1
    for k, h in [
        ("cos1", 1),
        ("cos3", 3),
        ("cos5", 5),
        ("cos10", 10),
        ("cos32", 32),
        ("cos_all", 10**6),
    ]:
        F[k][a:b] = S[:, :h].max(1)
    F["n90_all"][a:b] = (S > 0.9).sum(1)
    F["n80_10"][a:b] = (S[:, :10] > 0.8).sum(1)
    F["mean_top3"][a:b] = np.sort(S, 1)[:, -3:].mean(1)
    sc = np.where(hc[None, :] == cc[:, None], S, -1)
    F["cos_cat_last"][a:b] = sc[:, :5].max(1)
    et = h_et[ha:hb]
    for e in range(1, 11):
        m = et == e
        if m.any():
            F[f"cos_et{e}"][a:b] = S[:, m].max(1)
log("feats")
F["f1"] = np.asarray(va.a["c_f"])[:, 0].astype(np.float32)
F["f3"] = np.asarray(va.a["c_f"])[:, 2].astype(np.float32)

tot, _ = combine(va, "val", BASE, True)
r0, nd0 = evaluate(va, tot)
ts = np.asarray(va.a["timestamp"])
early = ts < np.median(ts)
rp = feed_rank(va, tot - 10 * (tot > 5))
out = {"base": r0}
for k, f in F.items():
    fr = feed_rank(va, f.astype(np.float64))
    res = {}
    nds = {}
    for w in [0.02, 0.05, 0.1, 0.2, 0.3, 0.5]:
        nds[w] = evaluate(va, tot + w * fr)[1]
        res[w] = round(float(nds[w].mean() - nd0.mean()), 5)
    be = max(nds, key=lambda w: nds[w][early].mean())
    bl = max(nds, key=lambda w: nds[w][~early].mean())
    be = be if nds[be][early].mean() > nd0[early].mean() else None
    bl = bl if nds[bl][~early].mean() > nd0[~early].mean() else None
    d = np.zeros(nf)
    d[~early] = (nds[be][~early] - nd0[~early]) if be else 0
    d[early] = (nds[bl][early] - nd0[early]) if bl else 0
    out[k] = {
        "gain_by_w": res,
        "w_early": be,
        "w_late": bl,
        "cross_gain": round(float(d.mean()), 5),
        "se": round(float(d.std() / np.sqrt(nf)), 5),
    }
    log(k, out[k])
print(json.dumps(out, indent=1))
