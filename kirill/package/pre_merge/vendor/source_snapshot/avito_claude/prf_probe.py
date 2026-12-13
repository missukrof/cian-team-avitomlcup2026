"""Pseudo-relevance feedback inside a feed: candidates similar to the blend's own top-k candidates get a boost.
Also: are positives of one feed similar to each other (feeds with >= 2 positives)?
python prf_probe.py > logs/prf_probe.json
"""

import json
import sys

import numpy as np

from blend import combine, evaluate, feed_rank
from train_nn import Split, ndcg_feed

BASE = [
    ("ftval_lagc2_s0", 1),
    ("ftval_lagc2_s1", 1),
    ("ftval_t4c4_s0", 1),
    ("ftval_t4c4_s1", 1),
    ("seed102_lag/snapshots/c3", 2),
]
log = lambda *a: print(*a, file=sys.stderr, flush=True)
va = Split("val")
nf = len(va)
y = np.asarray(va.a["c_y"]).astype(np.float64)
c_emb, c_cat = np.asarray(va.a["c_emb"]), np.asarray(va.a["c_cat"])
E = np.asarray(va.emb).astype(np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-6
tot, _ = combine(va, "val", BASE, True)
_, nd0 = evaluate(va, tot)
ts = np.asarray(va.a["timestamp"])
early = ts < np.median(ts)
n = len(y)
out = {}
pp, pn, catpp, catpn = [], [], [], []
F = {f"top{k}_{m}": np.zeros(n) for k in (1, 3, 5, 10) for m in ("max", "mean")}
F.update({f"cat_top{k}": np.zeros(n) for k in (1, 3, 5)})
for i in range(nf):
    a, b = va.c_off[i], va.c_off[i + 1]
    V = E[np.maximum(c_emb[a:b], 0)]
    S = V @ V.T
    np.fill_diagonal(S, np.nan)
    yy = y[a:b]
    if yy.sum() >= 2:
        p = np.flatnonzero(yy > 0)
        q = np.flatnonzero(yy == 0)
        pp.append(np.nanmean(S[np.ix_(p, p)]))
        pn.append(np.nanmean(S[np.ix_(p, q)]))
        cc = c_cat[a:b]
        catpp.append(np.mean([cc[x] == cc[z] for x in p for z in p if x != z]))
        catpn.append(np.mean(cc[p][:, None] == cc[q][None, :]))
    order = np.argsort(-tot[a:b], kind="stable")
    for k in (1, 3, 5, 10):
        top = order[:k]
        St = S[:, top]
        F[f"top{k}_max"][a:b] = np.nan_to_num(
            np.nanmax(np.where(np.isnan(St), -2, St), 1), nan=0
        )
        F[f"top{k}_mean"][a:b] = np.nan_to_num(np.nanmean(St, 1), nan=0)
    for k in (1, 3, 5):
        F[f"cat_top{k}"][a:b] = (
            c_cat[a:b][:, None] == c_cat[a:b][order[:k]][None, :]
        ).mean(1)
out["pos_pos_cos"] = float(np.mean(pp))
out["pos_neg_cos"] = float(np.mean(pn))
out["pos_pos_samecat"] = float(np.mean(catpp))
out["pos_neg_samecat"] = float(np.mean(catpn))
out["feeds_2pos"] = len(pp)
log(out)
for k, f in F.items():
    fr = feed_rank(va, f)
    nds = {w: evaluate(va, tot + w * fr)[1] for w in (0.02, 0.05, 0.1, 0.2, 0.4)}
    be = max(nds, key=lambda w: nds[w][early].mean())
    bl = max(nds, key=lambda w: nds[w][~early].mean())
    d = np.zeros(nf)
    if nds[be][early].mean() > nd0[early].mean():
        d[~early] = nds[be][~early] - nd0[~early]
    if nds[bl][~early].mean() > nd0[~early].mean():
        d[early] = nds[bl][early] - nd0[early]
    out[k] = {
        "gain_by_w": {
            w: round(float(v.mean() - nd0.mean()), 6) for w, v in nds.items()
        },
        "w": [be, bl],
        "cross_gain": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(nf)), 6),
    }
    log(k, out[k])
print(json.dumps(out, indent=1))
