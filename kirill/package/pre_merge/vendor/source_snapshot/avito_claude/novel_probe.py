"""Do some feeds contact out-of-history categories more, predictably from the feed? Feed features -> P(feed has a positive whose
category is absent from history), ridge fit on one time half, applied to the other; add w * p_feed * novel_cand to the blend rank.
python novel_probe.py > logs/novel_probe.json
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
c_cat, h_cat, h_et = (
    np.asarray(va.a["c_cat"]),
    np.asarray(va.a["h_cat"]),
    np.asarray(va.a["h_et"]),
)
ts = np.asarray(va.a["timestamp"])
early = ts < np.median(ts)
novel = np.zeros(len(y))
F = np.zeros((nf, 9))
tgt = np.zeros(nf)
for i in range(nf):
    a, b = va.c_off[i], va.c_off[i + 1]
    ha, hb = va.h_off[i], va.h_off[i + 1]
    hc = h_cat[ha:hb]
    nov = ~np.isin(c_cat[a:b], hc)
    novel[a:b] = nov
    tgt[i] = float((nov & (y[a:b] > 0)).any())
    if hb > ha:
        _, cnt = np.unique(hc, return_counts=True)
        p = cnt / cnt.sum()
        tail = hc[-20:]
        _, ct = np.unique(tail, return_counts=True)
        F[i] = [
            np.log1p(hb - ha),
            len(cnt),
            -(p * np.log(p)).sum(),
            p.max(),
            len(ct),
            (~np.isin(tail, hc[:-20])).mean() if hb - ha > 20 else 1,
            nov.mean(),
            np.log1p(b - a),
            1,
        ]
    else:
        F[i] = [0, 0, 0, 0, 0, 1, nov.mean(), np.log1p(b - a), 1]
log("feats", tgt.mean(), novel.mean())
out = {
    "feeds_with_novel_pos": round(float(tgt.mean()), 4),
    "novel_cand_share": round(float(novel.mean()), 4),
    "pos_rate_novel": round(float(y[novel > 0].mean()), 5),
    "pos_rate_known": round(float(y[novel == 0].mean()), 5),
}
mu, sd = F[:, :-1].mean(0), F[:, :-1].std(0) + 1e-9
X = F.copy()
X[:, :-1] = (F[:, :-1] - mu) / sd
pred = np.zeros(nf)
for tr_m in (early, ~early):
    A = X[tr_m]
    beta = np.linalg.solve(A.T @ A + 1.0 * np.eye(X.shape[1]), A.T @ tgt[tr_m])
    pred[~tr_m] = X[~tr_m] @ beta
q = np.quantile(pred, [0.25, 0.5, 0.75])
bins = np.digitize(pred, q)
out["novel_pos_by_pred_quartile"] = [
    round(float(tgt[bins == k].mean()), 4) for k in range(4)
]
tot, _ = combine(va, "val", BASE, True)
_, nd0 = evaluate(va, tot)
rp = feed_rank(va, tot)
out["blend_rank_of_novel_pos_by_quartile"] = [
    round(float(rp[(novel > 0) & (y > 0) & (bins[fid] == k)].mean()), 4)
    for k in range(4)
]
out["blend_rank_of_novel_neg_by_quartile"] = [
    round(float(rp[(novel > 0) & (y == 0) & (bins[fid] == k)].mean()), 4)
    for k in range(4)
]
pc = np.clip(pred, 0, 1)
for name, add in {
    "p_novel": pc[fid] * novel,
    "top_quartile": (bins[fid] == 3) * novel,
    "flat_novel": novel,
}.items():
    nds = {w: evaluate(va, tot + w * add)[1] for w in (0.005, 0.01, 0.02, 0.05, 0.1)}
    be = max(nds, key=lambda w: nds[w][early].mean())
    bl = max(nds, key=lambda w: nds[w][~early].mean())
    d = np.zeros(nf)
    if nds[be][early].mean() > nd0[early].mean():
        d[~early] = nds[be][~early] - nd0[~early]
    if nds[bl][~early].mean() > nd0[~early].mean():
        d[early] = nds[bl][early] - nd0[early]
    out[name] = {
        "gain_by_w": {
            w: round(float(v.mean() - nd0.mean()), 6) for w, v in nds.items()
        },
        "cross_gain": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(nf)), 6),
    }
    log(name, out[name])
print(json.dumps(out, indent=1))
