"""Adversarial validation val vs test at feed level: which feed traits shift, AUC of a classifier, and blend NDCG on the val feeds
that look most test-like.
python adv_val.py
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from blend import combine, evaluate
from train_nn import Split

BASE = [
    ("ftval_lagc2_s0", 1),
    ("ftval_lagc2_s1", 1),
    ("ftval_t4c4_s0", 1),
    ("ftval_t4c4_s1", 1),
    ("seed102_lag/snapshots/c3", 2),
]
NAMES = [
    "log_ncand",
    "log_nhist",
    "cold",
    "hist_users0",
    "novel",
    "hist_ncat",
    "hist_top_share",
    "cand_ncat",
    "hour",
    "wday",
    "hist_span_h",
    "last_gap_h",
    "f1",
    "f3",
    "f4",
    "f5",
    "emb_miss",
]


def feats(sp):
    nf = len(sp)
    fid = np.repeat(np.arange(nf), sp.n_cand)
    st = np.asarray(sp.st)
    c_cat, h_cat = np.asarray(sp.a["c_cat"]), np.asarray(sp.a["h_cat"])
    h_ts = np.asarray(sp.a["h_ts"]).astype(np.float64) if "h_ts" in sp.a else None
    h_emb = np.asarray(sp.a["h_emb"])
    ts = np.asarray(sp.a["timestamp"]).astype(np.float64)
    cf = np.asarray(sp.a["c_f"]).astype(np.float64)
    m = lambda v: np.bincount(fid, weights=v, minlength=nf) / sp.n_cand
    X = np.zeros((nf, len(NAMES)))
    X[:, 0], X[:, 1] = np.log1p(sp.n_cand), np.log1p(sp.n_hist)
    X[:, 2], X[:, 3] = m(st[:, 0] == 0), m(st[:, 16] == 0)
    for k, j in zip((12, 13, 14, 15), (0, 2, 3, 4)):
        X[:, k] = m(cf[:, j])
    for i in range(nf):
        a, b, ha, hb = sp.c_off[i], sp.c_off[i + 1], sp.h_off[i], sp.h_off[i + 1]
        hc = h_cat[ha:hb]
        X[i, 4] = (~np.isin(c_cat[a:b], hc)).mean()
        if hb > ha:
            _, cnt = np.unique(hc, return_counts=True)
            X[i, 5], X[i, 6] = len(cnt), cnt.max() / cnt.sum()
            X[i, 16] = (h_emb[ha:hb] < 0).mean()
            if h_ts is not None:
                X[i, 10] = (h_ts[ha:hb].max() - h_ts[ha:hb].min()) / 3600
                X[i, 11] = (ts[i] - h_ts[ha:hb].max()) / 3600
        X[i, 7] = len(np.unique(c_cat[a:b]))
    X[:, 8] = (ts % 86400) / 3600
    X[:, 9] = (ts // 86400) % 7
    return X


va, te = Split("val", stats=True), Split("test", stats=True)
print("keys", sorted(k for k in va.a if k.startswith("h_")))
Xv, Xt = feats(va), feats(te)
print("feature      val_mean   test_mean")
for j, n in enumerate(NAMES):
    print(f"{n:14s} {Xv[:, j].mean():10.4f} {Xt[:, j].mean():10.4f}")
X = np.vstack([Xv, Xt])
yv = np.r_[np.zeros(len(Xv)), np.ones(len(Xt))]
keep = [j for j, n in enumerate(NAMES) if n not in ("wday",)]
for drop in [None, "time"]:
    cols = [
        j
        for j in keep
        if not (drop == "time" and NAMES[j] in ("hour", "cold", "hist_users0"))
    ]
    p = cross_val_predict(
        HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1),
        X[:, cols],
        yv,
        cv=5,
        method="predict_proba",
    )[:, 1]
    print(
        "AUC", "all" if drop is None else "no hour/cold", round(roc_auc_score(yv, p), 4)
    )
    for j in cols:
        q = roc_auc_score(yv, X[:, j])
        print(f"   single {NAMES[j]:14s} AUC {max(q, 1 - q):.4f}")
    pv = p[: len(Xv)]
    tot, _ = combine(va, "val", BASE, True)
    nd = evaluate(va, tot)[1]
    qs = np.digitize(pv, np.quantile(pv, [0.25, 0.5, 0.75]))
    print(
        "   blend NDCG by test-likeness quartile:",
        [round(float(nd[qs == k].mean()), 5) for k in range(4)],
    )
    break
