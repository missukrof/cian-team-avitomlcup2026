"""Where the best blend loses on val and which candidate signals it under-uses.
For each candidate attribute: within-feed blend rank decile x attribute -> contact rate. If at the same decile the rate with the
attribute differs from the rate without it, the blend under-uses the signal (lift_pp = weighted rate gap, top2 = top two deciles).
Feed segments: mean NDCG and share of the total NDCG loss. Model pairs: per-feed NDCG difference by segment.
python err_probe.py > logs/err_probe.json
"""

import json
import sys

import numpy as np

from blend import combine, evaluate
from train_nn import RUNS, Split

BASE = [
    ("ftval_lagc2_s0", 1),
    ("ftval_lagc2_s1", 1),
    ("ftval_t4c4_s0", 1),
    ("ftval_t4c4_s1", 1),
    ("seed102_lag/snapshots/c3", 2),
]
PAIRS = [
    ("seed103_ssl/snapshots/c1", "seed102_lag/snapshots/c1"),
    ("seed103_ssl/snapshots/c1", "seed101_lag/snapshots/c1"),
    ("ftval_sslc1_s1", "ftval_lagc2_s1"),
]
log = lambda *a: print(*a, file=sys.stderr, flush=True)

va = Split("val", stats=True)
nf = len(va)
y = np.asarray(va.a["c_y"]).astype(np.float64)
fid = np.repeat(np.arange(nf), va.n_cand)
st = np.asarray(va.st).astype(np.float64)
c_item, h_item = np.asarray(va.a["c_item"]), np.asarray(va.a["h_item"])
c_emb, h_emb = np.asarray(va.a["c_emb"]), np.asarray(va.a["h_emb"])
c_cat, h_cat = np.asarray(va.a["c_cat"]), np.asarray(va.a["h_cat"])
h_et = np.asarray(va.a["h_et"])
users = np.asarray(va.a["user_id"])
E = np.asarray(va.emb).astype(np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-6
vkey = np.ascontiguousarray(np.asarray(va.emb)).view(np.dtype((np.void, 128))).ravel()
_, vid = np.unique(vkey, return_inverse=True)
log("loaded")

tot, _ = combine(va, "val", BASE, True)
res, nd = evaluate(va, tot)
log("blend", res)


def rank_pct(s):
    r = np.empty(len(s))
    for i in range(nf):
        a, b = va.c_off[i], va.c_off[i + 1]
        r[a:b] = s[a:b].argsort(kind="stable").argsort() / max(b - a - 1, 1)
    return r


rp = rank_pct(tot)
dec = np.minimum((rp * 10).astype(int), 9)

# candidate attributes
n = len(y)
rep_any = np.zeros(n, bool)
rep_et = np.zeros(n, np.int8)
rep_age = np.full(n, -1)
dup_hist = np.zeros(n, bool)
dup_feed = np.zeros(n, bool)
cat_last = np.zeros(n, bool)
cat_top10 = np.zeros(n, bool)
cat_any = np.zeros(n, bool)
cos5 = np.zeros(n, np.float32)
cos_all = np.zeros(n, np.float32)
cos_ctc = np.full(n, -1.0, np.float32)
for i in range(nf):
    a, b = va.c_off[i], va.c_off[i + 1]
    ha, hb = va.h_off[i], va.h_off[i + 1]
    ci, he = c_item[a:b], h_item[ha:hb]
    if hb > ha:
        pos = {}
        for k, it in enumerate(he):
            pos.setdefault(int(it), k)
        for j, it in enumerate(ci):
            k = pos.get(int(it))
            if k is not None:
                rep_any[a + j] = True
                rep_et[a + j] = h_et[ha + k]
                rep_age[a + j] = k
        hv = vid[np.maximum(h_emb[ha:hb], 0)][h_emb[ha:hb] >= 0]
        cvv = vid[np.maximum(c_emb[a:b], 0)]
        dup_hist[a:b] = np.isin(cvv, hv) & (c_emb[a:b] >= 0) & ~rep_any[a:b]
        hc = h_cat[ha:hb]
        cat_last[a:b] = c_cat[a:b] == hc[0]
        vals, cnt = np.unique(hc[:10], return_counts=True)
        cat_top10[a:b] = c_cat[a:b] == vals[cnt.argmax()]
        cat_any[a:b] = np.isin(c_cat[a:b], hc)
        ok = h_emb[ha:hb] >= 0
        HV = E[h_emb[ha:hb][ok]]
        if len(HV):
            CV = E[np.maximum(c_emb[a:b], 0)]
            S = CV @ HV.T
            cos5[a:b] = S[:, :5].max(1)
            cos_all[a:b] = S.max(1)
            ctc = np.flatnonzero(np.isin(h_et[ha:hb][ok], [2, 3]))
            if len(ctc):
                cos_ctc[a:b] = S[:, ctc].max(1)
    cvv = vid[np.maximum(c_emb[a:b], 0)]
    u, inv, cnt = np.unique(cvv, return_inverse=True, return_counts=True)
    dup_feed[a:b] = (cnt[inv] > 1) & (c_emb[a:b] >= 0)
log("attrs")

attrs = {
    "rep_item_in_hist": rep_any,
    "dup_vec_hist_other_item": dup_hist,
    "dup_vec_in_feed": dup_feed,
    "no_emb": c_emb < 0,
    "cat_eq_last": cat_last,
    "cat_eq_top10": cat_top10,
    "cat_in_hist": cat_any,
    "cos5>0.9": cos5 > 0.9,
    "cos5>0.8": cos5 > 0.8,
    "cos5<0.3": cos5 < 0.3,
    "cos_all>0.95": cos_all > 0.95,
    "cos_ctc>0.9": cos_ctc > 0.9,
    "cold_train": st[:, 0] == 0,
    "hist_users=0": st[:, 16] == 0,
}
for e in range(1, 11):
    attrs[f"rep_et{e}"] = rep_et == e
for k in range(5):
    f = np.asarray(va.a["c_f"])[:, k]
    attrs[f"f{k + 1}_top10pct"] = f >= np.quantile(f, 0.9)
    attrs[f"f{k + 1}_bot10pct"] = f <= np.quantile(f, 0.1)


def lift(m):
    out = {
        "share": round(float(m.mean()), 5),
        "rate1": round(float(y[m].mean()), 5) if m.any() else None,
        "rate0": round(float(y[~m].mean()), 5),
        "pos_rank_pct1": round(float(rp[m & (y > 0)].mean()), 4)
        if (m & (y > 0)).any()
        else None,
    }
    g, w, gt = 0.0, 0.0, []
    for d in range(10):
        s1, s0 = m & (dec == d), ~m & (dec == d)
        if s1.sum() < 30 or s0.sum() < 30:
            gt.append(None)
            continue
        gap = y[s1].mean() - y[s0].mean()
        gt.append(round(float(gap) * 100, 3))
        g += gap * s1.sum()
        w += s1.sum()
    out["lift_pp"] = round(float(g / w) * 100, 3) if w else None
    out["by_decile_pp"] = gt
    return out


out = {
    "blend": res,
    "base_rate_by_decile_pp": [
        round(float(y[dec == d].mean()) * 100, 3) for d in range(10)
    ],
    "attrs": {k: lift(v) for k, v in attrs.items()},
}
log("lift")

# feed segments
nh = va.n_hist
npos = np.bincount(fid, weights=y, minlength=nf)
ncand = va.n_cand
coldsh = np.bincount(fid, weights=(st[:, 0] == 0).astype(float), minlength=nf) / ncand
loss = 1 - nd
uc = np.bincount(np.unique(users, return_inverse=True)[1])
ufe = uc[np.unique(users, return_inverse=True)[1]]
seg = {
    "hist=0": nh == 0,
    "hist 1-20": (nh >= 1) & (nh <= 20),
    "hist 21-100": (nh > 20) & (nh <= 100),
    "hist 101-255": (nh > 100) & (nh < 256),
    "hist=256": nh == 256,
    "npos=1": npos == 1,
    "npos=2": npos == 2,
    "npos>=3": npos >= 3,
    "ncand<=50": ncand <= 50,
    "ncand 51-100": (ncand > 50) & (ncand <= 100),
    "ncand>100": ncand > 100,
    "cold_share<0.2": coldsh < 0.2,
    "cold_share 0.2-0.5": (coldsh >= 0.2) & (coldsh < 0.5),
    "cold_share>=0.5": coldsh >= 0.5,
    "uid0": users == 0,
    "user_feeds_val=1": (ufe == 1) & (users != 0),
    "user_feeds_val>=2": (ufe >= 2) & (users != 0),
}
out["feed_segments"] = {
    k: {
        "share": round(float(m.mean()), 4),
        "ndcg": round(float(nd[m].mean()), 5),
        "loss_share": round(float(loss[m].sum() / loss.sum()), 4),
    }
    for k, m in seg.items()
}

# model pairs
pairs = {}
for a_, b_ in PAIRS:
    try:
        sa = np.load(f"{RUNS}/{a_}/val_scores.npy")
        sb = np.load(f"{RUNS}/{b_}/val_scores.npy")
    except FileNotFoundError as e:
        pairs[f"{a_} vs {b_}"] = str(e)
        continue
    na_, nb_ = evaluate(va, sa)[1], evaluate(va, sb)[1]
    d = na_ - nb_
    ra, rb = rank_pct(sa), rank_pct(sb)
    p = y > 0
    pr = {"all": [round(float(d.mean()), 5), round(float(d.std() / np.sqrt(nf)), 5)]}
    pr["segments"] = {
        k: [
            round(float(d[m].mean()), 5),
            round(float(d[m].std() / np.sqrt(max(m.sum(), 1))), 5),
        ]
        for k, m in seg.items()
    }
    pr["pos_rank_shift_by_attr"] = {
        k: round(float((ra - rb)[p & v].mean()), 4)
        for k, v in attrs.items()
        if (p & v).sum() >= 50
    }
    pr["neg_rank_shift_by_attr"] = {
        k: round(float((ra - rb)[~p & v].mean()), 4)
        for k, v in attrs.items()
        if (~p & v).sum() >= 50
    }
    pairs[f"{a_} vs {b_}"] = pr
out["pairs"] = pairs
print(json.dumps(out, ensure_ascii=False, indent=1))
