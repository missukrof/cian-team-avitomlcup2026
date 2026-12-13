"""Soft later-feed signal: for a feed with a later feed of the same user, the events of the later history that are newer than
this feed's own history ("after" events) show what the user did right after; candidates close in content / category to them.
Coverage on val and test, then blend + w * signal (cross-half on val).
python future_soft.py > logs/future_soft.json
"""

import json
import sys

import numpy as np

from blend import combine, evaluate
from train_nn import Split

BASE = [
    ("ftval_lagc2_s0", 1),
    ("ftval_lagc2_s1", 1),
    ("ftval_t4c4_s0", 1),
    ("ftval_t4c4_s1", 1),
    ("seed102_lag/snapshots/c3", 2),
]
log = lambda *a: print(*a, file=sys.stderr, flush=True)


def soft(sp):
    users = np.asarray(sp.a["user_id"])
    ts = np.asarray(sp.a["timestamp"])
    c_emb, h_emb = np.asarray(sp.a["c_emb"]), np.asarray(sp.a["h_emb"])
    c_cat, h_cat = np.asarray(sp.a["c_cat"]), np.asarray(sp.a["h_cat"])
    h_item, h_et = np.asarray(sp.a["h_item"]), np.asarray(sp.a["h_et"])
    E = np.asarray(sp.emb).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-6
    n = int(sp.c_off[-1])
    f = {
        "cos_after": np.zeros(n),
        "cat_after": np.zeros(n),
        "has_later": np.zeros(n, bool),
    }
    stat = {"feeds": len(sp), "with_later": 0, "after_events": []}
    order = np.argsort(users, kind="stable")
    us = users[order]
    starts = np.flatnonzero(np.r_[True, us[1:] != us[:-1]])
    ends = np.r_[starts[1:], len(order)]
    for a0, b0 in zip(starts, ends):
        if b0 - a0 < 2 or us[a0] == 0:
            continue
        fs = order[a0:b0]
        for g in fs:
            later = fs[ts[fs] > ts[g]]
            if not len(later):
                continue
            nxt = later[np.argmin(ts[later])]
            own = h_item[sp.h_off[g] : sp.h_off[g + 1]]
            lh = slice(sp.h_off[nxt], sp.h_off[nxt + 1])
            li = h_item[lh]
            if len(own):
                hit = np.flatnonzero(li == own[0])
                k = int(hit[0]) if len(hit) else len(li)
            else:
                k = len(li)
            stat["with_later"] += 1
            stat["after_events"].append(k)
            if k == 0:
                continue
            cs = slice(sp.c_off[g], sp.c_off[g + 1])
            f["has_later"][cs] = True
            he = h_emb[lh][:k]
            ok = he >= 0
            if ok.any():
                f["cos_after"][cs] = (E[np.maximum(c_emb[cs], 0)] @ E[he[ok]].T).max(1)
            f["cat_after"][cs] = (c_cat[cs][:, None] == h_cat[lh][:k][None, :]).mean(1)
    ae = np.array(stat["after_events"])
    stat["after_events"] = {
        "mean": float(ae.mean()) if len(ae) else 0,
        "share_zero": float((ae == 0).mean()) if len(ae) else 0,
    }
    return f, stat


va, te = Split("val"), Split("test")
fv, sv = soft(va)
ft, stt = soft(te)
out = {"val": sv, "test": stt}
log(out)
y = np.asarray(va.a["c_y"]).astype(np.float64)
tot, _ = combine(va, "val", BASE, True)
_, nd0 = evaluate(va, tot)
ts = np.asarray(va.a["timestamp"])
early = ts < np.median(ts)
m = fv["has_later"]
out["val_has_later_rate"] = [
    float(y[m].mean()) if m.any() else None,
    float(y[~m].mean()),
]
for k in ["cos_after", "cat_after"]:
    x = fv[k]
    if m.any():
        q = x[m] > np.quantile(x[m], 0.9)
        out[f"{k}_top10_rate"] = [float(y[m][q].mean()), float(y[m][~q].mean())]
    res = {}
    for w in [0.05, 0.1, 0.3, 1.0]:
        nd = evaluate(va, tot + w * x)[1]
        res[w] = [
            round(float(nd.mean() - nd0.mean()), 6),
            round(float(nd[early].mean() - nd0[early].mean()), 6),
            round(float(nd[~early].mean() - nd0[~early].mean()), 6),
        ]
    out[k] = res
print(json.dumps(out, indent=1))
