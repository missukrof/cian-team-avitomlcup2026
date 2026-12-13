"""Simple scorers by feed segment against the best blend (val, future correction on).
1. NDCG of each simple scorer and of the blend inside each segment;
2. blend + w * rank(scorer) applied only inside the segment: w picked on one val time half, scored on the other (cross_gain over
   all val feeds, se), kept only if positive on the half where it was chosen.
python seg_simple.py > logs/seg_simple.json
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
va = Split("val", stats=True)
nf = len(va)
y = np.asarray(va.a["c_y"]).astype(np.float64)
fid = np.repeat(np.arange(nf), va.n_cand)
st = np.asarray(va.st).astype(np.float64)
c_emb, h_emb = np.asarray(va.a["c_emb"]), np.asarray(va.a["h_emb"])
c_cat, h_cat = np.asarray(va.a["c_cat"]), np.asarray(va.a["h_cat"])
cf = np.asarray(va.a["c_f"]).astype(np.float64)
E = np.asarray(va.emb).astype(np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-6
U = np.asarray(va.a["user_emb"]).astype(np.float32)
U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-6
n = len(y)
cos5 = np.zeros(n)
cosall = np.zeros(n)
catsh = np.zeros(n)
ucos = (E[np.maximum(c_emb, 0)] * U[fid]).sum(1)
for i in range(nf):
    a, b = va.c_off[i], va.c_off[i + 1]
    ha, hb = va.h_off[i], va.h_off[i + 1]
    if hb == ha:
        continue
    catsh[a:b] = (c_cat[a:b, None] == h_cat[None, ha:hb]).mean(1)
    he = h_emb[ha:hb]
    ok = he >= 0
    if ok.any():
        S = E[np.maximum(c_emb[a:b], 0)] @ E[he[ok]].T
        cos5[a:b] = S[:, :5].max(1)
        cosall[a:b] = S.max(1)
log("feats")
SC = {
    "pop_train_cand": st[:, 0],
    "pop_valtest_cand": st[:, 1] + st[:, 2],
    "train_pos": st[:, 3],
    "train_rate": st[:, 5],
    "hist_users": st[:, 16],
    "f1": cf[:, 0],
    "f2": cf[:, 1],
    "f3": cf[:, 2],
    "f4": cf[:, 3],
    "f5": cf[:, 4],
    "-f2": -cf[:, 1],
    "-f4": -cf[:, 3],
    "-f5": -cf[:, 4],
    "ucos": ucos,
    "cos5": cos5,
    "cos_all": cosall,
    "cat_share": catsh,
}
for e in range(6, 16):
    SC[f"hist_users_et{e - 5}"] = st[:, e]
R = {k: feed_rank(va, v + 1e-9 * np.arange(n) % 1e-6) for k, v in SC.items()}
tot, _ = combine(va, "val", BASE, True)
_, nd0 = evaluate(va, tot)
NDS = {k: evaluate(va, r)[1] for k, r in R.items()}
log("scorers")

nh, nc = va.n_hist, va.n_cand
users = np.asarray(va.a["user_id"])
coldsh = np.bincount(fid, weights=(st[:, 0] == 0).astype(float), minlength=nf) / nc
ts = np.asarray(va.a["timestamp"])
hour = ((ts + 3 * 3600) // 3600) % 24
dom = np.array(
    [
        np.bincount(
            c_cat[va.c_off[i] : va.c_off[i + 1]].astype(np.int64) & 127
        ).argmax()
        for i in range(nf)
    ]
)
ncat = np.array(
    [len(np.unique(c_cat[va.c_off[i] : va.c_off[i + 1]])) for i in range(nf)]
)
seg = {
    "all": np.ones(nf, bool),
    "hist=0": nh == 0,
    "hist 1-5": (nh >= 1) & (nh <= 5),
    "hist 6-20": (nh > 5) & (nh <= 20),
    "hist=256": nh == 256,
    "uid0": users == 0,
    "ncand<=10": nc <= 10,
    "ncand 11-30": (nc > 10) & (nc <= 30),
    "ncand 31-100": (nc > 30) & (nc <= 100),
    "ncand 101-200": (nc > 100) & (nc <= 200),
    "ncand>200": nc > 200,
    "cold>=0.5": coldsh >= 0.5,
    "cold<0.2": coldsh < 0.2,
    "night 0-6": hour < 7,
    "ncat=1": ncat == 1,
    "ncat>=10": ncat >= 10,
}
for c, k in zip(*np.unique(dom, return_counts=True)):
    if k >= 400:
        seg[f"domcat={c}"] = dom == c
early = ts < np.median(ts)
out = {"segments": {}}
for sname, m in seg.items():
    row = {"feeds": int(m.sum()), "blend": round(float(nd0[m].mean()), 5)}
    best = sorted(((float(NDS[k][m].mean()), k) for k in SC), reverse=True)[:4]
    row["best_simple"] = [[k, round(v, 5)] for v, k in best]
    if sname != "all":
        mix = {}
        for k in SC:
            nds = {}
            for w in [0.05, 0.1, 0.2, 0.5, 1.0, 3.0]:
                sc = tot + w * R[k]
                v = nd0.copy()
                for i in np.flatnonzero(m):
                    a, b = va.c_off[i], va.c_off[i + 1]
                    v[i] = ndcg_feed(sc[a:b], y[a:b])
                nds[w] = v
            be = max(nds, key=lambda w: nds[w][early & m].mean())
            bl = max(nds, key=lambda w: nds[w][~early & m].mean())
            d = np.zeros(nf)
            if nds[be][early & m].mean() > nd0[early & m].mean():
                d[~early] = nds[be][~early] - nd0[~early]
            if nds[bl][~early & m].mean() > nd0[~early & m].mean():
                d[early] = nds[bl][early] - nd0[early]
            mix[k] = (float(d.mean()), float(d.std() / np.sqrt(nf)), be, bl)
        top = sorted(mix.items(), key=lambda kv: -kv[1][0])[:3]
        row["mix_top"] = [
            [k, round(g, 6), round(s, 6), be, bl] for k, (g, s, be, bl) in top
        ]
    out["segments"][sname] = row
    log(sname, row)
print(json.dumps(out, indent=1))
