# per-feed correlation between model scores and prod position on train feeds -> look for a "shuffled" sub-population
import sys, os, json, time

sys.path.insert(0, "work/fresh_1113/src")
import numpy as np, torch
from nn import *

ck = torch.load(sys.argv[1], map_location="cuda")
a = ck["args"]
model = Ranker(
    a["d"],
    a["heads"],
    a["nh"],
    a["nc"],
    a["drop"],
    a["hmax"],
    not a["noself"],
    not a["nosim"],
    not a.get("nofeedctx", False),
).cuda()
model.load_state_dict(ck["model"])
tr = Split("train", "cuda", a["hmax"], emb_gpu=False)
rng = np.random.default_rng(5)
cand = np.flatnonzero(tr.M >= int(sys.argv[3]) if len(sys.argv) > 3 else tr.M >= 30)
ids = np.sort(rng.choice(cand, int(sys.argv[2]), replace=False))
P = predict(model, tr, budget=60000, bmax=512, ids=ids)


def rk(x):
    return x.argsort().argsort().astype(np.float64)


res = []
for i in ids:
    sl = slice(tr.coff[i], tr.coff[i + 1])
    pos = tr.pos[sl].astype(np.float64)
    y = tr.tg[sl]
    rp = rk(-pos)
    c_p = np.corrcoef(rk(P[sl, 1]), rp)[0, 1]
    c_c = np.corrcoef(rk(P[sl, 0]), rp)[0, 1]
    c_f1 = np.corrcoef(rk(tr.cf[sl, 0]), rp)[0, 1]
    lastc = pos[y > 0].max()
    res.append(
        (
            i,
            tr.M[i],
            tr.ts[i],
            c_p,
            c_c,
            c_f1,
            y.sum(),
            pos[y > 0].min(),
            lastc,
            pos.max(),
        )
    )
R = np.array(res)
np.save("work/fresh_1113/data/analyze_pos.npy", R)
for nm, j in [("pos-head", 3), ("click-head", 4), ("f1", 5)]:
    c = R[:, j]
    c = c[~np.isnan(c)]
    print(
        nm,
        "spearman with prod order: mean %.3f | quantiles" % c.mean(),
        np.quantile(c, [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]).round(3),
    )
c = R[:, 3]
h, e = np.histogram(c[~np.isnan(c)], bins=np.linspace(-0.5, 1, 31))
print("hist pos-head corr:")
print(" ".join(f"{a:.2f}:{b}" for a, b in zip(e[:-1], h)))
