"""Where the best blend loses NDCG on val: per-feed NDCG of the public candidate (rep_c2c3lo2, with the later-feed correction)
and of the lag-only blend, by segment (history length, feed length, cold share, user seen in train, positive found in own history),
with each segment's share of val feeds, of the total loss sum(1 - ndcg), and of test feeds. Then candidate-level: positive rate and
mean within-feed rank of candidates by the type of their last event in the user's own history; and a check of a post-hoc boost of
own-history candidates. Writes logs/headroom.json."""

import json
import time

import numpy as np

import blend as B
from train_nn import Split, ndcg_feed

t0 = time.time()
NETS = [
    ("ftval_lagc2_s0", 1),
    ("ftval_lagc2_s1", 1),
    ("ftval_t4c4_s0", 1),
    ("ftval_t4c4_s1", 1),
]
BEST = NETS + [
    ("ftval_sslc2_lo_s0", 1),
    ("ftval_sslc2_lo_s1", 1),
    ("ftval_sslc3_lo_s0", 2),
    ("ftval_sslc3_lo_s1", 2),
]
va, te, tr = Split("val"), Split("test"), Split("train")
sb, _ = B.combine(va, "val", BEST, True)
sl, _ = B.combine(va, "val", NETS, True)
y = np.asarray(va.a["c_y"]).astype(np.float64)
nd_b = np.array(
    [
        ndcg_feed(sb[va.c_off[i] : va.c_off[i + 1]], y[va.c_off[i] : va.c_off[i + 1]])
        for i in range(len(va))
    ]
)
nd_l = np.array(
    [
        ndcg_feed(sl[va.c_off[i] : va.c_off[i + 1]], y[va.c_off[i] : va.c_off[i + 1]])
        for i in range(len(va))
    ]
)
print(
    "blends",
    round(nd_b.mean(), 5),
    round(nd_l.mean(), 5),
    round(time.time() - t0),
    flush=True,
)

known = np.unique(
    np.concatenate(
        [np.unique(np.asarray(tr.a["c_item"])), np.unique(np.asarray(tr.a["h_item"]))]
    )
)
train_users = np.unique(np.asarray(tr.a["user_id"]))
print("known items", len(known), round(time.time() - t0), flush=True)


def feed_feats(sp, labels):
    n = len(sp)
    ci = np.asarray(sp.a["c_item"])
    cold = ~np.isin(ci, known)
    cold_share = np.add.reduceat(cold.astype(np.float64), sp.c_off[:-1]) / np.maximum(
        sp.n_cand, 1
    )
    u = np.asarray(sp.a["user_id"])
    f = {
        "n_hist": sp.n_hist,
        "n_cand": sp.n_cand,
        "cold_share": cold_share,
        "user_in_train": np.isin(u, train_users) & (u != 0),
        "uid0": u == 0,
    }
    in_own = np.zeros(len(ci), bool)
    hi = np.asarray(sp.a["h_item"])
    for i in range(n):
        h = hi[sp.h_off[i] : sp.h_off[i + 1]]
        if len(h):
            cs = slice(sp.c_off[i], sp.c_off[i + 1])
            in_own[cs] = np.isin(ci[cs], h)
    f["own_hist_cand_share"] = np.add.reduceat(
        in_own.astype(np.float64), sp.c_off[:-1]
    ) / np.maximum(sp.n_cand, 1)
    if labels:
        yy = np.asarray(sp.a["c_y"]) > 0
        f["pos_in_own_hist"] = (
            np.add.reduceat((yy & in_own).astype(np.int64), sp.c_off[:-1]) > 0
        )
        f["pos_cold"] = np.add.reduceat((yy & cold).astype(np.int64), sp.c_off[:-1]) > 0
        f["n_pos"] = np.add.reduceat(yy.astype(np.int64), sp.c_off[:-1])
    return f, in_own, cold


fv, own_v, cold_v = feed_feats(va, True)
ft, own_t, cold_t = feed_feats(te, False)
print("feats", round(time.time() - t0), flush=True)
SEG = {
    "n_hist": [0, 1, 6, 21, 101, 10**9],
    "n_cand": [0, 21, 51, 101, 201, 10**9],
    "cold_share": [0, 1e-9, 0.25, 0.5, 0.75, 1.01],
    "own_hist_cand_share": [0, 1e-9, 0.05, 0.2, 1.01],
}
out = {"val_best": nd_b.mean(), "val_lag": nd_l.mean(), "segments": {}}
loss = (1 - nd_b).sum()
for k, edges in SEG.items():
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (fv[k] >= a) & (fv[k] < b)
        mt = (ft[k] >= a) & (ft[k] < b)
        if a == 0 and b <= 1e-9 + 1e-12:
            m, mt = fv[k] == 0, ft[k] == 0
        rows.append(
            {
                "range": [a, b],
                "val_share": round(m.mean(), 4),
                "test_share": round(mt.mean(), 4),
                "ndcg_best": round(nd_b[m].mean(), 5) if m.any() else None,
                "best_minus_lag": round((nd_b[m] - nd_l[m]).mean(), 5)
                if m.any()
                else None,
                "loss_share": round((1 - nd_b[m]).sum() / loss, 4),
            }
        )
    out["segments"][k] = rows
for k in ["user_in_train", "uid0", "pos_in_own_hist", "pos_cold"]:
    rows = []
    for v in [False, True]:
        m = fv[k] == v
        r = {
            "value": v,
            "val_share": round(m.mean(), 4),
            "ndcg_best": round(nd_b[m].mean(), 5),
            "best_minus_lag": round((nd_b[m] - nd_l[m]).mean(), 5),
            "loss_share": round((1 - nd_b[m]).sum() / loss, 4),
        }
        if k in ft:
            r["test_share"] = round((ft[k] == v).mean(), 4)
        rows.append(r)
    out["segments"][k] = rows

# candidate level: last own-history event type of the candidate
yv = np.asarray(va.a["c_y"]) > 0
ci = np.asarray(va.a["c_item"])
hi, he = np.asarray(va.a["h_item"]), np.asarray(va.a["h_et"])
last_et = np.full(len(ci), -1, np.int16)
n_occ = np.zeros(len(ci), np.int32)
for i in range(len(va)):
    h = hi[va.h_off[i] : va.h_off[i + 1]]
    if not len(h):
        continue
    e = he[va.h_off[i] : va.h_off[i + 1]]
    cs = slice(va.c_off[i], va.c_off[i + 1])
    first = {}
    for j in range(
        len(h) - 1, -1, -1
    ):  # index 0 = most recent, keep the most recent occurrence
        first[int(h[j])] = int(e[j])
    cnt = {}
    for x in h.tolist():
        cnt[x] = cnt.get(x, 0) + 1
    items = ci[cs].tolist()
    last_et[cs] = [first.get(x, -1) for x in items]
    n_occ[cs] = [cnt.get(x, 0) for x in items]
rk = B.feed_rank(va, sb)  # within-feed rank in [0, 1], 1 = top
cand = []
for t in sorted(set(last_et.tolist())):
    m = last_et == t
    cand.append(
        {
            "last_et": t,
            "n": int(m.sum()),
            "pos_rate": round(yv[m].mean(), 4),
            "mean_rank_all": round(rk[m].mean(), 4),
            "mean_rank_pos": round(rk[m & yv].mean(), 4) if (m & yv).any() else None,
            "mean_rank_neg": round(rk[m & ~yv].mean(), 4),
        }
    )
out["cand_by_last_own_event_type"] = cand
occ = []
for a, b in [(0, 1), (1, 2), (2, 3), (3, 6), (6, 10**6)]:
    m = (n_occ >= a) & (n_occ < b)
    occ.append(
        {
            "n_occ": [a, b],
            "n": int(m.sum()),
            "pos_rate": round(yv[m].mean(), 4),
            "mean_rank_pos": round(rk[m & yv].mean(), 4) if (m & yv).any() else None,
        }
    )
out["cand_by_n_occ_in_own_hist"] = occ
# post-hoc boost of own-history candidates per last event type
boost = {}
for t in sorted(set(last_et.tolist()) - {-1}):
    for a in [-0.3, -0.1, 0.1, 0.3]:
        s2 = rk + a * (last_et == t)
        boost[f"et{t}_{a}"] = round(
            B.evaluate(va, s2)[0]["val_all"] - B.evaluate(va, rk)[0]["val_all"], 5
        )
out["boost_own_hist_by_type"] = boost
json.dump(out, open("logs/headroom.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float)[:6000])
print("done", round(time.time() - t0))
