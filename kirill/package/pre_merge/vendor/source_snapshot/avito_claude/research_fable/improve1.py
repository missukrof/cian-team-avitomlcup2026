"""06.11 after public 0.39053: where is the rest. On val, base = sub blend + ext buckets + 0.04 * avg(v3, v4) adjustment (the sent candidate).
(1) k by blend rank position (5 bins) and by segment (n_hist x cold share), fitted on one half, scored on the other, both directions.
(2) other users' later histories: the item appears in histories of later feeds (val + test, any user) - counts after vs before the row time,
    by event type; CTR lifts; OOF NDCG as bucket lifts on top of the sent candidate. research_fable/improve1.{log,json}. CPU, 4 threads."""

import json, os, sys, time

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import numpy as np
from blend import RUNS, feed_rank, future_flags
from train_nn import Split

t0 = time.time()
out = {}


def log(*a):
    print(*a, round(time.time() - t0), flush=True)


va = Split("val")
nf = len(va)
y = np.asarray(va.a["c_y"]).astype(np.float64)
ts = np.asarray(va.a["timestamp"]).astype(np.int64)
fh, fc, _ = future_flags(va)
corr = 10.0 * fh - 0.5 * fc
fidr = np.repeat(np.arange(nf), va.n_cand)
pos_in = np.arange(len(y)) - va.c_off[fidr]
disc = 1.0 / np.log2(pos_in + 2.0)
npos = np.bincount(fidr, weights=y, minlength=nf)
cd = np.cumsum(1.0 / np.log2(np.arange(2, va.n_cand.max() + 2)))
idcg = np.where(npos > 0, cd[np.maximum(npos.astype(int) - 1, 0)], 1.0)


def ndcg(s):
    o = np.lexsort((y, -s, fidr))
    return np.where(
        npos > 0, np.bincount(fidr, weights=y[o] * disc, minlength=nf) / idcg, 1.0
    )


def grp(runs):
    return sum(
        feed_rank(va, np.load(f"{RUNS}/{r}/val_scores.npy").astype(np.float64))
        for r in runs
    ) / len(runs)


W = {
    "lagc2": 2,
    "t4c4": 2,
    "n3ac2_lo": 2,
    "sslc3_lo": 2,
    "s103c4_lo": 2,
    "m17c3_lo": 4,
    "m24c2_lo": 4,
    "m28c3_lo": 2,
}
s_sub = (
    sum(grp([f"ftval_{k}_s0", f"ftval_{k}_s1"]) * w for k, w in W.items())
    / sum(W.values())
    + corr
)
early = ts < np.median(ts)
er = early[fidr]


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0), hv


a3, h3 = load_adj("leak3")
a4, h4 = load_adj("leak4")
adj = 0.5 * (a3 + a4)
hf = h3 | h4
bE = np.load("research_fable/f5_bucket_ext_val.npy")
base_ctr = y.mean()
ext = np.zeros(len(y))
G = {
    "<30m": [0, 1, 2],
    "30m-24h": [3, 4, 5, 6, 7, 8],
    "1-2d": [9, 10, 11],
    "2-4d": [12, 13, 14],
}
KG = {"<30m": 0.1, "30m-24h": 0.07, "1-2d": 0.1, "2-4d": 0.1}
for g, ks in G.items():
    for b in ks:
        m = bE == b
        if m.sum() > 50:
            ext[m] = KG[g] * (y[m].mean() / base_ctr - 1)
s_sent = s_sub + ext + 0.04 * adj
n_sent = ndcg(s_sent)
n_sub = ndcg(s_sub)


def rep(n, tag, ref=None):
    ref = n_sent if ref is None else ref
    d = n - ref
    r = {
        "all": round(float(n.mean()), 6),
        "early": round(float(n[early].mean()), 6),
        "late": round(float(n[~early].mean()), 6),
        "d": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(nf)), 6),
    }
    log(tag, json.dumps(r))
    return r


res = {"sub": rep(n_sub, "sub"), "sent": rep(n_sent, "sent (sub + ext + 0.04 avg)")}
# (1a) k by rank position of the base blend (sub + ext), 5 bins
o = np.lexsort((-(s_sub + ext), fidr))
rk = np.empty(len(y), np.int64)
rk[o] = np.arange(len(y)) - va.c_off[fidr[o]]
frac = rk / np.maximum(va.n_cand[fidr] - 1, 1)
rb = np.digitize(frac, [0.05, 0.15, 0.3, 0.6])
out["rank_bins_pos_share"] = [
    round(float(y[rb == b].sum() / y.sum()), 3) for b in range(5)
]
cs = (
    np.bincount(
        fidr, weights=np.load(f"{RUNS}/_cold_val.npy").astype(float), minlength=nf
    )
    / va.n_cand
)
sg = (np.digitize(va.n_hist, [21, 101]) * 3 + np.digitize(cs, [0.2, 0.5]))[
    fidr
]  # 9 segments
GRID = [0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.15]


def fit_k(groups, ng, fit_mask, tag):
    k = np.full(ng, 0.04)
    best = ndcg(s_sub + ext + k[groups] * adj)[fit_mask].mean()
    for it in range(2):
        for g in range(ng):
            for kk in GRID:
                k2 = k.copy()
                k2[g] = kk
                v = ndcg(s_sub + ext + k2[groups] * adj)[fit_mask].mean()
                if v > best + 1e-7:
                    best, k = v, k2
    n = ndcg(s_sub + ext + k[groups] * adj)
    r = {
        "k": k.round(3).tolist(),
        "fit": round(float(best), 6),
        "other": round(float(n[~fit_mask].mean()), 6),
        "sent_other": round(float(n_sent[~fit_mask].mean()), 6),
        "d_other": round(float((n - n_sent)[~fit_mask].mean()), 6),
        "d_other_se": round(
            float((n - n_sent)[~fit_mask].std() / np.sqrt((~fit_mask).sum())), 6
        ),
    }
    log(tag, json.dumps(r))
    return r


out["k_by_rank"] = {
    "fit_early": fit_k(rb, 5, early, "k by rank, fit early"),
    "fit_late": fit_k(rb, 5, ~early, "k by rank, fit late"),
}
out["k_by_segment"] = {
    "fit_early": fit_k(sg, 9, early, "k by segment, fit early"),
    "fit_late": fit_k(sg, 9, ~early, "k by segment, fit late"),
}
# (2) other users' later histories
te = Split("test")


def hist_events(sp):
    f_ts = np.asarray(sp.a["timestamp"]).astype(np.int64)
    h_item = np.asarray(sp.a["h_item"]).astype(np.int64)
    h_et = np.asarray(sp.a["h_et"]).astype(np.int64)
    f_of = np.repeat(np.arange(len(sp)), sp.n_hist)
    return h_item, f_ts[f_of], h_et, np.asarray(sp.a["user_id"])[f_of]


hi_v, ht_v, he_v, hu_v = hist_events(va)
hi_t, ht_t, he_t, hu_t = hist_events(te)
hi, ht, he = (
    np.concatenate([hi_v, hi_t]),
    np.concatenate([ht_v, ht_t]),
    np.concatenate([he_v, he_t]),
)
ets = np.unique(he)
out["event_types"] = ets.tolist()
log("history events", len(hi), "types", ets.tolist())
o = np.lexsort((ht, hi))
hi_s, ht_s, he_s = hi[o], ht[o], he[o]
key = (hi_s << 32) | ht_s
c_item = np.asarray(va.a["c_item"]).astype(np.int64)
c_ts = ts[fidr]


def cnt(lo_gap, hi_gap, et=None):
    if et is None:
        ks, ke = key, None
    else:
        m = he_s == et
        ks = key[m]
    a = np.searchsorted(ks, (c_item << 32) | (c_ts + lo_gap), side="left")
    b = np.searchsorted(ks, (c_item << 32) | (c_ts + hi_gap), side="right")
    return b - a


n_after_1d, n_after_4d, n_after_all = cnt(1, 86400), cnt(1, 4 * 86400), cnt(1, 10**7)
n_before_1d, n_before_all = cnt(-86400, -1), cnt(-(10**7), -1)
own_user = np.asarray(va.a["user_id"])[fidr]
out["later_hist"] = {}


def lifts_tab(v, bins, name):
    b = np.digitize(v, bins)
    t = {}
    for k in range(len(bins) + 1):
        m = b == k
        t[f"bin{k}"] = {
            "n": int(m.sum()),
            "share": round(float(m.mean()), 4),
            "ctr": round(float(y[m].mean()), 4) if m.any() else None,
            "lift": round(float(y[m].mean() / base_ctr - 1), 3) if m.any() else None,
        }
    out["later_hist"][name] = t
    log(name, json.dumps(t))
    return b


b_after1 = lifts_tab(n_after_1d, [1, 2, 4, 8], "n_after_1d")
b_after4 = lifts_tab(n_after_4d, [1, 2, 4, 8, 16], "n_after_4d")
b_before = lifts_tab(n_before_all, [1, 2, 4, 8, 16], "n_before_all")
ratio = (n_after_all + 0.5) / (n_before_all + 0.5)
b_ratio = lifts_tab(np.log2(ratio), [-3, -1, 0, 1, 3], "log2_after_before_ratio")
for et in ets:
    lifts_tab(cnt(1, 4 * 86400, et), [1, 2, 4], f"n_after_4d_et{et}")


# OOF bucket lifts on top of the sent candidate: n_after_4d x n_before_all (coarse), and the ratio bins
def oof_bucket(b, nb, ks, tag):
    def lf(mask):
        bs = y[mask].mean()
        return np.r_[
            [
                y[mask & (b == k)].mean() / bs - 1
                if (mask & (b == k)).sum() > 50
                else 0.0
                for k in range(nb)
            ],
            0.0,
        ]

    L_e, L_l = lf(er), lf(~er)
    oof = np.where(er, L_l[b], L_e[b])
    r = {}
    for k in ks:
        r[str(k)] = rep(ndcg(s_sent + k * oof), f"{tag} k {k}")
    return r


bb = np.minimum(b_after4, 3) * 4 + np.minimum(b_before, 3)
out["oof_after4_x_before"] = oof_bucket(
    bb, 16, [0.02, 0.05, 0.1, 0.15], "after4 x before (16) on sent"
)
out["oof_ratio"] = oof_bucket(
    b_ratio, 6, [0.02, 0.05, 0.1, 0.15], "ratio bins (6) on sent"
)
json.dump(out, open("research_fable/improve1.json", "w"), indent=1, ensure_ascii=False)
log("done")
