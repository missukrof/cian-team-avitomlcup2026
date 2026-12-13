"""06.11 night: extended f5 bucket lifts estimated on TRAIN (v4 cache: positives + 30% negatives, weight 1/0.3 for negatives; continuous days like test)
vs lifts from val (two days with a gap). Buckets from cached columns: first next show >= 30 min (log_gap_next, dn_f5); the < 30 min buckets are not in the cache.
Honest val check: ext with val lifts from the other half vs ext with train lifts (same k by groups), on the z05 base and on sub."""

import json, os, sys, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
from blend import RUNS, future_flags
from train_nn import Split

z = np.load("research_fable/leak_feat_v4.npz")
X, yt = z["X"], z["y"]
wt = np.where(yt > 0, 1.0, 1 / 0.3)
gap = np.expm1(X[:, 5].astype(np.float64))
dn5 = X[:, 10].astype(np.float64)
GB = [1800, 6 * 3600, 86400, 2 * 86400, 4 * 86400]
gb = np.where(np.isnan(gap), -1, np.digitize(np.nan_to_num(gap, nan=0.0), GB))
sg = np.where(np.isnan(dn5), 2, np.where(dn5 > 0, 0, np.where(dn5 < 0, 1, 2)))
b_tr = np.where(gb >= 1, gb * 3 + sg, -1)
base_tr = np.average(yt, weights=wt)
L_tr = np.zeros(19)
share_tr = np.zeros(19)
for b in range(3, 18):
    m = b_tr == b
    if m.sum() > 500:
        L_tr[b] = np.average(yt[m], weights=wt[m]) / base_tr - 1
        share_tr[b] = wt[m].sum() / wt.sum()
names = [
    f"{g} {s}"
    for g in ["<30m", "30m-6h", "6-24h", "1-2d", "2-4d", ">4d"]
    for s in ["up", "down", "same"]
] + ["none"]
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


early_f = ts < np.median(ts)
early = early_f[fidr]
bE = np.load("research_fable/f5_bucket_ext_val.npy")
bE = np.where(bE < 0, 18, bE)
base_v = y.mean()
L_v = np.zeros(19)
for b in range(15):
    m = bE == b
    if m.sum() > 50:
        L_v[b] = y[m].mean() / base_v - 1
print("bucket: lift train / lift val (all) / share train / share val")
for b in range(3, 15):
    print(
        f"  {names[b]:12s} {L_tr[b]:+.2f} / {L_v[b]:+.2f} / {share_tr[b]:.4f} / {(bE == b).mean():.4f}",
        flush=True,
    )
print(
    "train base ctr",
    round(float(base_tr), 5),
    "val",
    round(float(base_v), 5),
    flush=True,
)
denom = np.maximum(va.n_cand - 1, 1)[fidr].astype(np.float64)


def rank_z(s):
    o = np.lexsort((pos_in, s, fidr))
    r = np.empty(len(s))
    r[o] = np.arange(len(s)) - va.c_off[fidr[o]]
    r = r / denom
    mu = np.bincount(fidr, weights=s, minlength=nf) / va.n_cand
    sd = (
        np.sqrt(
            np.maximum(
                np.bincount(fidr, weights=s * s, minlength=nf) / va.n_cand - mu * mu, 0
            )
        )
        + 1e-9
    )
    return r, (s - mu[fidr]) / sd[fidr]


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
R, Z = 0.0, 0.0
for k, w_ in W.items():
    for i in (0, 1):
        r, zz = rank_z(
            np.load(f"{RUNS}/ftval_{k}_s{i}/val_scores.npy").astype(np.float64)
        )
        R = R + w_ * r
        Z = Z + w_ * zz
R, Z = R / (2 * sum(W.values())), Z / (2 * sum(W.values()))


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0)


a34 = 0.5 * (load_adj("leak3") + load_adj("leak4"))
G = {
    "<30m": [0, 1, 2],
    "30m-24h": [3, 4, 5, 6, 7, 8],
    "1-2d": [9, 10, 11],
    "2-4d": [12, 13, 14],
}
KG = {"<30m": 0.1, "30m-24h": 0.07, "1-2d": 0.1, "2-4d": 0.1}
kb = np.zeros(19)
for g, ks in G.items():
    for b in ks:
        kb[b] = KG[g]


def lifts_val(mask):
    L = np.zeros(19)
    bs = y[mask].mean()
    for b in range(15):
        m = mask & (bE == b)
        if m.sum() > 50:
            L[b] = y[m].mean() / bs - 1
    return L


# ext variants: val-honest (lifts from other half), train lifts for buckets 3-14 (+ val lifts for <30m buckets 0-2 from other half), train lifts scaled
ext_vh = np.zeros(len(y))
ext_tr = np.zeros(len(y))
for fit, ev in [(early, ~early), (~early, early)]:
    Lv = lifts_val(fit)
    ext_vh[ev] = (kb * Lv)[bE[ev]]
    Lmix = L_tr.copy()
    Lmix[:3] = Lv[:3]
    ext_tr[ev] = (kb * Lmix)[bE[ev]]
out = {}
for bn, base in [
    ("z05 (eps 0.05, k 0.05)", R + 0.05 * Z + corr + 0.05 * a34),
    ("sub", R + 1e-7 * Z + corr),
]:
    n0 = ndcg(base)
    r0 = {
        "all": round(float(n0.mean()), 6),
        "early": round(float(n0[early_f].mean()), 6),
        "late": round(float(n0[~early_f].mean()), 6),
    }
    print(bn, "no ext", json.dumps(r0), flush=True)
    for nm, e in [
        ("val lifts (other half)", ext_vh),
        ("train lifts", ext_tr),
        ("train lifts x1.5", 1.5 * ext_tr),
        ("train lifts x2", 2 * ext_tr),
    ]:
        n = ndcg(base + e)
        d = n - n0
        r = {
            "all": round(float(n.mean()), 6),
            "early": round(float(n[early_f].mean()), 6),
            "late": round(float(n[~early_f].mean()), 6),
            "d": round(float(d.mean()), 6),
            "se": round(float(d.std() / np.sqrt(nf)), 6),
        }
        out[f"{bn}|{nm}"] = r
        print(bn, nm, json.dumps(r), flush=True)
json.dump(
    {"lift_train": L_tr.tolist(), "lift_val": L_v.tolist(), "res": out},
    open("research_fable/ext_train_lifts.json", "w"),
    indent=1,
)
print("done", flush=True)
