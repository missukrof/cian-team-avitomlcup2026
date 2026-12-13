"""07.11: the submission history on val by segments. Stages: S0 best 6 lines (l4_m17c3x2_best) -> S1 + m24c2 x2 + m28c3 -> S2 + f5 6 buckets k 0.07 (public 0.38910)
-> S3 ext 18 buckets -> S4 + model avg(v3,v4) k 0.04 (public 0.39053) -> S5 + z 0.05, k 0.05 (candidate z05) -> S6 avg(v3,v4,v5) k 0.06.
Per-feed NDCG; deltas between consecutive stages and S0 -> S6 by: val day, history length, feed cold share, number of candidates, positives per feed,
cold positives; share of feeds improved / worsened. research_fable/history_segments.{log,json}."""

import json, os, sys, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
from blend import RUNS, future_flags
from train_nn import Split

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


RZ = {
    k: [
        rank_z(np.load(f"{RUNS}/ftval_{k}_s{i}/val_scores.npy").astype(np.float64))
        for i in (0, 1)
    ]
    for k in [
        "lagc2",
        "t4c4",
        "n3ac2_lo",
        "sslc3_lo",
        "s103c4_lo",
        "m17c3_lo",
        "m24c2_lo",
        "m28c3_lo",
    ]
}


def blend(W, eps):
    tot = sum(w_ * (r + eps * z) for k, w_ in W.items() for r, z in RZ[k])
    return tot / (2 * sum(W.values())) + corr


W0 = {
    "lagc2": 1,
    "t4c4": 1,
    "n3ac2_lo": 1,
    "sslc3_lo": 1,
    "s103c4_lo": 1,
    "m17c3_lo": 2,
}
W1 = {
    "lagc2": 2,
    "t4c4": 2,
    "n3ac2_lo": 2,
    "sslc3_lo": 2,
    "s103c4_lo": 2,
    "m17c3_lo": 4,
    "m24c2_lo": 4,
    "m28c3_lo": 2,
}


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0)


a3, a4, a5 = load_adj("leak3"), load_adj("leak4"), load_adj("leak5")
lift6 = np.r_[json.load(open("research_claude/f5_leak_g1800.json"))["lift"], 0.0]
bv6 = np.load("research_claude/f5_bucket_val_g1800.npy")
f5c = lift6[bv6]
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
S = {}
S["S0 best 6 lines"] = ndcg(blend(W0, 1e-7))
S["S1 + m24c2 x2, m28c3"] = ndcg(blend(W1, 1e-7))
S["S2 + f5 6b k0.07 (pub 0.38910)"] = ndcg(blend(W1, 1e-7) + 0.07 * f5c)
S["S3 ext 18b"] = ndcg(blend(W1, 1e-7) + ext)
S["S4 + avg34 k0.04 (pub 0.39053)"] = ndcg(
    blend(W1, 1e-7) + ext + 0.04 * 0.5 * (a3 + a4)
)
S["S5 z0.05 k0.05"] = ndcg(blend(W1, 0.05) + ext + 0.05 * 0.5 * (a3 + a4))
S["S6 avg345 k0.06"] = ndcg(blend(W1, 0.05) + ext + 0.06 * (a3 + a4 + a5) / 3)
names = list(S)
out = {"overall": {n: round(float(S[n].mean()), 6) for n in names}}
print("overall", json.dumps(out["overall"]), flush=True)
cold = np.load("runs/_cold_val.npy").astype(bool)
cs = np.bincount(fidr, weights=cold.astype(float), minlength=nf) / va.n_cand
coldpos = np.bincount(fidr, weights=(cold & (y > 0)).astype(float), minlength=nf) > 0
nh = np.asarray(va.n_hist)
nc = va.n_cand
early = ts < np.median(ts)
SEG = {
    "day A (early)": early,
    "day B (late)": ~early,
    "hist <= 20": nh <= 20,
    "hist 21-100": (nh > 20) & (nh <= 100),
    "hist > 100": nh > 100,
    "cold share < 0.2": cs < 0.2,
    "cold 0.2-0.35": (cs >= 0.2) & (cs < 0.35),
    "cold 0.35-0.5": (cs >= 0.35) & (cs < 0.5),
    "cold >= 0.5": cs >= 0.5,
    "n_cand <= 20": nc <= 20,
    "n_cand 21-67": (nc > 20) & (nc <= 67),
    "n_cand 68-200": (nc > 67) & (nc <= 200),
    "n_cand > 200": nc > 200,
    "1 positive": npos == 1,
    "2-3 positives": (npos >= 2) & (npos <= 3),
    "4+ positives": npos >= 4,
    "no positives": npos == 0,
    "has cold positive": coldpos,
    "warm positives only": (~coldpos) & (npos > 0),
}
steps = [(names[i], names[i + 1]) for i in range(len(names) - 1)] + [
    (names[0], names[-1])
]
hdr = "segment | feeds | " + " | ".join(
    f"{b.split(' ')[0]}-{a.split(' ')[0]}" for a, b in steps
)
print(hdr, flush=True)
out["segments"] = {}
for sn, m in SEG.items():
    row = {}
    for a, b in steps:
        d = (S[b] - S[a])[m]
        row[f"{a.split(' ')[0]}->{b.split(' ')[0]}"] = {
            "d": round(float(d.mean()), 5),
            "se": round(float(d.std() / np.sqrt(max(m.sum(), 1))), 5),
            "up": round(float((d > 1e-9).mean()), 3),
            "down": round(float((d < -1e-9).mean()), 3),
        }
    out["segments"][sn] = {
        "feeds": int(m.sum()),
        "base": round(float(S[names[0]][m].mean()), 5),
        "steps": row,
    }
    print(
        f"{sn:22s} | {int(m.sum()):5d} | base {float(S[names[0]][m].mean()):.4f} | "
        + " | ".join(f"{v['d']:+.5f}" for v in row.values()),
        flush=True,
    )
# feeds improved / worsened overall per step
for a, b in steps:
    d = S[b] - S[a]
    print(
        f"{a.split(' ')[0]}->{b.split(' ')[0]}: mean {d.mean():+.5f} se {d.std() / np.sqrt(nf):.5f}, feeds up {(d > 1e-9).mean():.3f} down {(d < -1e-9).mean():.3f}, mean gain among up {d[d > 1e-9].mean():+.4f}, mean loss among down {d[d < -1e-9].mean():+.4f}",
        flush=True,
    )
json.dump(out, open("research_fable/history_segments.json", "w"), indent=1)
print("done", flush=True)
