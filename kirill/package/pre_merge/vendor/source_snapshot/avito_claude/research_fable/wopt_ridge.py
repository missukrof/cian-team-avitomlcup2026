"""07.11: integer line-group weights 0..6 on the ridge (eps 0.5, k 0.25, avg(v3,v4,v5), ext buckets with OOF lifts by halves):
coordinate ascent on one half of val, score on the other half, both directions; groups = 8 base groups + M30 (seed130 c3 x8) [+ M33].
Also eps/k re-pick for the found weights. research_fable/wopt_ridge.{log,json}. CPU 4 threads, read-only."""

import json, os, sys, time, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
from blend import RUNS, future_flags
from train_nn import Split

t0 = time.time()


def log(*a):
    print(*a, f"[{time.time() - t0:.0f}s]", flush=True)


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
er = early_f[fidr]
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


def group(names):
    R, Z = 0.0, 0.0
    for n in names:
        r, z = rank_z(np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64))
        R = R + r
        Z = Z + z
    return R / len(names), Z / len(names)


names = [
    "lag",
    "main",
    "n3c2",
    "s103c3",
    "s103c4",
    "m17c3",
    "m24c2",
    "m28c3",
    "m30c3",
    "m33c3",
]
files = {
    "lag": ["ftval_lagc2_s0", "ftval_lagc2_s1"],
    "main": ["ftval_t4c4_s0", "ftval_t4c4_s1"],
    "n3c2": ["ftval_n3ac2_lo_s0", "ftval_n3ac2_lo_s1"],
    "s103c3": ["ftval_sslc3_lo_s0", "ftval_sslc3_lo_s1"],
    "s103c4": ["ftval_s103c4_lo_s0", "ftval_s103c4_lo_s1"],
    "m17c3": ["ftval_m17c3_lo_s0", "ftval_m17c3_lo_s1"],
    "m24c2": ["ftval_m24c2_lo_s0", "ftval_m24c2_lo_s1"],
    "m28c3": ["ftval_m28c3_lo_s0", "ftval_m28c3_lo_s1"],
    "m30c3": [
        f"ftval_m30c3_{x}"
        for x in [
            "lo_s0",
            "lo_s1",
            "lo_s2",
            "lo_s3",
            "lr2_s0",
            "lr2_s1",
            "ep2_s0",
            "ep2_s1",
        ]
    ],
    "m33c3": [f"ftval_m33c3_lo_s{i}" for i in range(8)],
}
GR = {}
GZ = {}
for k in names:
    GR[k], GZ[k] = group(files[k])
    log("group", k, "loaded")
R = np.stack([GR[k] for k in names])
Z = np.stack([GZ[k] for k in names])
del GR, GZ


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0)


a345 = (load_adj("leak3") + load_adj("leak4") + load_adj("leak5")) / 3
bE = np.load("research_fable/f5_bucket_ext_val.npy")
GB = {
    "<30m": [0, 1, 2],
    "30m-24h": [3, 4, 5, 6, 7, 8],
    "1-2d": [9, 10, 11],
    "2-4d": [12, 13, 14],
}
KG = {"<30m": 0.1, "30m-24h": 0.07, "1-2d": 0.1, "2-4d": 0.1}


def lifts(mask):
    bs = y[mask].mean()
    L = np.zeros(19)
    for g, ks in GB.items():
        for b in ks:
            m = mask & (bE == b)
            if m.sum() > 50:
                L[b] = KG[g] * (y[m].mean() / bs - 1)
    return L


L_e, L_l = lifts(er), lifts(~er)
ext_oof = np.where(er, L_l[bE], L_e[bE])
ext_full = np.zeros(len(y))
Lf = lifts(np.ones(len(y), bool))
ext_full = Lf[bE]
# weights: per line (group weight x number of lines in group), as in sub_leak.py where each of 2 seeds carries the group weight
NL = np.array([len(files[k]) for k in names], float)


def score(w, eps=0.5, k=0.25, ext=None):
    w = np.asarray(w, float) * NL
    s = (
        (w[:, None] * R).sum(0) / w.sum()
        + eps * (w[:, None] * Z).sum(0) / w.sum()
        + corr
        + (ext_oof if ext is None else ext)
        + k * a345
    )
    return ndcg(s)


OUT = {}
cand = [1, 1, 1, 1, 1, 2, 2, 1, 0, 0]  # ridge candidate (per-line weights)
all8 = [1, 1, 1, 1, 1, 2, 2, 1, 1, 0]  # + M30 w1
for nm, w in [
    ("cand", cand),
    ("cand+M30", all8),
    ("cand+M30+M33", [1, 1, 1, 1, 1, 2, 2, 1, 1, 1]),
]:
    for en, ex in [("oof", None), ("full", ext_full)]:
        n = score(w, ext=ex)
        OUT[f"{nm}_ext{en}"] = {
            "all": round(float(n.mean()), 6),
            "early": round(float(n[early_f].mean()), 6),
            "late": round(float(n[~early_f].mean()), 6),
        }
log("ref", json.dumps(OUT))


def ascent(fit_mask, w0, tag):
    w = list(w0)
    cur = score(w)[fit_mask].mean()
    improved = True
    it = 0
    while improved and it < 6:
        improved = False
        it += 1
        for i in range(len(w)):
            for c in range(0, 7):
                if c == w[i]:
                    continue
                w2 = list(w)
                w2[i] = c
                if sum(w2) == 0:
                    continue
                v = score(w2)[fit_mask].mean()
                if v > cur + 1e-6:
                    cur, w, improved = v, w2, True
        log(tag, "iter", it, w, round(float(cur), 6))
    return w, cur


res = {}
for start_name, w0 in [("from cand", cand), ("from cand+M30", all8)]:
    for fit_name, fit_mask in [("fit_early", early_f), ("fit_late", ~early_f)]:
        w, cur = ascent(fit_mask, w0, f"{start_name} {fit_name}")
        n = score(w)
        n_ref = score(w0)
        r = {
            "w": dict(zip(names, w)),
            "fit": round(float(cur), 6),
            "other": round(float(n[~fit_mask].mean()), 6),
            "ref_other": round(float(n_ref[~fit_mask].mean()), 6),
            "d_other": round(float((n - n_ref)[~fit_mask].mean()), 6),
            "d_other_se": round(
                float((n - n_ref)[~fit_mask].std() / np.sqrt((~fit_mask).sum())), 6
            ),
            "all": round(float(n.mean()), 6),
        }
        # eps/k re-pick for found weights on the fit half, scored on the other
        best = max(
            [(e, k) for e in [0.35, 0.5, 0.6] for k in [0.2, 0.25, 0.3]],
            key=lambda p: score(w, *p)[fit_mask].mean(),
        )
        n2 = score(w, *best)
        r["epsk_pick"] = best
        r["epsk_other"] = round(float(n2[~fit_mask].mean()), 6)
        r["epsk_d_other"] = round(float((n2 - n_ref)[~fit_mask].mean()), 6)
        res[f"{start_name}|{fit_name}"] = r
        log(json.dumps(r))
OUT["res"] = res
json.dump(
    OUT, open("research_fable/wopt_ridge.json", "w"), indent=1, ensure_ascii=False
)
log("done")
