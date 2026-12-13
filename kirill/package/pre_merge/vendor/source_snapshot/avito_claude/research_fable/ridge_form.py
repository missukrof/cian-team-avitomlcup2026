"""07.11: form of the future-model adjustment on the ridge (base 16 lines, eps 0.5, ext buckets, avg(v3,v4,v5)).
(a) adjustment added to each line's raw score before rank and z (s_i + c x adj), then blend = mean(rank) + eps mean(z) (+ optional extra k x adj);
(b) tanh / clip of the adjustment with k grid; (c) ext bucket scale grid 0-3 at eps 0.5.
All / early / late, honest picks by halves vs the ridge candidate. research_fable/ridge_form.{log,json}. CPU 4 threads, read-only."""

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
S = []  # (score array, weight)
for k, w_ in W.items():
    for i in (0, 1):
        S.append(
            (np.load(f"{RUNS}/ftval_{k}_s{i}/val_scores.npy").astype(np.float64), w_)
        )
WS = sum(w for _, w in S)


def blend_rz(shift=None):
    R, Z = 0.0, 0.0
    for s, w in S:
        r, z = rank_z(s if shift is None else s + shift)
        R = R + w * r
        Z = Z + w * z
    return R / WS, Z / WS


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0), hv


a3, _ = load_adj("leak3")
a4, hv = load_adj("leak4")
a5, _ = load_adj("leak5")
a345 = (a3 + a4 + a5) / 3
log(
    "adj std on covered rows",
    round(float(a345[hv].std()), 4),
    "feed-level std of line scores (median over feeds)",
)
bE = np.load("research_fable/f5_bucket_ext_val.npy")
base_ctr = y.mean()
ext = np.zeros(len(y))
GB = {
    "<30m": [0, 1, 2],
    "30m-24h": [3, 4, 5, 6, 7, 8],
    "1-2d": [9, 10, 11],
    "2-4d": [12, 13, 14],
}
KG = {"<30m": 0.1, "30m-24h": 0.07, "1-2d": 0.1, "2-4d": 0.1}
for g, ks in GB.items():
    for b in ks:
        m = bE == b
        if m.sum() > 50:
            ext[m] = KG[g] * (y[m].mean() / base_ctr - 1)
TAB = {}
OUT = {}


def rep(name, s, ref="ref"):
    n = ndcg(s)
    TAB[name] = n
    r = {
        "all": round(float(n.mean()), 6),
        "early": round(float(n[early_f].mean()), 6),
        "late": round(float(n[~early_f].mean()), 6),
    }
    if ref in TAB and name != ref:
        d = n - TAB[ref]
        r["d"] = round(float(d.mean()), 6)
        r["se"] = round(float(d.std() / np.sqrt(nf)), 6)
    OUT[name] = r
    log(
        f"{name:52s} {r['all']:.6f} / {r['early']:.6f} / {r['late']:.6f}"
        + (f"  d {r['d']:+.6f} (se {r['se']:.6f})" if "d" in r else "")
    )


def honest(tag, names):
    for pick, ev, nm in [
        (early_f, ~early_f, "early->late"),
        (~early_f, early_f, "late->early"),
    ]:
        best = max(names, key=lambda n: TAB[n][pick].mean())
        d = TAB[best][ev] - TAB["ref"][ev]
        log(
            f"  honest {tag} {nm}: pick [{best}], gain on other half vs ref {d.mean():+.6f} (se {d.std() / np.sqrt(ev.sum()):.6f})"
        )
        OUT[f"honest|{tag}|{nm}"] = {
            "pick": best,
            "d": round(float(d.mean()), 6),
            "se": round(float(d.std() / np.sqrt(ev.sum())), 6),
        }


R0, Z0 = blend_rz()
base0 = R0 + 0.5 * Z0 + corr + ext
rep("ref", base0 + 0.25 * a345)
# feed-level spread of raw line scores, to relate c (logit units) to z units
s0 = S[10][0]
mu = np.bincount(fidr, weights=s0, minlength=nf) / va.n_cand
sd = np.sqrt(
    np.maximum(
        np.bincount(fidr, weights=s0 * s0, minlength=nf) / va.n_cand - mu * mu, 0
    )
)
log(
    "m17c3 s0 raw score: median feed std",
    round(float(np.median(sd)), 3),
    "p10/p90",
    round(float(np.percentile(sd, 10)), 3),
    round(float(np.percentile(sd, 90)), 3),
)
# (a) adjustment inside each line's raw score (before rank and z)
names = []
for c in [0.1, 0.2, 0.3, 0.5, 0.8]:
    R, Z = blend_rz(c * a345)
    for eps in [0.5]:
        for k in [0.0, 0.1, 0.2, 0.25]:
            nm = f"(a) inside c{c} | eps{eps} k{k}"
            names.append(nm)
            rep(nm, R + eps * Z + corr + ext + k * a345)
    nm = f"(a) inside c{c} | eps0.05 k0.0"
    names.append(nm)
    rep(nm, R + 0.05 * Z + corr + ext)
honest("(a) inside", names)
# (b) tanh / clip of the adjustment on the ridge
names = []
for T in [0.5, 1.0, 2.0]:
    for k in [0.2, 0.25, 0.3, 0.35, 0.45]:
        nm = f"(b) tanh T{T} k{k}"
        names.append(nm)
        rep(nm, base0 + k * T * np.tanh(a345 / T))
for C in [0.5, 1.0, 2.0]:
    for k in [0.2, 0.25, 0.3, 0.35]:
        nm = f"(b) clip C{C} k{k}"
        names.append(nm)
        rep(nm, base0 + k * np.clip(a345, -C, C))
for k in [0.2, 0.25, 0.3]:
    nm = f"(b) raw k{k}"
    names.append(nm)
    rep(nm, base0 + k * a345)
honest("(b) tanh/clip", names)
# (c) ext bucket scale on the ridge, with and without model
names = []
for es in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]:
    for k in [0.25]:
        nm = f"(c) ext x{es} k{k}"
        names.append(nm)
        rep(nm, R0 + 0.5 * Z0 + corr + es * ext + k * a345)
honest("(c) ext scale", names)
json.dump(OUT, open("research_fable/ridge_form.json", "w"), indent=1)
log("done")
