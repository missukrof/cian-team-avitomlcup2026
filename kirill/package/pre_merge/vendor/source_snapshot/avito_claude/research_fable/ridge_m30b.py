"""07.11: wider weight grid of the new line sets on the ridge. Per-line weights in the units of sub_leak.py (base lines carry 1 or 2 each; the
main session's all8 w1 = M30 per-line weight 1). Sets: M30 (seed130 c3 x8), M33 (seed133 c3 x8), HM12 (horizon-matched lines with future features).
Grid eps {0.5, 0.6} x k {0.2, 0.25, 0.3}; honest picks by halves (per set and over all sets) vs the ridge candidate. research_fable/ridge_m30b.{log,json}."""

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


def group(names):
    R, Z = 0.0, 0.0
    for n in names:
        r, z = rank_z(np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64))
        R = R + r
        Z = Z + z
    return R / len(names), Z / len(names), len(names)


W = {
    "lagc2": 1,
    "t4c4": 1,
    "n3ac2_lo": 1,
    "sslc3_lo": 1,
    "s103c4_lo": 1,
    "m17c3_lo": 2,
    "m24c2_lo": 2,
    "m28c3_lo": 1,
}  # per-line weights as in sub_leak.py
BR, BZ, BW = 0.0, 0.0, 0.0
for k, w_ in W.items():
    r, z, n = group([f"ftval_{k}_s0", f"ftval_{k}_s1"])
    BR = BR + w_ * n * r
    BZ = BZ + w_ * n * z
    BW += w_ * n
log("base 16 lines loaded, weight sum", BW)
SETS = {
    "M30": [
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
    "M33": [f"ftval_m33c3_lo_s{i}" for i in range(8)],
    "HM12": [f"hm_fut2full_m30c3_s{i}" for i in range(6)]
    + [f"hm_fut2full_m33c3_s{i}" for i in range(6)],
}
G = {k: group(v) for k, v in SETS.items()}


def blend(cfg):
    R, Z, Wt = BR, BZ, BW
    for s, w in cfg.items():
        if w:
            r, z, n = G[s]
            R = R + w * n * r
            Z = Z + w * n * z
            Wt += w * n
    return R / Wt, Z / Wt


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0)


a345 = (load_adj("leak3") + load_adj("leak4") + load_adj("leak5")) / 3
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


def rep(name, s, ref=None):
    n = ndcg(s)
    TAB[name] = n
    r = {
        "all": round(float(n.mean()), 6),
        "early": round(float(n[early_f].mean()), 6),
        "late": round(float(n[~early_f].mean()), 6),
    }
    if ref is not None and ref in TAB:
        d = n - TAB[ref]
        r["d"] = round(float(d.mean()), 6)
        r["se"] = round(float(d.std() / np.sqrt(nf)), 6)
    OUT[name] = r
    log(
        f"{name:40s} {r['all']:.6f} / {r['early']:.6f} / {r['late']:.6f}"
        + (f"  d {r['d']:+.6f} (se {r['se']:.6f})" if "d" in r else "")
    )


REF = "ref ridge"
R0, Z0 = blend({})
rep(REF, R0 + 0.5 * Z0 + corr + ext + 0.25 * a345)
CFGS = {}
for w30 in [0, 1, 2]:
    for w33 in [0, 1, 2, 3]:
        for wh in [0, 1, 2]:
            if w30 == w33 == wh == 0:
                continue
            CFGS[f"M30 w{w30} M33 w{w33} HM12 w{wh}"] = {
                "M30": w30,
                "M33": w33,
                "HM12": wh,
            }
EPS = [0.5, 0.6]
KS = [0.2, 0.25, 0.3]
for cn, cfg in CFGS.items():
    R, Z = blend(cfg)
    names = []
    for eps in EPS:
        for k in KS:
            nm = f"{cn} | eps{eps} k{k}"
            names.append(nm)
            rep(nm, R + eps * Z + corr + ext + k * a345, REF)
    for pick, ev, nm in [
        (early_f, ~early_f, "early->late"),
        (~early_f, early_f, "late->early"),
    ]:
        best = max(names, key=lambda n: TAB[n][pick].mean())
        d = TAB[best][ev] - TAB[REF][ev]
        log(
            f"  honest {cn} {nm}: pick [{best}], gain on other half vs ref {d.mean():+.6f} (se {d.std() / np.sqrt(ev.sum()):.6f})"
        )
        OUT[f"honest|{cn}|{nm}"] = {
            "pick": best,
            "d": round(float(d.mean()), 6),
            "se": round(float(d.std() / np.sqrt(ev.sum())), 6),
        }
allnames = [n for n in TAB if " | eps" in n]
for pick, ev, nm in [
    (early_f, ~early_f, "early->late"),
    (~early_f, early_f, "late->early"),
]:
    best = max(allnames, key=lambda n: TAB[n][pick].mean())
    d = TAB[best][ev] - TAB[REF][ev]
    log(
        f"honest over all {nm}: pick [{best}], gain on other half vs ref {d.mean():+.6f} (se {d.std() / np.sqrt(ev.sum()):.6f})"
    )
    OUT[f"honest|ALL|{nm}"] = {
        "pick": best,
        "d": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(ev.sum())), 6),
    }
top = sorted(allnames, key=lambda n: -TAB[n].mean())[:12]
log("top 12 by val all:")
[
    log(
        f"  {n:40s} {TAB[n].mean():.6f} / {TAB[n][early_f].mean():.6f} / {TAB[n][~early_f].mean():.6f}"
    )
    for n in top
]
# both halves up among top: count
json.dump(OUT, open("research_fable/ridge_m30b.json", "w"), indent=1)
log("done")
