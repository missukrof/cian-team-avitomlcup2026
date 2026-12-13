"""07.11 morning: the public recipe (16 base + hm12 w1, eps 0.6, k 0.3, avg v3,v4,v5, ext; public 0.39409) plus the night's lines:
M36 (seed136 c3 x6), M35 (seed135 c3 x6), M34 (seed134 c3 x6), M33 (seed133 c3 x8), HMn (hm_fut2full m17c3/m24c2/m28c3 x4 each).
Grid eps {0.5,0.6,0.8} x k {0.25,0.3,0.35}; honest picks by halves per set and over all vs the public recipe. research_fable/ridge_m36.{log,json}."""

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
}
BR, BZ, BW = 0.0, 0.0, 0.0
for k, w_ in W.items():
    r, z, n = group([f"ftval_{k}_s0", f"ftval_{k}_s1"])
    BR = BR + w_ * n * r
    BZ = BZ + w_ * n * z
    BW += w_ * n
r, z, n = group(
    [f"hm_fut2full_m30c3_s{i}" for i in range(6)]
    + [f"hm_fut2full_m33c3_s{i}" for i in range(6)]
)
BR = BR + n * r
BZ = BZ + n * z
BW += n
log("base 16 + hm12 loaded, weight sum", BW)
SETS = {
    "M36": [f"ftval_m36c3_lo_s{i}" for i in range(6)],
    "M35": [f"ftval_m35c3_lo_s{i}" for i in range(6)],
    "M34": [f"ftval_m34c3_lo_s{i}" for i in range(6)],
    "M33": [f"ftval_m33c3_lo_s{i}" for i in range(8)],
    "HMn": [
        f"hm_fut2full_{m}_s{i}" for m in ["m17c3", "m24c2", "m28c3"] for i in range(4)
    ],
}
G = {k: group(v) for k, v in SETS.items()}
for k, (r, z, n) in G.items():
    log(f"set {k}: {n} lines, group alone ndcg {ndcg(r).mean():.6f}")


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
        f"{name:44s} {r['all']:.6f} / {r['early']:.6f} / {r['late']:.6f}"
        + (f"  d {r['d']:+.6f} (se {r['se']:.6f})" if "d" in r else "")
    )


REF = "ref public: base+hm12, eps0.6 k0.3"
R0, Z0 = blend({})
rep(REF, R0 + 0.6 * Z0 + corr + ext + 0.3 * a345)
CFGS = {
    "+M36 w1": {"M36": 1},
    "+M36 w2": {"M36": 2},
    "+M36 w3": {"M36": 3},
    "+M35 w1": {"M35": 1},
    "+M34 w1": {"M34": 1},
    "+M33 w1": {"M33": 1},
    "+HMn w1": {"HMn": 1},
    "+M36 w1 +M33 w1": {"M36": 1, "M33": 1},
    "+M36 w2 +M33 w1": {"M36": 2, "M33": 1},
    "+M36 w1 +HMn w1": {"M36": 1, "HMn": 1},
    "+M36 w1 +M33 w1 +HMn w1": {"M36": 1, "M33": 1, "HMn": 1},
    "+M36 w2 +M33 w1 +HMn w1": {"M36": 2, "M33": 1, "HMn": 1},
    "+M36 w1 +M35 w1 +M33 w1": {"M36": 1, "M35": 1, "M33": 1},
    "+M36 w1 +M35 w1 +M34 w1 +M33 w1 +HMn w1": {
        "M36": 1,
        "M35": 1,
        "M34": 1,
        "M33": 1,
        "HMn": 1,
    },
}
EPS = [0.5, 0.6, 0.8]
KS = [0.25, 0.3, 0.35]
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
log("top 12:")
[
    log(
        f"  {n:44s} {TAB[n].mean():.6f} / {TAB[n][early_f].mean():.6f} / {TAB[n][~early_f].mean():.6f}"
    )
    for n in top
]
json.dump(OUT, open("research_fable/ridge_m36.json", "w"), indent=1)
log("done")
