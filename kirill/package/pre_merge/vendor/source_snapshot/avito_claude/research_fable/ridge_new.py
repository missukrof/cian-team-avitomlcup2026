"""07.11: the eps x k ridge re-run on the new line set (base 16 + seed133 c3 x8 w1 + hm12 w1, as in the main candidate): eps 0.35-1.0 x k 0.15-0.4,
ext scale 1, avg(v3,v4,v5); halves, honest picks vs the candidate point (0.5, 0.25); also pure z (no rank). research_fable/ridge_new.{log,json}."""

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


L = [
    (f"ftval_{k}_s{i}", w)
    for k, w in {
        "lagc2": 1,
        "t4c4": 1,
        "n3ac2_lo": 1,
        "sslc3_lo": 1,
        "s103c4_lo": 1,
        "m17c3_lo": 2,
        "m24c2_lo": 2,
        "m28c3_lo": 1,
    }.items()
    for i in (0, 1)
]
L += (
    [(f"ftval_m33c3_lo_s{i}", 1) for i in range(8)]
    + [(f"hm_fut2full_m30c3_s{i}", 1) for i in range(6)]
    + [(f"hm_fut2full_m33c3_s{i}", 1) for i in range(6)]
)
R, Z, WS = 0.0, 0.0, 0.0
for n, w in L:
    r, z = rank_z(np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64))
    R = R + w * r
    Z = Z + w * z
    WS += w
R, Z = R / WS, Z / WS
log("lines", len(L), "weight sum", WS)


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


def rep(name, s):
    n = ndcg(s)
    TAB[name] = n
    r = {
        "all": round(float(n.mean()), 6),
        "early": round(float(n[early_f].mean()), 6),
        "late": round(float(n[~early_f].mean()), 6),
    }
    if "ref" in TAB and name != "ref":
        d = n - TAB["ref"]
        r["d"] = round(float(d.mean()), 6)
        r["se"] = round(float(d.std() / np.sqrt(nf)), 6)
    OUT[name] = r
    log(
        f"{name:28s} {r['all']:.6f} / {r['early']:.6f} / {r['late']:.6f}"
        + (f"  d {r['d']:+.6f} (se {r['se']:.6f})" if "d" in r else "")
    )


rep("ref", R + 0.5 * Z + corr + ext + 0.25 * a345)
rep("no model eps0.5", R + 0.5 * Z + corr + ext)
rep("no model eps0.05", R + 0.05 * Z + corr + ext)
rep("z05 recipe k0.05", R + 0.05 * Z + corr + ext + 0.05 * a345)
names = []
for eps in [0.35, 0.5, 0.6, 0.8, 1.0, 1.5]:
    for k in [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]:
        nm = f"eps{eps} k{k}"
        names.append(nm)
        rep(nm, R + eps * Z + corr + ext + k * a345)
for k in [0.3, 0.4, 0.5, 0.6]:
    nm = f"pure z k{k}"
    names.append(nm)
    rep(nm, Z + corr + ext + k * a345)
for pick, ev, nm in [
    (early_f, ~early_f, "early->late"),
    (~early_f, early_f, "late->early"),
]:
    best = max(names, key=lambda n: TAB[n][pick].mean())
    d = TAB[best][ev] - TAB["ref"][ev]
    log(
        f"honest {nm}: pick [{best}], gain on other half vs ref {d.mean():+.6f} (se {d.std() / np.sqrt(ev.sum()):.6f})"
    )
    OUT[f"honest|{nm}"] = {
        "pick": best,
        "d": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(ev.sum())), 6),
    }
top = sorted(names, key=lambda n: -TAB[n].mean())[:8]
log("top 8:")
[
    log(
        f"  {n:20s} {TAB[n].mean():.6f} / {TAB[n][early_f].mean():.6f} / {TAB[n][~early_f].mean():.6f}"
    )
    for n in top
]
json.dump(OUT, open("research_fable/ridge_new.json", "w"), indent=1)
log("done")
