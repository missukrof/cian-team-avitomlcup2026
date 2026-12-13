"""07.11: z-term weight as a function of the feed's candidate count, on the best recipe (16 base lines with sub_leak weights + hm12 w1, eps 0.6, ext, k 0.3 x avg345).
Motivation (best_anatomy): losses sit in big feeds; max |z| in a feed grows with n (about sqrt(2 ln n)) while rank differences shrink as 1/n, so a constant eps
lets z dominate big feeds and rank dominate small ones. Variants: eps x (n/67)^alpha; eps x c / sqrt(2 ln n); with/without ext; k x (n/67)^beta.
Honest picks by halves; gain by n_cand bin. research_fable/eps_ncand.{log,json}. Read-only."""

import json, os, sys, time, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
from blend import RUNS, future_flags
from train_nn import Split

t0 = time.time()
OUT = {}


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
L += [(f"hm_fut2full_m30c3_s{i}", 1) for i in range(6)] + [
    (f"hm_fut2full_m33c3_s{i}", 1) for i in range(6)
]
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


A = (load_adj("leak3") + load_adj("leak4") + load_adj("leak5")) / 3
bE = np.load("research_fable/f5_bucket_ext_val.npy")
base_ctr = y.mean()
lift = np.zeros(19)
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
            lift[b] = KG[g] * (y[m].mean() / base_ctr - 1)
ext = lift[bE]
nc = va.n_cand[fidr].astype(np.float64)
TAB = {}


def rep(name, n, ref="ref"):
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
        f"{name:40s} {r['all']:.6f} / {r['early']:.6f} / {r['late']:.6f}"
        + (f"  d {r['d']:+.6f} (se {r['se']:.6f})" if "d" in r else "")
    )


def honest(tag, names):
    for pick, ev, nm in [
        (early_f, ~early_f, "early->late"),
        (~early_f, early_f, "late->early"),
    ]:
        best = max(names + ["ref"], key=lambda n: TAB[n][pick].mean())
        d = TAB[best][ev] - TAB["ref"][ev]
        log(
            f"  honest {tag} {nm}: pick [{best}], gain on other half vs ref {d.mean():+.6f} (se {d.std() / np.sqrt(ev.sum()):.6f})"
        )
        OUT[f"honest|{tag}|{nm}"] = {
            "pick": best,
            "d": round(float(d.mean()), 6),
            "se": round(float(d.std() / np.sqrt(ev.sum())), 6),
        }


rep("ref", ndcg(R + 0.6 * Z + corr + ext + 0.3 * A))
rep("ref no ext", ndcg(R + 0.6 * Z + corr + 0.3 * A))
names = []
for e0 in [0.6, 0.8, 1.0]:
    for al in [-0.1, -0.2, -0.25, -0.3, -0.4, -0.5]:
        nm = f"eps {e0} x (n/67)^{al}"
        names.append(nm)
        rep(nm, ndcg(R + e0 * (nc / 67.0) ** al * Z + corr + ext + 0.3 * A))
honest("power", names)
names2 = []
for c in [1.0, 1.5, 2.0, 2.5, 3.0]:
    nm = f"eps {c}/sqrt(2 ln n)"
    names2.append(nm)
    rep(nm, ndcg(R + c / np.sqrt(2 * np.log(nc)) * Z + corr + ext + 0.3 * A))
honest("sqrt-log", names2)
# interaction with k and ext at the best power point
names3 = []
for al in [-0.25, -0.3]:
    e = 0.6 * (nc / 67.0) ** al
    for be in [0.0, -0.25, 0.25]:
        for k0 in [0.25, 0.3, 0.35]:
            nm = f"eps0.6^{al}, k {k0} x (n/67)^{be}"
            names3.append(nm)
            rep(nm, ndcg(R + e * Z + corr + ext + k0 * (nc / 67.0) ** be * A))
    nm = f"eps0.6^{al}, no ext, k0.3"
    names3.append(nm)
    rep(nm, ndcg(R + e * Z + corr + 0.3 * A))
honest("k/ext at power", names3)
# gain by n_cand bin for the chosen variant
d = TAB["eps 0.6 x (n/67)^-0.25"] - TAB["ref"]
fnc = va.n_cand
OUT["gain_by_ncand"] = {
    b: round(float(d[m].mean()), 5)
    for b, m in [
        ("<=20", fnc <= 20),
        ("21-67", (fnc > 20) & (fnc <= 67)),
        (
            "68-200",
            (fnc > 67) & (fnc <= 200),
        ),
        (">200", fnc > 200),
    ]
}
log("gain by n_cand (alpha -0.25):", OUT["gain_by_ncand"])
# z scale facts: mean max |z| of the blend by n bin
mz = np.zeros(nf)
np.maximum.at(mz, fidr, np.abs(Z))
OUT["max_abs_z_by_ncand"] = {
    b: round(float(mz[m].mean()), 3)
    for b, m in [
        ("<=20", fnc <= 20),
        ("21-67", (fnc > 20) & (fnc <= 67)),
        ("68-200", (fnc > 67) & (fnc <= 200)),
        (">200", fnc > 200),
    ]
}
log("mean max|z| of blend by n_cand:", OUT["max_abs_z_by_ncand"])
json.dump(OUT, open("research_fable/eps_ncand.json", "w"), indent=1)
log("done")
