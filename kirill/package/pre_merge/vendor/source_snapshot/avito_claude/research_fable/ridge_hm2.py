"""08.11: the honest horizon on the new composition (16 base + hm12 w1 + h37 w6; hm lines are already honest). Model adjustment leak4hm (main session,
research_claude/adj: v4 on val features with the future truncated to a horizon drawn as in test, coverage 0.087) instead of the full a345.
Grid eps x k under the honest adjustment vs the no-model base; what the private file should use. research_fable/ridge_hm2.{log,json}. Read-only."""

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
H12 = [(f"hm_fut2full_m{m}c3_s{i}", 1) for m in (30, 33) for i in range(6)]
H37 = [(f"hm_fut2full_m37c3_s{i}", 6) for i in range(6)]


def comb(lines):
    R, Z, WS = 0.0, 0.0, 0.0
    for n, w in lines:
        r, z = rank_z(np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64))
        R = R + w * r
        Z = Z + w * z
        WS += w
    return R / WS, Z / WS


R, Z = comb(L + H12 + H37)
Rp, Zp = comb(L + H12)
log("lines loaded")


def load_adj(d, V):
    av = np.load(f"{d}/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"{d}/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0), hv


a3, _ = load_adj("research_fable", "leak3")
a4, h4 = load_adj("research_fable", "leak4")
a5, _ = load_adj("research_fable", "leak5")
a345 = (a3 + a4 + a5) / 3
a4hm, h4hm = load_adj("research_claude/adj", "leak4hm")
log("coverage full", round(float(h4.mean()), 4), "honest", round(float(h4hm.mean()), 4))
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
        f"{name:52s} {r['all']:.6f} / {r['early']:.6f} / {r['late']:.6f}"
        + (f"  d {r['d']:+.6f} (se {r['se']:.6f})" if "d" in r else "")
    )


rep("new full: eps0.6 k0.3 a345", R + 0.6 * Z + corr + ext + 0.3 * a345)
rep("new no model: eps0.6", R + 0.6 * Z + corr + ext)
rep("new no model: eps0.45", R + 0.45 * Z + corr + ext)
rep("new no model: eps0.3", R + 0.3 * Z + corr + ext)
rep("new no model: eps0.05", R + 0.05 * Z + corr + ext)
rep("prev no model: eps0.6", Rp + 0.6 * Zp + corr + ext)
rep(
    "prev honest: eps0.6 k0.3 v4hm",
    Rp + 0.6 * Zp + corr + ext + 0.3 * a4hm,
    "prev no model: eps0.6",
)
rep(
    "new full a4 on honest-covered rows only, eps0.6 k0.3",
    R + 0.6 * Z + corr + ext + 0.3 * np.where(h4hm, a4, 0.0),
    "new no model: eps0.6",
)
names = []
for eps in [0.3, 0.45, 0.6, 0.8]:
    for k in [0.1, 0.15, 0.2, 0.25, 0.3, 0.4]:
        nm = f"new honest eps{eps} k{k} v4hm"
        names.append(nm)
        rep(nm, R + eps * Z + corr + ext + k * a4hm, "new no model: eps0.6")
for pick, ev, lab in [
    (early_f, ~early_f, "early->late"),
    (~early_f, early_f, "late->early"),
]:
    best = max(names, key=lambda n: TAB[n][pick].mean())
    d = TAB[best][ev] - TAB["new honest eps0.6 k0.3 v4hm"][ev]
    log(
        f"  honest pick {lab}: [{best}], vs eps0.6 k0.3 on other half {d.mean():+.6f} (se {d.std() / np.sqrt(ev.sum()):.6f})"
    )
    OUT[f"honest|{lab}"] = {
        "pick": best,
        "d": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(ev.sum())), 6),
    }
# no future flags either (private tail has none)
rep(
    "new honest eps0.6 k0.3, no flags",
    R + 0.6 * Z + ext + 0.3 * a4hm,
    "new honest eps0.6 k0.3 v4hm",
)
rep(
    "new honest eps0.6 k0.3, no flags, no ext",
    R + 0.6 * Z + 0.3 * a4hm,
    "new honest eps0.6 k0.3 v4hm",
)
json.dump(OUT, open("research_fable/ridge_hm2.json", "w"), indent=1)
log("done")
