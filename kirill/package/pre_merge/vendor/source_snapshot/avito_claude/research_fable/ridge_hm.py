"""07.11: the ridge under the honest horizon. leak4hm (main session, research_claude/adj): leak4_A applied to val features where each feed's future is
truncated to a horizon drawn as in test (coverage 0.087 vs 0.263 full). Compare z05 and ridge recipes with full-future vs honest adjustment, k grid;
also the ridge with only the honest-covered rows adjusted. research_fable/ridge_hm.{log,json}. Read-only."""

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
R, Z = 0.0, 0.0
for k, w_ in W.items():
    for i in (0, 1):
        r, z = rank_z(
            np.load(f"{RUNS}/ftval_{k}_s{i}/val_scores.npy").astype(np.float64)
        )
        R = R + w_ * r
        Z = Z + w_ * z
R, Z = R / (2 * sum(W.values())), Z / (2 * sum(W.values()))


def load_adj(d, V):
    av = np.load(f"{d}/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"{d}/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0), hv


a3, h3 = load_adj("research_fable", "leak3")
a4, h4 = load_adj("research_fable", "leak4")
a5, _ = load_adj("research_fable", "leak5")
a345 = (a3 + a4 + a5) / 3
a34 = 0.5 * (a3 + a4)
a4hm, h4hm = load_adj("research_claude/adj", "leak4hm")
log(
    "coverage full v4",
    round(float(h4.mean()), 4),
    "honest leak4hm",
    round(float(h4hm.mean()), 4),
    "corr(a4hm, a4) on honest-covered",
    round(float(np.corrcoef(a4hm[h4hm], a4[h4hm])[0, 1]), 3),
)
log(
    "adj std covered: a4",
    round(float(a4[h4].std()), 4),
    "a4hm",
    round(float(a4hm[h4hm].std()), 4),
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
        f"{name:46s} {r['all']:.6f} / {r['early']:.6f} / {r['late']:.6f}"
        + (f"  d {r['d']:+.6f} (se {r['se']:.6f})" if "d" in r else "")
    )


# full-future references
rep("z05 full: eps0.05 ext k0.05 avg34", R + 0.05 * Z + corr + ext + 0.05 * a34)
rep("ridge full: eps0.5 ext k0.25 avg345", R + 0.5 * Z + corr + ext + 0.25 * a345)
rep("z05 full, v4 only k0.05", R + 0.05 * Z + corr + ext + 0.05 * a4)
rep("ridge full, v4 only k0.25", R + 0.5 * Z + corr + ext + 0.25 * a4)
# no-model references (what remains when the model adds nothing)
rep("z05 no model: eps0.05 ext", R + 0.05 * Z + corr + ext)
rep("ridge no model: eps0.5 ext", R + 0.5 * Z + corr + ext)
# honest horizon: model adjustment = a4hm (zero where no honest future)
for eps, ks in [
    (0.05, [0.03, 0.05, 0.07, 0.1, 0.14]),
    (0.35, [0.1, 0.15, 0.2, 0.25, 0.3]),
    (0.5, [0.15, 0.2, 0.25, 0.3, 0.35, 0.4]),
    (0.6, [0.2, 0.25, 0.3, 0.35, 0.4]),
]:
    for k in ks:
        rep(
            f"honest eps{eps} ext k{k} v4hm",
            R + eps * Z + corr + ext + k * a4hm,
            f"{'z05' if eps == 0.05 else 'ridge'} no model: eps{eps if eps == 0.05 else 0.5} ext",
        )
# full future but only on honest-covered rows (same rows, full-future adjustment): separates "fewer covered rows" from "worse features"
for eps, k in [(0.05, 0.05), (0.5, 0.25)]:
    rep(
        f"full a4 on honest-covered rows only eps{eps} k{k}",
        R + eps * Z + corr + ext + k * np.where(h4hm, a4, 0.0),
        f"{'z05' if eps == 0.05 else 'ridge'} no model: eps{eps if eps == 0.05 else 0.5} ext",
    )
# gain by horizon bucket of the feed is not available here (leak4hm drew horizons per feed; feed horizon not stored) - report by halves only
json.dump(OUT, open("research_fable/ridge_hm.json", "w"), indent=1)
log("done")
