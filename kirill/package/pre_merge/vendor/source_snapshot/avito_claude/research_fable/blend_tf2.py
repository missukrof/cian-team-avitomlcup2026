"""06.11 late: (a) k of the future-model adjustment scaled by feed length: k x (n_cand / median)^alpha (a fixed k in rank units moves fewer positions in short feeds);
(b) v5 in the average (v3, v4, v5) at eps 0.05; (c) combos ext x1.25, k 0.06. Honest by halves vs the z05 candidate. research_fable/blend_tf2.{log,json}."""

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


early_f = ts < np.median(ts)
ncand = va.n_cand[fidr].astype(np.float64)
med = float(np.median(va.n_cand))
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
base = R + 0.05 * Z + corr


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0)


a3, a4, a5 = load_adj("leak3"), load_adj("leak4"), load_adj("leak5")
a34 = 0.5 * (a3 + a4)
a345 = (a3 + a4 + a5) / 3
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
out = {}
TAB = {}


def rep(name, s):
    n = ndcg(s)
    TAB[name] = n
    r = {
        "all": round(float(n.mean()), 6),
        "early": round(float(n[early_f].mean()), 6),
        "late": round(float(n[~early_f].mean()), 6),
    }
    out[name] = r
    print(name, json.dumps(r), flush=True)


def honest(prefix, names, ref):
    for pick, ev, nm in [
        (early_f, ~early_f, "early->late"),
        (~early_f, early_f, "late->early"),
    ]:
        best = max(names, key=lambda n: TAB[n][pick].mean())
        d = TAB[best][ev] - TAB[ref][ev]
        print(
            f"  honest {prefix} {nm}: pick {best}, gain on other half {d.mean():+.6f} (se {d.std() / np.sqrt(ev.sum()):.6f})",
            flush=True,
        )


rep("ref_z05", base + ext + 0.05 * a34)
print(
    "n_cand median",
    med,
    "quartiles",
    np.percentile(va.n_cand, [10, 25, 75, 90]).tolist(),
    flush=True,
)
names = []
for al in [-1.0, -0.5, 0.5, 1.0]:
    sc = (ncand / med) ** al
    for k in [0.04, 0.05, 0.06]:
        nm = f"ncand_a{al}_k{k}"
        names.append(nm)
        rep(nm, base + ext + k * sc * a34)
honest("ncand", names, "ref_z05")
# the same scaling for the ext buckets (both corrections in rank units)
names = []
for al in [-0.5, 0.5]:
    sc = (ncand / med) ** al
    nm = f"ncand_both_a{al}"
    names.append(nm)
    rep(nm, base + sc * (ext + 0.05 * a34))
honest("ncand_both", names, "ref_z05")
names = []
for k in [0.04, 0.05, 0.06]:
    nm = f"avg345_k{k}"
    names.append(nm)
    rep(nm, base + ext + k * a345)
    nm = f"v5_k{k}"
    names.append(nm)
    rep(nm, base + ext + k * a5)
honest("avg345/v5", names, "ref_z05")
names = []
for exs in [1.0, 1.25]:
    for k in [0.05, 0.06]:
        nm = f"ext{exs}_k{k}"
        names.append(nm)
        rep(nm, base + exs * ext + k * a34)
honest("combo", names, "ref_z05")
json.dump(out, open("research_fable/blend_tf2.json", "w"), indent=1)
print("done", flush=True)
