"""07.11: model variants under the ridge regime (eps 0.5): each adjustment scaled to v4 spread, k grid 0.15-0.35, alone and averaged; honest by halves vs the ridge candidate."""

import json, os, sys, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
from blend import RUNS, future_flags
from train_nn import Split

VERS = sys.argv[1:]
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
base = R + 0.5 * Z + corr + ext


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0), hv


a3, _ = load_adj("leak3")
a4, hv = load_adj("leak4")
a5, _ = load_adj("leak5")
a345 = (a3 + a4 + a5) / 3
s4 = a4[hv].std()
TAB = {}


def rep(name, s):
    n = ndcg(s)
    TAB[name] = n
    d = n - TAB["ref"] if "ref" in TAB else n * 0
    print(
        f"{name:40s} {n.mean():.6f} / {n[early_f].mean():.6f} / {n[~early_f].mean():.6f}"
        + (
            f"  d {d.mean():+.6f} (se {d.std() / np.sqrt(nf):.6f})"
            if name != "ref"
            else ""
        ),
        flush=True,
    )


rep("ref", base + 0.25 * a345)
for k in [0.2, 0.3]:
    rep(f"ref avg345 k{k}", base + k * a345)


def honest(names):
    for pick, ev, nm in [
        (early_f, ~early_f, "early->late"),
        (~early_f, early_f, "late->early"),
    ]:
        best = max(names, key=lambda n: TAB[n][pick].mean())
        d = TAB[best][ev] - TAB["ref"][ev]
        print(
            f"  honest {nm}: pick {best}, gain on other half vs ref {d.mean():+.6f} (se {d.std() / np.sqrt(ev.sum()):.6f})",
            flush=True,
        )


for V in VERS:
    a, h = load_adj(V)
    a = a * (s4 / max(a[h].std(), 1e-9))
    names = []
    for k in [0.15, 0.2, 0.25, 0.3, 0.35]:
        nm = f"{V} alone k{k}"
        names.append(nm)
        rep(nm, base + k * a)
        nm = f"{V}+v3,v4,v5 avg k{k}"
        names.append(nm)
        rep(nm, base + k * (a3 + a4 + a5 + a) / 4)
    honest(names)
# all-model average: v3, v4, v5, seeds, D4, FA3
extra = {}
for V in ["leakSv4s1", "leakSv4s2", "leakD4", "leakFA3"]:
    a, h = load_adj(V)
    extra[V] = a * (s4 / max(a[h].std(), 1e-9))
big = (a3 + a4 + a5 + sum(extra.values())) / (3 + len(extra))
names = []
for k in [0.2, 0.25, 0.3, 0.35]:
    nm = f"avg of 7 models k{k}"
    names.append(nm)
    rep(nm, base + k * big)
honest(names)
