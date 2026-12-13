"""06.11 night: generic evaluation of a future-model adjustment version on val. argv: versions (leakD8, leakLR, ...).
Base = rank + 0.05 z blend + ext buckets (the z05 candidate base). Each adjustment centered on its covered rows and scaled to v4's spread on covered rows,
so one k grid applies. Reported: alone, averaged with v3+v4 (equal weights), and replacing v4 in avg(v3, .) - all / early / late, gain vs the z05 candidate
(avg34, k 0.05) with se; honest pick of k by halves. research_fable/eval_adj_<vers>.{log,json}."""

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
base = R + 0.05 * Z + corr + ext


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0), hv


a3, _ = load_adj("leak3")
a4, hv = load_adj("leak4")
a34 = 0.5 * (a3 + a4)
s4 = a4[hv].std()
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
    if "ref" in TAB:
        d = n - TAB["ref"]
        r["d"] = round(float(d.mean()), 6)
        r["se"] = round(float(d.std() / np.sqrt(nf)), 6)
    out[name] = r
    print(name, json.dumps(r), flush=True)


def honest(prefix, names):
    for pick, ev, nm in [
        (early_f, ~early_f, "early->late"),
        (~early_f, early_f, "late->early"),
    ]:
        best = max(names, key=lambda n: TAB[n][pick].mean())
        d = TAB[best][ev] - TAB["ref"][ev]
        print(
            f"  honest {prefix} {nm}: pick {best}, gain on other half {d.mean():+.6f} (se {d.std() / np.sqrt(ev.sum()):.6f})",
            flush=True,
        )


rep("ref", base + 0.05 * a34)
for V in VERS:
    a, h = load_adj(V)
    sc = s4 / max(a[h].std(), 1e-9)
    a = a * sc
    print(
        V,
        "scale to v4 spread",
        round(float(sc), 3),
        "corr with v4 on covered",
        round(float(np.corrcoef(a[hv & h], a4[hv & h])[0, 1]), 3),
        "coverage",
        round(float(h.mean()), 4),
        flush=True,
    )
    for grp, mk in [
        ("alone", lambda k: k * a),
        ("avg34+", lambda k: k * (a3 + a4 + a) / 3),
        ("avg3+", lambda k: k * 0.5 * (a3 + a)),
    ]:
        names = []
        for k in [0.03, 0.04, 0.05, 0.06, 0.07, 0.08]:
            nm = f"{V}|{grp}|k{k}"
            names.append(nm)
            rep(nm, base + mk(k))
        honest(f"{V} {grp}", names)
json.dump(out, open(f"research_fable/eval_adj_{'_'.join(VERS)}.json", "w"), indent=1)
print("done", flush=True)
