"""06.11 night: separate k of the future-model adjustment (and of the ext buckets) for cold and warm CANDIDATES (row-level flag runs/_cold_val.npy),
on the z05 base (eps 0.05, k 0.05); honest by halves. Also the adjustment's gain by candidate coldness and coverage of cold rows."""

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
    return np.where(hv, av - av[hv].mean(), 0.0), hv


a3, _ = load_adj("leak3")
a4, hv = load_adj("leak4")
a34 = 0.5 * (a3 + a4)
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
cold = np.load("runs/_cold_val.npy").astype(bool)
assert len(cold) == len(y)
print(
    "cold rows share",
    round(float(cold.mean()), 4),
    "coverage cold",
    round(float(hv[cold].mean()), 4),
    "warm",
    round(float(hv[~cold].mean()), 4),
    "CTR cold",
    round(float(y[cold].mean()), 5),
    "warm",
    round(float(y[~cold].mean()), 5),
    flush=True,
)
print(
    "adj std on covered cold",
    round(float(a34[cold & hv].std()), 4),
    "warm",
    round(float(a34[~cold & hv].std()), 4),
    "mean cold",
    round(float(a34[cold & hv].mean()), 4),
    "warm",
    round(float(a34[~cold & hv].mean()), 4),
    flush=True,
)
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


rep("ref", base + ext + 0.05 * a34)
names = []
for kc in [0.0, 0.025, 0.05, 0.075, 0.1]:
    for kw in [0.04, 0.05, 0.06]:
        nm = f"kcold{kc}_kwarm{kw}"
        names.append(nm)
        rep(nm, base + ext + np.where(cold, kc, kw) * a34)
honest("k cold/warm", names, "ref")
names = []
for ec in [0.0, 0.5, 1.0, 1.5, 2.0]:
    nm = f"extcold{ec}"
    names.append(nm)
    rep(nm, base + np.where(cold, ec, 1.0) * ext + 0.05 * a34)
honest("ext cold scale", names, "ref")
# gain of the adjustment by feed cold share (diagnostic)
cs = np.bincount(fidr, weights=cold.astype(float), minlength=nf) / va.n_cand
n0 = ndcg(base + ext)
n1 = ndcg(base + ext + 0.05 * a34)
for lo, hi in [(0, 0.2), (0.2, 0.35), (0.35, 0.5), (0.5, 1.01)]:
    m = (cs >= lo) & (cs < hi)
    print(
        f"feed cold share [{lo},{hi}): feeds {int(m.sum())}, gain of 0.05 adj {float((n1 - n0)[m].mean()):+.5f}",
        flush=True,
    )
json.dump(out, open("research_fable/cold_k.json", "w"), indent=1)
print("done", flush=True)
