"""07.11: the eps x k ridge extended: eps up to 1.0 (pure z blend), k = ratio x eps, ext scale; avg345 and avg34; halves and honest picks vs z05.
Also the same with ranks dropped entirely (z only + corrections)."""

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


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0)


a3, a4, a5 = load_adj("leak3"), load_adj("leak4"), load_adj("leak5")
A = {"avg345": (a3 + a4 + a5) / 3, "avg34": 0.5 * (a3 + a4)}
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
n_ref = ndcg(R + 0.05 * Z + corr + ext + 0.05 * A["avg34"])
TAB = {}
out = {}
EPS = [0.15, 0.2, 0.3, 0.5, 0.7, 1.0]
RATIO = [0.5, 0.7, 0.85, 1.0, 1.2]
ES = [1.0, 1.5, 2.0, 3.0]
for an, a in A.items():
    print(
        f"--- {an}: cells = all/early/late; rows eps, cols k ratio {RATIO} (k = ratio x eps), ext x1",
        flush=True,
    )
    for eps in EPS:
        cells = []
        for rt in RATIO:
            k = rt * eps
            n = ndcg(R + eps * Z + corr + ext + k * a)
            TAB[(an, eps, rt, 1.0)] = n
            cells.append(
                f"{n.mean():.5f}/{n[early_f].mean():.5f}/{n[~early_f].mean():.5f}"
            )
        print(f"eps {eps}: " + " | ".join(cells), flush=True)
    print(f"--- {an}: ext scale at the ridge (k = 0.85 x eps)", flush=True)
    for eps in [0.2, 0.3, 0.5, 1.0]:
        cells = []
        for es in ES:
            n = ndcg(R + eps * Z + corr + es * ext + 0.85 * eps * a)
            TAB[(an, eps, 0.85, es)] = n
            cells.append(
                f"x{es}: {n.mean():.5f}/{n[early_f].mean():.5f}/{n[~early_f].mean():.5f}"
            )
        print(f"eps {eps}: " + " | ".join(cells), flush=True)
    keys = [kk for kk in TAB if kk[0] == an]
    for pick, ev, nm in [
        (early_f, ~early_f, "early->late"),
        (~early_f, early_f, "late->early"),
    ]:
        best = max(keys, key=lambda kk: TAB[kk][pick].mean())
        d = TAB[best][ev] - n_ref[ev]
        print(
            f"  honest {an} {nm}: pick eps {best[1]} ratio {best[2]} ext x{best[3]}, gain on other half vs z05 {d.mean():+.6f} (se {d.std() / np.sqrt(ev.sum()):.6f})",
            flush=True,
        )
# z only (no rank term) + corrections scaled: z + k a + es ext with k in [0.5..1.2], es in [1,3,5]
print("--- z only + corrections (no rank term), avg345", flush=True)
for k in [0.5, 0.7, 0.85, 1.0, 1.2]:
    cells = []
    for es in [1.0, 3.0, 5.0]:
        n = ndcg(Z + corr + es * ext + k * A["avg345"])
        cells.append(
            f"k{k} ext x{es}: {n.mean():.5f}/{n[early_f].mean():.5f}/{n[~early_f].mean():.5f}"
        )
    print(" | ".join(cells), flush=True)
json.dump(
    {
        f"{k[0]}|eps{k[1]}|ratio{k[2]}|ext{k[3]}": round(float(v.mean()), 6)
        for k, v in TAB.items()
    },
    open("research_fable/eps_ridge.json", "w"),
    indent=1,
)
print("done", flush=True)
