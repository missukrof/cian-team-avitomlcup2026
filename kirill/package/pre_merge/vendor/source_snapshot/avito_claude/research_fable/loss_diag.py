"""07.11: (1) feeds with the largest losses / gains from the corrections (S4 z05-like vs lines only): what the positives look like there -
f5 ext bucket, coverage, sign of the model adjustment, cold flag, blend rank, feed size; (2) damp corrections where the network is confident:
corr x 1 / (1 + lam x |z|) and corr x exp(-lam x |z|), honest by halves on the z05 base. research_fable/loss_diag.{log,json}."""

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
    return np.where(hv, av - av[hv].mean(), 0.0), hv


a3, _ = load_adj("leak3")
a4, hv = load_adj("leak4")
a34 = 0.5 * (a3 + a4)
bE = np.load("research_fable/f5_bucket_ext_val.npy")
base_ctr = y.mean()
ext = np.zeros(len(y))
lift = np.zeros(19)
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
            lift[b] = y[m].mean() / base_ctr - 1
            ext[m] = KG[g] * lift[b]
names = [
    f"{g} {s}"
    for g in ["<30m", "30m-6h", "6-24h", "1-2d", "2-4d", ">4d"]
    for s in ["up", "down", "same"]
] + ["none"]
cold = np.load("runs/_cold_val.npy").astype(bool)
base = R + 0.05 * Z + corr
n_lines = ndcg(base)
n_full = ndcg(base + ext + 0.05 * a34)
d = n_full - n_lines
corr_total = ext + 0.05 * a34
out = {"mean_d": round(float(d.mean()), 6)}
pos = y > 0


def describe(mask_feed, tag):
    rows = mask_feed[fidr] & pos
    b = np.where(bE[rows] < 0, 18, bE[rows])
    bc = np.bincount(b, minlength=19) / max(rows.sum(), 1)
    r = {
        "feeds": int(mask_feed.sum()),
        "positives": int(rows.sum()),
        "mean n_cand": round(float(va.n_cand[mask_feed].mean()), 1),
        "mean cold share": round(float(cold[mask_feed[fidr]].mean()), 3),
        "positives covered": round(float(hv[rows].mean()), 3),
        "positives cold": round(float(cold[rows].mean()), 3),
        "mean corr on positives": round(float(corr_total[rows].mean()), 4),
        "mean corr on negatives": round(
            float(corr_total[mask_feed[fidr] & ~pos].mean()), 4
        ),
        "mean blend rank of positives": round(float(R[rows].mean()), 3),
        "positives adj<0 share": round(float((a34[rows] < 0).mean()), 3),
        "positives adj>0 share": round(float((a34[rows] > 0).mean()), 3),
        "top buckets of positives": {
            names[i]: round(float(bc[i]), 3) for i in np.argsort(-bc)[:5]
        },
    }
    out[tag] = r
    print(tag, json.dumps(r, ensure_ascii=False), flush=True)


describe(d < -0.1, "big losers (d < -0.1)")
describe(d > 0.1, "big winners (d > 0.1)")
describe(np.abs(d) < 1e-9, "unchanged")
describe(np.ones(nf, bool), "all feeds")
# losers: where do positives sit after corrections vs before (positions)
# (2) damp corrections by network confidence |z|
TAB = {}


def rep(name, s):
    n = ndcg(s)
    TAB[name] = n
    dd = n - n_full
    r = {
        "d": round(float(dd.mean()), 6),
        "se": round(float(dd.std() / np.sqrt(nf)), 6),
        "early": round(float(dd[early_f].mean()), 6),
        "late": round(float(dd[~early_f].mean()), 6),
    }
    out[name] = r
    print(name, json.dumps(r), flush=True)


def honest(names_):
    for pick, ev, nm in [
        (early_f, ~early_f, "early->late"),
        (~early_f, early_f, "late->early"),
    ]:
        best = max(names_, key=lambda n: TAB[n][pick].mean())
        dd = TAB[best][ev] - n_full[ev]
        print(
            f"  honest {nm}: pick {best}, gain on other half {dd.mean():+.6f} (se {dd.std() / np.sqrt(ev.sum()):.6f})",
            flush=True,
        )


az = np.abs(Z)
nms = []
for lam in [0.1, 0.2, 0.35, 0.5]:
    nm = f"corr / (1 + {lam} |z|)"
    nms.append(nm)
    rep(nm, base + corr_total / (1 + lam * az))
    nm = f"corr x exp(-{lam} |z|)"
    nms.append(nm)
    rep(nm, base + corr_total * np.exp(-lam * az))
for lam in [0.1, 0.2]:
    nm = f"corr / (1 + {lam} max(z,0))"
    nms.append(nm)
    rep(nm, base + corr_total / (1 + lam * np.maximum(Z, 0)))
    nm = f"corr x (1 + {lam} |z|)"
    nms.append(nm)
    rep(nm, base + corr_total * (1 + lam * az))
honest(nms)
json.dump(out, open("research_fable/loss_diag.json", "w"), indent=1, ensure_ascii=False)
print("done", flush=True)
