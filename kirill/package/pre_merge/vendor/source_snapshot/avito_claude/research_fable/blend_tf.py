"""06.11 late: blend transforms on val, honest by halves where a parameter is picked. Base lines and weights as in the sent candidate.
(1) rank power p (rank^p emphasises the top), (2) RRF 1/(c + position from top), (3) eps z only on the strong lines (m17c3, m24c2, m28c3),
(4) fc penalty in future flags (-0.5 x fc now), (5) ext bucket scale with the future model (k 0.05) and z eps 0.05.
Reported: all / early / late and the honest pick (choose on one half, gain on the other vs the current rule). research_fable/blend_tf.{log,json}."""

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
STRONG = {"m17c3_lo", "m24c2_lo", "m28c3_lo"}
RZ = {
    k: [
        rank_z(np.load(f"{RUNS}/ftval_{k}_s{i}/val_scores.npy").astype(np.float64))
        for i in (0, 1)
    ]
    for k in W
}
wsum = 2 * sum(W.values())


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0)


a34 = 0.5 * (load_adj("leak3") + load_adj("leak4"))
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


def blend(tf=lambda r: r, eps=0.05, eps_lines=None, fcw=0.5, z_tf=lambda z: z):
    tot = 0.0
    for k, w_ in W.items():
        for r, z in RZ[k]:
            e = eps if (eps_lines is None or k in eps_lines) else 0.0
            tot = tot + w_ * (tf(r) + e * z_tf(z))
    return tot / wsum + 10.0 * fh - fcw * fc


out = {}
TAB = {}


def rep(name, s, with_corr=True):
    sc = s + ext + 0.05 * a34 if with_corr else s
    n = ndcg(sc)
    TAB[name] = n
    r = {
        "all": round(float(n.mean()), 6),
        "early": round(float(n[early_f].mean()), 6),
        "late": round(float(n[~early_f].mean()), 6),
    }
    out[name] = r
    print(name, json.dumps(r), flush=True)
    return n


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


# reference: current candidate z05 (eps 0.05 all lines, k 0.05, ext x1)
rep("ref_z05", blend())
rep("ref_eps0", blend(eps=1e-7))
# (1) rank power
names = []
for p in [0.5, 0.75, 1.5, 2.0, 3.0]:
    names.append(f"pow{p}")
    rep(f"pow{p}", blend(tf=lambda r, p=p: r**p))
honest("pow", names, "ref_z05")
# (1b) top-heavy: exp(a*rank)
names = []
for a in [1.0, 2.0, 4.0]:
    names.append(f"exp{a}")
    rep(f"exp{a}", blend(tf=lambda r, a=a: (np.exp(a * r) - 1) / (np.exp(a) - 1)))
honest("exp", names, "ref_z05")
# (2) RRF: 1/(c + position from top), position from top = (1 - rank) * (n-1)
names = []
for c in [5.0, 20.0, 60.0, 200.0]:
    names.append(f"rrf{c}")
    rep(
        f"rrf{c}", blend(tf=lambda r, c=c: 1.0 / (c + (1 - r) * denom) * c)
    )  # scaled so that top ~ 1
honest("rrf", names, "ref_z05")
# (3) eps on strong lines only / weak only
for e in [0.05, 0.1, 0.2]:
    rep(f"eps_strong{e}", blend(eps=e, eps_lines=STRONG))
    rep(f"eps_weak{e}", blend(eps=e, eps_lines=set(W) - STRONG))
honest("eps_strong", [f"eps_strong{e}" for e in [0.05, 0.1, 0.2]], "ref_z05")
honest("eps_weak", [f"eps_weak{e}" for e in [0.05, 0.1, 0.2]], "ref_z05")
# (3b) z clipped
for c in [1.0, 2.0, 3.0]:
    rep(f"zclip{c}", blend(z_tf=lambda z, c=c: np.clip(z, -c, c)))
honest("zclip", [f"zclip{c}" for c in [1.0, 2.0, 3.0]], "ref_z05")
# (4) fc penalty
names = []
for fw in [0.0, 0.25, 0.5, 1.0, 2.0]:
    names.append(f"fc{fw}")
    rep(f"fc{fw}", blend(fcw=fw))
honest("fc", names, "ref_z05")
print(
    "fc rows share",
    round(float((fc > 0).mean()), 4),
    "fh rows share",
    round(float((fh > 0).mean()), 5),
    flush=True,
)
# (5) ext scale with model k 0.05, eps 0.05
base = blend()
names = []
for sc in [0.0, 0.5, 0.75, 1.0, 1.25, 1.5]:
    n = ndcg(base + sc * ext + 0.05 * a34)
    TAB[f"ext{sc}"] = n
    names.append(f"ext{sc}")
    out[f"ext{sc}"] = {
        "all": round(float(n.mean()), 6),
        "early": round(float(n[early_f].mean()), 6),
        "late": round(float(n[~early_f].mean()), 6),
    }
    print(f"ext{sc}", json.dumps(out[f"ext{sc}"]), flush=True)
honest("ext", names, "ref_z05")
# (6) k grid at eps 0.05 (for the record)
for k in [0.03, 0.04, 0.05, 0.06, 0.07]:
    n = ndcg(base + ext + k * a34)
    out[f"k{k}"] = {
        "all": round(float(n.mean()), 6),
        "early": round(float(n[early_f].mean()), 6),
        "late": round(float(n[~early_f].mean()), 6),
    }
    print(f"k{k}", json.dumps(out[f"k{k}"]), flush=True)
json.dump(out, open("research_fable/blend_tf.json", "w"), indent=1)
print("done", flush=True)
