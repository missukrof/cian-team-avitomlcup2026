"""07.11: the competition page says IDCG is computed at 30 positions. Local ndcg_feed (train_nn.py) uses the full list for DCG and IDCG.
Here: val for the history stages and the k / eps grids under three metric variants: full (local), DCG full + IDCG@30, DCG@30 + IDCG@30;
gap to the known public values (S0 0.38803, S2 0.38910, S4 0.39053, S5 0.39094); share of feeds with > 30 candidates and positives beyond position 30.
research_fable/ndcg30.{log,json}."""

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
npos = np.bincount(fidr, weights=y, minlength=nf)
early_f = ts < np.median(ts)
cd_full = np.cumsum(1.0 / np.log2(np.arange(2, va.n_cand.max() + 2)))


def ndcg_variant(s, dcg_k, idcg_k):
    o = np.lexsort((y, -s, fidr))
    pos_sorted = np.arange(len(y)) - va.c_off[fidr[o]]
    disc = 1.0 / np.log2(pos_sorted + 2.0)
    if dcg_k:
        disc = np.where(pos_sorted < dcg_k, disc, 0.0)
    dcg = np.bincount(fidr, weights=y[o] * disc, minlength=nf)
    np_eff = np.minimum(npos.astype(int), idcg_k) if idcg_k else npos.astype(int)
    idcg = np.where(npos > 0, cd_full[np.maximum(np_eff - 1, 0)], 1.0)
    return np.where(npos > 0, dcg / idcg, 1.0)


VAR = {
    "full (local)": (None, None),
    "DCG full, IDCG@30": (None, 30),
    "DCG@30, IDCG@30": (30, 30),
}
print(
    "feeds with > 30 candidates",
    round(float((va.n_cand > 30).mean()), 4),
    "| feeds with > 30 positives",
    int((npos > 30).sum()),
    flush=True,
)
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


RZ = {
    k: [
        rank_z(np.load(f"{RUNS}/ftval_{k}_s{i}/val_scores.npy").astype(np.float64))
        for i in (0, 1)
    ]
    for k in [
        "lagc2",
        "t4c4",
        "n3ac2_lo",
        "sslc3_lo",
        "s103c4_lo",
        "m17c3_lo",
        "m24c2_lo",
        "m28c3_lo",
    ]
}


def blend(W, eps):
    return (
        sum(w_ * (r + eps * z) for k, w_ in W.items() for r, z in RZ[k])
        / (2 * sum(W.values()))
        + corr
    )


W0 = {
    "lagc2": 1,
    "t4c4": 1,
    "n3ac2_lo": 1,
    "sslc3_lo": 1,
    "s103c4_lo": 1,
    "m17c3_lo": 2,
}
W1 = {
    "lagc2": 2,
    "t4c4": 2,
    "n3ac2_lo": 2,
    "sslc3_lo": 2,
    "s103c4_lo": 2,
    "m17c3_lo": 4,
    "m24c2_lo": 4,
    "m28c3_lo": 2,
}


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0)


a3, a4, a5 = load_adj("leak3"), load_adj("leak4"), load_adj("leak5")
lift6 = np.r_[json.load(open("research_claude/f5_leak_g1800.json"))["lift"], 0.0]
bv6 = np.load("research_claude/f5_bucket_val_g1800.npy")
f5c = lift6[bv6]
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
PUB = {"S0": 0.38803, "S2": 0.38910, "S4": 0.39053, "S5": 0.39094}
S = {
    "S0": blend(W0, 1e-7),
    "S1": blend(W1, 1e-7),
    "S2": blend(W1, 1e-7) + 0.07 * f5c,
    "S3": blend(W1, 1e-7) + ext,
    "S4": blend(W1, 1e-7) + ext + 0.04 * 0.5 * (a3 + a4),
    "S5": blend(W1, 0.05) + ext + 0.05 * 0.5 * (a3 + a4),
    "S6": blend(W1, 0.05) + ext + 0.06 * (a3 + a4 + a5) / 3,
    "S6h": blend(W1, 0.05) + ext + 0.06 * (a3 + a4 + a5) / 3,
}
out = {}
for vn, (dk, ik) in VAR.items():
    row = {}
    for sn, sc in S.items():
        if sn == "S6h":
            continue
        n = ndcg_variant(sc, dk, ik)
        row[sn] = {
            "all": round(float(n.mean()), 6),
            "early": round(float(n[early_f].mean()), 6),
            "late": round(float(n[~early_f].mean()), 6),
        }
        if sn in PUB:
            row[sn]["gap_to_public"] = round(float(n.mean() - PUB[sn]), 5)
    out[vn] = row
    print(
        vn,
        " ".join(
            f"{sn}: {r['all']:.6f}"
            + (f" (gap {r['gap_to_public']:+.5f})" if "gap_to_public" in r else "")
            for sn, r in row.items()
        ),
        flush=True,
    )
    # k and eps grids under this metric (on the z05 structure)
    grid = {}
    for eps in [1e-7, 0.02, 0.05, 0.1]:
        b = blend(W1, eps)
        for k in [0.03, 0.04, 0.05, 0.06, 0.08]:
            n = ndcg_variant(b + ext + k * 0.5 * (a3 + a4), dk, ik)
            grid[f"eps{eps}_k{k}"] = round(float(n.mean()), 6)
    best = max(grid, key=grid.get)
    out[vn + "|grid"] = grid
    print(
        "  grid best",
        best,
        grid[best],
        "| eps0.05_k0.05",
        grid["eps0.05_k0.05"],
        "eps1e-07_k0.04",
        grid["eps1e-07_k0.04"],
        flush=True,
    )
# where do positives sit: share of positives ranked beyond 30 under S5
o = np.lexsort((y, -S["S5"], fidr))
ps = np.arange(len(y)) - va.c_off[fidr[o]]
yo = y[o]
print(
    "positives beyond position 30 under S5:",
    round(float((yo[ps >= 30] > 0).sum() / y.sum()), 4),
    "| DCG weight they carry (full metric):",
    round(
        float(
            ((1.0 / np.log2(ps + 2.0)) * yo)[ps >= 30].sum()
            / ((1.0 / np.log2(ps + 2.0)) * yo).sum()
        ),
        4,
    ),
    flush=True,
)
json.dump(out, open("research_fable/ndcg30.json", "w"), indent=1)
print("done", flush=True)
