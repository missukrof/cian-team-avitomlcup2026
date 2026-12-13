"""07.11: ridge (rank + eps z, ext buckets, k x avg(v3,v4,v5)) with the new lines of the main session:
seed130 c3 x8 (M30), seed133 c3 x8 (M33), seed132 c3 x8 (M32), horizon-matched lines with future features (HM12: hm_fut2full m30/m33, honest val).
Grid eps x k per line set; all / early / late; honest picks by halves vs the ridge candidate (no new lines) and vs all8-z05 of the main session.
research_fable/ridge_m30.{log,json}. CPU 4 threads, read-only."""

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


def group(names):
    R, Z = 0.0, 0.0
    for n in names:
        r, z = rank_z(np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64))
        R = R + r
        Z = Z + z
    return R / len(names), Z / len(names), len(names)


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
BR, BZ, BW = 0.0, 0.0, 0.0
for k, w_ in W.items():
    r, z, n = group([f"ftval_{k}_s0", f"ftval_{k}_s1"])
    BR = BR + w_ * n * r
    BZ = BZ + w_ * n * z
    BW += w_ * n
log("base 16 lines loaded, weight sum", BW)
SETS = {
    "M30": [
        f"ftval_m30c3_{x}"
        for x in [
            "lo_s0",
            "lo_s1",
            "lo_s2",
            "lo_s3",
            "lr2_s0",
            "lr2_s1",
            "ep2_s0",
            "ep2_s1",
        ]
    ],
    "M33": [f"ftval_m33c3_lo_s{i}" for i in range(8)],
    "M32": [f"ftval_m32c3_lo_s{i}" for i in range(8)],
    "HM12": [f"hm_fut2full_m30c3_s{i}" for i in range(6)]
    + [f"hm_fut2full_m33c3_s{i}" for i in range(6)],
}
G = {k: group(v) for k, v in SETS.items()}
for k, (r, z, n) in G.items():
    log(f"set {k}: {n} lines, group alone ndcg {ndcg(r).mean():.6f}")


def blend(cfg):
    """cfg: dict set -> weight per line. Returns R, Z (weighted means over all lines)."""
    R, Z, Wt = BR, BZ, BW
    for s, w in cfg.items():
        if w:
            r, z, n = G[s]
            R = R + w * n * r
            Z = Z + w * n * z
            Wt += w * n
    return R / Wt, Z / Wt


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0)


a3, a4, a5 = load_adj("leak3"), load_adj("leak4"), load_adj("leak5")
a345 = (a3 + a4 + a5) / 3
a34 = 0.5 * (a3 + a4)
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
        f"{name:48s} {r['all']:.6f} / {r['early']:.6f} / {r['late']:.6f}"
        + (f"  d {r['d']:+.6f} (se {r['se']:.6f})" if "d" in r else "")
    )
    return n


# references
R0, Z0 = blend({})
rep("ref ridge: base, eps0.5 k0.25 avg345", R0 + 0.5 * Z0 + corr + ext + 0.25 * a345)
rep("z05: base, eps0.05 k0.05 avg34", R0 + 0.05 * Z0 + corr + ext + 0.05 * a34)
R1, Z1 = blend({"M30": 1.0})
rep(
    "all8-z05 (main session): +M30 w1, eps0.05 k0.05 avg34",
    R1 + 0.05 * Z1 + corr + ext + 0.05 * a34,
    "ref ridge: base, eps0.5 k0.25 avg345",
)
CFGS = {
    "+M30 w0.5": {"M30": 0.5},
    "+M30 w1": {"M30": 1.0},
    "+M30 w1.5": {"M30": 1.5},
    "+M30 w2": {"M30": 2.0},
    "+M30 w1 +M33 w1": {"M30": 1.0, "M33": 1.0},
    "+M30 w1 +M33 w1 +M32 w1": {"M30": 1.0, "M33": 1.0, "M32": 1.0},
    "+M33 w1": {"M33": 1.0},
    "+HM12 w1": {"HM12": 1.0},
    "+M30 w1 +HM12 w1": {"M30": 1.0, "HM12": 1.0},
    "+M30 w1 +HM12 w0.5": {"M30": 1.0, "HM12": 0.5},
}
EPS = [0.35, 0.5, 0.6]
KS = [0.2, 0.25, 0.3]
REF = "ref ridge: base, eps0.5 k0.25 avg345"
for cn, cfg in CFGS.items():
    R, Z = blend(cfg)
    names = []
    for eps in EPS:
        for k in KS:
            nm = f"{cn} | eps{eps} k{k}"
            names.append(nm)
            rep(nm, R + eps * Z + corr + ext + k * a345, REF)
    for pick, ev, nm in [
        (early_f, ~early_f, "early->late"),
        (~early_f, early_f, "late->early"),
    ]:
        best = max(names, key=lambda n: TAB[n][pick].mean())
        d = TAB[best][ev] - TAB[REF][ev]
        log(
            f"  honest {cn} {nm}: pick [{best}], gain on other half vs ref ridge {d.mean():+.6f} (se {d.std() / np.sqrt(ev.sum()):.6f})"
        )
        OUT[f"honest|{cn}|{nm}"] = {
            "pick": best,
            "d": round(float(d.mean()), 6),
            "se": round(float(d.std() / np.sqrt(ev.sum())), 6),
        }
# honest across all configs at once (choice of line set + eps + k by one half)
allnames = [n for n in TAB if " | eps" in n]
for pick, ev, nm in [
    (early_f, ~early_f, "early->late"),
    (~early_f, early_f, "late->early"),
]:
    best = max(allnames, key=lambda n: TAB[n][pick].mean())
    d = TAB[best][ev] - TAB[REF][ev]
    log(
        f"honest over all sets {nm}: pick [{best}], gain on other half vs ref ridge {d.mean():+.6f} (se {d.std() / np.sqrt(ev.sum()):.6f})"
    )
    OUT[f"honest|ALL|{nm}"] = {
        "pick": best,
        "d": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(ev.sum())), 6),
    }
# segments for +M30 w1 eps0.5 k0.25 vs ref ridge
if "+M30 w1 | eps0.5 k0.25" in TAB:
    d = TAB["+M30 w1 | eps0.5 k0.25"] - TAB[REF]
    cold = np.load("runs/_cold_val.npy").astype(bool)
    cs = np.bincount(fidr, weights=cold.astype(float), minlength=nf) / va.n_cand
    nh = np.asarray(va.n_hist)
    nc = va.n_cand
    for sn, m in [
        ("hist<=20", nh <= 20),
        ("hist 21-100", (nh > 20) & (nh <= 100)),
        ("hist>100", nh > 100),
        ("cold<0.2", cs < 0.2),
        ("cold>=0.5", cs >= 0.5),
        ("ncand<=20", nc <= 20),
        ("ncand>200", nc > 200),
    ]:
        log(
            f"  +M30 w1 eps0.5 k0.25 vs ref ridge in {sn}: {d[m].mean():+.5f} (feeds {int(m.sum())})"
        )
        OUT[f"seg|{sn}"] = round(float(d[m].mean()), 6)
    log(f"feeds up {(d > 1e-9).mean():.3f} down {(d < -1e-9).mean():.3f}")
json.dump(OUT, open("research_fable/ridge_m30.json", "w"), indent=1)
log("done")
