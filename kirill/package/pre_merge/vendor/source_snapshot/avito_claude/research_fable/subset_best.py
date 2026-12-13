"""07.11: on the best recipe (16 base + hm12, eps 0.6, ext, k 0.3 x avg345): (1) line-group subset honestly by halves (greedy drop/add of groups on one half,
scored on the other; both directions) and fixed variants (drop lagc2, n3ac2, both; no ext; pure z); (2) eps by n_cand bin (per-bin eps chosen on one half,
scored on the other) and eps x (n_cand/67)^alpha. research_fable/subset_best.{log,json}. Read-only."""

import json, os, sys, time, itertools, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
from blend import RUNS, future_flags
from train_nn import Split

t0 = time.time()
OUT = {}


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


GROUPS = {
    "lagc2": ([f"ftval_lagc2_s{i}" for i in (0, 1)], 1),
    "t4c4": ([f"ftval_t4c4_s{i}" for i in (0, 1)], 1),
    "n3ac2": ([f"ftval_n3ac2_lo_s{i}" for i in (0, 1)], 1),
    "sslc3": ([f"ftval_sslc3_lo_s{i}" for i in (0, 1)], 1),
    "s103c4": ([f"ftval_s103c4_lo_s{i}" for i in (0, 1)], 1),
    "m17c3": ([f"ftval_m17c3_lo_s{i}" for i in (0, 1)], 2),
    "m24c2": ([f"ftval_m24c2_lo_s{i}" for i in (0, 1)], 2),
    "m28c3": ([f"ftval_m28c3_lo_s{i}" for i in (0, 1)], 1),
    "hm12": (
        [f"hm_fut2full_m30c3_s{i}" for i in range(6)]
        + [f"hm_fut2full_m33c3_s{i}" for i in range(6)],
        1,
    ),
    "m33": ([f"ftval_m33c3_lo_s{i}" for i in range(8)], 1),
    "m36": ([f"ftval_m36c3_lo_s{i}" for i in range(6)], 1),
}
GR, GZ, GW = {}, {}, {}
for g, (names, w) in GROUPS.items():
    R, Z = 0.0, 0.0
    for n in names:
        r, z = rank_z(np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64))
        R = R + r
        Z = Z + z
    GR[g] = R
    GZ[g] = Z
    GW[g] = w * len(names)
names = list(GROUPS)
log("groups loaded")


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0)


A = (load_adj("leak3") + load_adj("leak4") + load_adj("leak5")) / 3
bE = np.load("research_fable/f5_bucket_ext_val.npy")
base_ctr = y.mean()
lift = np.zeros(19)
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
            lift[b] = KG[g] * (y[m].mean() / base_ctr - 1)
ext = lift[bE]


def blend(sel):
    Wt = sum(GW[g] for g in sel)
    return sum(GR[g] for g in sel) / Wt, sum(GZ[g] for g in sel) / Wt


def score(sel, eps=0.6, k=0.3, use_ext=True, rank=True):
    R, Z = blend(sel)
    return ndcg((R if rank else 0) + eps * Z + corr + (ext if use_ext else 0) + k * A)


BEST = ["lagc2", "t4c4", "n3ac2", "sslc3", "s103c4", "m17c3", "m24c2", "m28c3", "hm12"]
TAB = {}


def rep(name, n, ref="ref"):
    TAB[name] = n
    r = {
        "all": round(float(n.mean()), 6),
        "early": round(float(n[early_f].mean()), 6),
        "late": round(float(n[~early_f].mean()), 6),
    }
    if ref in TAB and name != ref:
        d = n - TAB[ref]
        r["d"] = round(float(d.mean()), 6)
        r["se"] = round(float(d.std() / np.sqrt(nf)), 6)
    OUT[name] = r
    log(
        f"{name:44s} {r['all']:.6f} / {r['early']:.6f} / {r['late']:.6f}"
        + (f"  d {r['d']:+.6f} (se {r['se']:.6f})" if "d" in r else "")
    )


rep("ref", score(BEST))
rep("drop lagc2", score([g for g in BEST if g != "lagc2"]))
rep("drop n3ac2", score([g for g in BEST if g != "n3ac2"]))
rep("drop lagc2+n3ac2", score([g for g in BEST if g not in ("lagc2", "n3ac2")]))
rep(
    "drop lagc2+n3ac2+t4c4",
    score([g for g in BEST if g not in ("lagc2", "n3ac2", "t4c4")]),
)
rep("no ext", score(BEST, use_ext=False))
rep("pure z (no rank)", score(BEST, rank=False))
rep("pure z, no ext", score(BEST, use_ext=False, rank=False))
rep(
    "drop lagc2+n3ac2, pure z, no ext",
    score([g for g in BEST if g not in ("lagc2", "n3ac2")], use_ext=False, rank=False),
)
log("=== greedy subset by halves (groups incl. m33, m36 as optional)")


def greedy(fit):
    sel = list(BEST)
    cur = score(sel)[fit].mean()
    improved = True
    while improved:
        improved = False
        best_move, best_v = None, cur
        for g in names:
            s2 = [x for x in sel if x != g] if g in sel else sel + [g]
            if not s2:
                continue
            v = score(s2)[fit].mean()
            if v > best_v + 1e-6:
                best_move, best_v = s2, v
        if best_move:
            sel, cur, improved = best_move, best_v, True
            log("  move ->", sel, round(float(cur), 6))
    return sel


for fit, ev, nm in [
    (early_f, ~early_f, "early->late"),
    (~early_f, early_f, "late->early"),
]:
    sel = greedy(fit)
    n = score(sel)
    d = (n - TAB["ref"])[ev]
    OUT[f"greedy|{nm}"] = {
        "sel": sel,
        "d_other": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(ev.sum())), 6),
        "all": round(float(n.mean()), 6),
    }
    log(
        f"greedy {nm}: {sel} gain on other half {d.mean():+.6f} (se {d.std() / np.sqrt(ev.sum()):.6f}), all {n.mean():.6f}"
    )
log("=== eps by n_cand bin")
R, Z = blend(BEST)
nc = va.n_cand[fidr]
bins = [nc <= 20, (nc > 20) & (nc <= 67), (nc > 67) & (nc <= 200), nc > 200]
EPSS = [0.3, 0.6, 1.0, 1.5, 2.5]
base_parts = corr + ext + 0.3 * A
per = {}  # per bin, per eps: ndcg array (only feeds in that bin matter)
for e in EPSS:
    per[e] = ndcg(R + e * Z + base_parts)
fbin = [
    va.n_cand <= 20,
    (va.n_cand > 20) & (va.n_cand <= 67),
    (va.n_cand > 67) & (va.n_cand <= 200),
    va.n_cand > 200,
]
for fit, ev, nm in [
    (early_f, ~early_f, "early->late"),
    (~early_f, early_f, "late->early"),
]:
    pick = [max(EPSS, key=lambda e: per[e][fb & fit].mean()) for fb in fbin]
    epsr = np.select(bins, pick)
    n = ndcg(R + epsr * Z + base_parts)
    d = (n - TAB["ref"])[ev]
    OUT[f"eps_by_ncand|{nm}"] = {
        "pick": pick,
        "d_other": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(ev.sum())), 6),
        "all": round(float(n.mean()), 6),
    }
    log(
        f"eps by n_cand {nm}: pick {pick}, gain on other half {d.mean():+.6f} (se {d.std() / np.sqrt(ev.sum()):.6f}), all {n.mean():.6f}"
    )
for e in EPSS:
    log(f"  eps {e} by bin:", [round(float(per[e][fb].mean()), 5) for fb in fbin])
names2 = []
for al in [-0.5, -0.25, 0.25, 0.5]:
    nm = f"eps 0.6 x (ncand/67)^{al}"
    names2.append(nm)
    rep(nm, ndcg(R + 0.6 * (nc / 67.0) ** al * Z + base_parts))
for pick, ev, nm in [
    (early_f, ~early_f, "early->late"),
    (~early_f, early_f, "late->early"),
]:
    best = max(names2 + ["ref"], key=lambda n: TAB[n][pick].mean())
    d = TAB[best][ev] - TAB["ref"][ev]
    log(f"honest alpha {nm}: pick [{best}], gain {d.mean():+.6f}")
json.dump(OUT, open("research_fable/subset_best.json", "w"), indent=1)
log("done")
