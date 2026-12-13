"""08.11 noleak: blend of clean lines only (ftval_* fine-tunes without future features; no later-feed flags, no f5 buckets, no future model).
Blend = mean rank + eps x mean z (as sub_leak_r.py with z_eps), val all / early / late; sets of extra lines at weights, eps grid, honest picks by halves.
research_claude/noleak/blend_grid.{log,json}. Read-only on runs/."""

import json, os, sys, time, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
from blend import RUNS
from train_nn import Split

t0 = time.time()
OUT = {}


def log(*a):
    print(*a, f"[{time.time() - t0:.0f}s]", flush=True)


va = Split("val")
nf = len(va)
y = np.asarray(va.a["c_y"]).astype(np.float64)
ts = np.asarray(va.a["timestamp"]).astype(np.int64)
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


BASE = {
    "lagc2": ([f"ftval_lagc2_s{i}" for i in (0, 1)], 1),
    "t4c4": ([f"ftval_t4c4_s{i}" for i in (0, 1)], 1),
    "n3ac2": ([f"ftval_n3ac2_lo_s{i}" for i in (0, 1)], 1),
    "sslc3": ([f"ftval_sslc3_lo_s{i}" for i in (0, 1)], 1),
    "s103c4": ([f"ftval_s103c4_lo_s{i}" for i in (0, 1)], 1),
    "m17c3": ([f"ftval_m17c3_lo_s{i}" for i in (0, 1)], 2),
    "m24c2": ([f"ftval_m24c2_lo_s{i}" for i in (0, 1)], 2),
    "m28c3": ([f"ftval_m28c3_lo_s{i}" for i in (0, 1)], 1),
}
EXTRA = {
    "m37lo": [f"ftval_m37c3_lo_s{i}" for i in (0, 1)],
    "m38lo": [f"ftval_m38c3_lo_s{i}" for i in (0, 1)],
    "m36lo": [f"ftval_m36c3_lo_s{i}" for i in range(6)],
    "m33lo": [f"ftval_m33c3_lo_s{i}" for i in range(8)],
    "m35lo": [f"ftval_m35c3_lo_s{i}" for i in range(6)],
    "m34lo": [f"ftval_m34c3_lo_s{i}" for i in range(6)],
    "m30lo": [f"ftval_m30c3_lo_s{i}" for i in range(4)],
    "m32lo": [f"ftval_m32c3_lo_s{i}" for i in range(8)],
    "m39c2lo": [f"ftval_m39c2_lo_s{i}" for i in (0, 1)],
}
LR, LZ, LW, LN, LNM = [], [], [], [], []
for g, (names, w) in list(BASE.items()) + [(k, (v, 0)) for k, v in EXTRA.items()]:
    for n in names:
        p = f"{RUNS}/{n}/val_scores.npy"
        if not os.path.exists(p):
            log("missing", n)
            continue
        r, z = rank_z(np.load(p).astype(np.float64))
        LR.append(r)
        LZ.append(z)
        LW.append(w)
        LN.append(g)
        LNM.append(n)
LR = np.stack(LR)
LZ = np.stack(LZ)
LW = np.array(LW, float)
LN = np.array(LN)
log("lines", len(LW), "base weight sum", LW.sum())


def blend(w):
    m = w > 0
    ww = w[m]
    return (ww[:, None] * LR[m]).sum(0) / ww.sum(), (ww[:, None] * LZ[m]).sum(
        0
    ) / ww.sum()


def wset(base=None, **kw):
    w = LW.copy() if base is None else base.copy()
    for g, v in kw.items():
        w[LN == g] = v
    return w


TAB = {}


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
        f"{name:56s} {r['all']:.6f} / {r['early']:.6f} / {r['late']:.6f}"
        + (f"  d {r['d']:+.6f} (se {r['se']:.6f})" if "d" in r else "")
    )
    return n


def mix(w, eps):
    R, Z = blend(w)
    return R + eps * Z


log("=== single groups (eps 0.6)")
for g in list(BASE) + list(EXTRA):
    if (LN == g).any():
        rep(f"group alone {g}", mix(np.where(LN == g, 1.0, 0.0), 0.6))
log("=== base 16 by eps")
for eps in [1e-7, 0.05, 0.3, 0.6, 1.0]:
    rep(f"base16 eps{eps}", mix(LW, eps))
REF = "base16 eps0.6"
log("=== extra sets added to base 16 (eps 0.6)")
for g in EXTRA:
    if not (LN == g).any():
        continue
    for w in [1, 2, 4, 6]:
        rep(f"+{g} w{w} eps0.6", mix(wset(**{g: w}), 0.6), REF)
# greedy forward selection by val all, then honest check by halves
log("=== greedy forward over sets (eps 0.6, weights 1/2/4/6)")
cur = LW.copy()
curname = "base16"
best_all = TAB[REF].mean()
hist = []
for step in range(4):
    cands = []
    for g in EXTRA:
        if not (LN == g).any() or cur[LN == g].max() > 0:
            continue
        for w in [1, 2, 4, 6]:
            n = ndcg(mix(wset(cur, **{g: w}), 0.6))
            cands.append((n.mean(), g, w, n))
    if not cands:
        break
    m_, g, w, n = max(cands, key=lambda t: t[0])
    if m_ <= best_all + 1e-6:
        log("greedy stop: no gain")
        break
    cur = wset(cur, **{g: w})
    best_all = m_
    curname += f" +{g} w{w}"
    TAB[curname] = n
    hist.append(curname)
    rep(curname, mix(cur, 0.6), REF)
log("=== eps grid on the greedy composition and on base16")
for lab, w in [("greedy", cur), ("base16", LW)]:
    for eps in [0.05, 0.3, 0.45, 0.6, 0.8, 1.0, 1.5]:
        rep(f"{lab} eps{eps}", mix(w, eps), REF)
# honest: pick set+weight+eps on one half, evaluate on the other, vs base16 eps0.6
names = [n for n in TAB if n.startswith("+") or n.startswith("greedy eps")]
for pick, ev, lab in [
    (early_f, ~early_f, "early->late"),
    (~early_f, early_f, "late->early"),
]:
    best = max(names, key=lambda n: TAB[n][pick].mean())
    d = TAB[best][ev] - TAB[REF][ev]
    log(
        f"  honest {lab}: pick [{best}], gain on other half vs base16 eps0.6 {d.mean():+.6f} (se {d.std() / np.sqrt(ev.sum()):.6f})"
    )
    OUT[f"honest|{lab}"] = {
        "pick": best,
        "d": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(ev.sum())), 6),
    }
OUT["greedy_weights"] = {
    g: float(cur[LN == g].max()) for g in list(BASE) + list(EXTRA) if (LN == g).any()
}
log("greedy weights:", OUT["greedy_weights"])
os.makedirs("research_claude/noleak", exist_ok=True)
json.dump(OUT, open("research_claude/noleak/blend_grid.json", "w"), indent=1)
log("done")
