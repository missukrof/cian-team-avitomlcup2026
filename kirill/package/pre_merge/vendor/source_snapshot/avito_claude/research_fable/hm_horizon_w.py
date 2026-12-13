"""07.11: weight of the future-feature lines (hm12) as a function of the feed's future horizon. Honest val: each val feed gets the horizon drawn as in
research_claude/mk_hmatch.py (same rng seed and test horizon distribution), the hm line score for that feed is val_scores_h{H} (= runs/hm_* val_scores);
the hm group weight w(H) and the model k(H) vary with H. Also NDCG by horizon bucket: base-16 vs base+hm12, to see where the hm lines help.
research_fable/hm_horizon_w.{log,json}. Read-only."""

import json, os, sys, time, numpy as np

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


HS = [1, 3, 6, 12, 24, 48, 72]
probs = np.array(
    json.load(open(f"{RUNS}/fut2mix_m30c3_s0/result.json"))["probs"][: len(HS)]
)
probs = probs / probs.sum()
ver = np.random.default_rng(12345).choice(len(HS), size=nf, p=probs)
H = np.array(HS)[ver]
Hr = H[fidr]
log("horizon draw per feed (hours):", {h: round(float((H == h).mean()), 3) for h in HS})
# check the draw reproduces runs/hm_*: compare one line
chk = np.stack([np.load(f"{RUNS}/fut2full_m30c3_s0/val_scores_h{h}.npy") for h in HS])[
    ver[fidr], np.arange(len(y))
]
hm0 = np.load(f"{RUNS}/hm_fut2full_m30c3_s0/val_scores.npy")
log("draw reproduces hm_fut2full_m30c3_s0:", bool(np.array_equal(chk, hm0)))
W = {
    "lagc2": 1,
    "t4c4": 1,
    "n3ac2_lo": 1,
    "sslc3_lo": 1,
    "s103c4_lo": 1,
    "m17c3_lo": 2,
    "m24c2_lo": 2,
    "m28c3_lo": 1,
}
BR, BZ, BW = 0.0, 0.0, 0.0
for k, w_ in W.items():
    for i in (0, 1):
        r, z = rank_z(
            np.load(f"{RUNS}/ftval_{k}_s{i}/val_scores.npy").astype(np.float64)
        )
        BR = BR + w_ * r
        BZ = BZ + w_ * z
        BW += w_
HR, HZ, HN = 0.0, 0.0, 0
for n in [f"hm_fut2full_m30c3_s{i}" for i in range(6)] + [
    f"hm_fut2full_m33c3_s{i}" for i in range(6)
]:
    r, z = rank_z(np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64))
    HR = HR + r
    HZ = HZ + z
    HN += 1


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


def score(wh, kh, eps=0.6):
    """wh, kh: arrays per row (hm group weight per line, model k)"""
    Wt = BW + wh * HN
    R = (BR + wh * HR) / Wt
    Z = (BZ + wh * HZ) / Wt
    return R + eps * Z + corr + ext + kh * A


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
        f"{name:40s} {r['all']:.6f} / {r['early']:.6f} / {r['late']:.6f}"
        + (f"  d {r['d']:+.6f} (se {r['se']:.6f})" if "d" in r else "")
    )


one = np.ones(len(y))
rep("ref", ndcg(score(one, 0.3 * one)))
n_base = ndcg(score(0 * one, 0.3 * one))
rep("base 16 only", n_base)
# NDCG by horizon bucket: base vs best (ref)
byh = {}
for h in HS:
    m = H == h
    byh[str(h)] = {
        "feeds": int(m.sum()),
        "base": round(float(n_base[m].mean()), 5),
        "with hm12": round(float(TAB["ref"][m].mean()), 5),
        "gain": round(float((TAB["ref"] - n_base)[m].mean()), 5),
    }
OUT["by_horizon"] = byh
log("by horizon:", json.dumps(byh))
# weight schedules for the hm group by horizon
SCHED = {
    "w const 1": {h: 1.0 for h in HS},
    "w const 1.5": {h: 1.5 for h in HS},
    "w 0.5 short (<=6h)": {1: 0.5, 3: 0.5, 6: 0.5, 12: 1, 24: 1, 48: 1, 72: 1},
    "w 0 short (<=6h)": {1: 0, 3: 0, 6: 0, 12: 1, 24: 1, 48: 1, 72: 1},
    "w ramp 0.5..1.5": {1: 0.5, 3: 0.6, 6: 0.75, 12: 1.0, 24: 1.2, 48: 1.4, 72: 1.5},
    "w ramp 0..2": {1: 0, 3: 0.25, 6: 0.5, 12: 1.0, 24: 1.5, 48: 2.0, 72: 2.0},
    "w long 1.5 (>=24h)": {1: 1, 3: 1, 6: 1, 12: 1, 24: 1.5, 48: 1.5, 72: 1.5},
}
names = []
for sn, sc in SCHED.items():
    wh = np.array([sc[h] for h in HS])[ver][fidr].astype(float)
    nm = f"hm {sn}"
    names.append(nm)
    rep(nm, ndcg(score(wh, 0.3 * one)))
KSCH = {
    "k const 0.3": {h: 0.3 for h in HS},
    "k 0.15 short (<=6h)": {
        1: 0.15,
        3: 0.15,
        6: 0.15,
        12: 0.3,
        24: 0.3,
        48: 0.3,
        72: 0.3,
    },
    "k ramp 0.1..0.4": {1: 0.1, 3: 0.15, 6: 0.2, 12: 0.25, 24: 0.3, 48: 0.35, 72: 0.4},
    "k 0.4 long (>=48h)": {1: 0.3, 3: 0.3, 6: 0.3, 12: 0.3, 24: 0.3, 48: 0.4, 72: 0.4},
}
for sn, sc in KSCH.items():
    kh = np.array([sc[h] for h in HS])[ver][fidr].astype(float)
    nm = f"model {sn}"
    names.append(nm)
    rep(nm, ndcg(score(one, kh)))
# NOTE: the model adjustment A here is the full-future one (val has no truncated leak3/5); k(H) schedules only test whether the rows' horizon draw interacts via the hm lines - interpret with care
for pick, ev, nm in [
    (early_f, ~early_f, "early->late"),
    (~early_f, early_f, "late->early"),
]:
    best = max(names, key=lambda n: TAB[n][pick].mean())
    d = TAB[best][ev] - TAB["ref"][ev]
    log(
        f"honest {nm}: pick [{best}], gain on other half vs ref {d.mean():+.6f} (se {d.std() / np.sqrt(ev.sum()):.6f})"
    )
    OUT[f"honest|{nm}"] = {
        "pick": best,
        "d": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(ev.sum())), 6),
    }
# per-horizon gain of hm weight 1.5 vs 1 (where the extra weight helps)
n15 = TAB["hm w const 1.5"]
OUT["w1.5_vs_1_by_h"] = {
    str(h): round(float((n15 - TAB["ref"])[H == h].mean()), 5) for h in HS
}
log("hm w1.5 vs w1 by horizon:", OUT["w1.5_vs_1_by_h"])
json.dump(OUT, open("research_fable/hm_horizon_w.json", "w"), indent=1)
log("done")
