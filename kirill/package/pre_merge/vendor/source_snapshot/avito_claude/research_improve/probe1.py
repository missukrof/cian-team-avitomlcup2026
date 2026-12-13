"""09.11 (research_improve): probes on the current best recipe s42_q41_h42w9 (val 0.399913, public 0.397554).
A reproduce; drop/only h42; B c2 snapshots of the big runs (ftval_m4*c2_lo) and strength of single big lines; C oracle ceiling of
reordering inside top-K (second-level idea); D positives outside top-10 of every line; E segment deltas h42 vs q41 (n_cand, cold share).
Writes research_improve/probe1.{log,json}. Read-only on runs/."""

import json, os, sys, time, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
from blend import RUNS, future_flags
from train_nn import Split

t0 = time.time()
OUT = {}
LOG = open("research_improve/probe1.log", "a")


def log(*a):
    s = " ".join(str(x) for x in a) + f" [{time.time() - t0:.0f}s]"
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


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


def ranks(s):
    o = np.lexsort((y, -s, fidr))
    rk = np.empty(len(s), np.int64)
    rk[o] = np.arange(len(s)) - va.c_off[fidr[o]]
    return rk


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


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0), hv


a3, _ = load_adj("leak3")
a4, hv = load_adj("leak4")
a5, _ = load_adj("leak5")
A = (a3 + a4 + a5) / 3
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
LAY = corr + ext
cfg = json.load(open("research_claude/subs/s42_q41_h42w9.json"))
NAMES = [r[0] for r in cfg["runs"]]
W0 = np.array([r[1] for r in cfg["runs"]], float)


def grp(n):
    if n.startswith("hm_fut2full_m"):
        return "h" + n.split("_m")[1].split("c")[0]
    return n.replace("ftval_", "").rsplit("_s", 1)[0]


GRP = np.array([grp(n) for n in NAMES])
EXTRA = {}
for m in ["37", "39", "40", "41", "42"]:
    for c in ["1", "2", "3"]:
        for s in (0, 1):
            n = f"ftval_m{m}c{c}_lo_s{s}"
            if os.path.exists(f"{RUNS}/{n}/val_scores.npy"):
                EXTRA.setdefault(f"m{m}c{c}lo", []).append(n)
log("extra sets found:", {k: len(v) for k, v in EXTRA.items()})
LR, LZ, LW, LN, LNM = [], [], [], [], []
for n, w, g in zip(NAMES, W0, GRP):
    s = np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64)
    r, z = rank_z(s)
    LR.append(r)
    LZ.append(z)
    LW.append(w)
    LN.append(g)
    LNM.append(n)
for g, names in EXTRA.items():
    for n in names:
        s = np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64)
        r, z = rank_z(s)
        LR.append(r)
        LZ.append(z)
        LW.append(0.0)
        LN.append(g)
        LNM.append(n)
LR = np.stack(LR)
LZ = np.stack(LZ)
LW = np.array(LW, float)
LN = np.array(LN)
log("lines", len(LW), "weight sum", LW.sum(), "groups", sorted(set(LN)))


def blend(w):
    m = w > 0
    ww = w[m]
    return (ww[:, None] * LR[m]).sum(0) / ww.sum(), (ww[:, None] * LZ[m]).sum(
        0
    ) / ww.sum()


def wset(**kw):
    w = LW.copy()
    for g, v in kw.items():
        w[LN == g] = v
    return w


TAB = {}


def rep(name, s, ref=None):
    n = ndcg(s) if s.ndim == 1 and len(s) == len(y) else s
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


def mix(w, eps=0.6, k=0.3, lay=True):
    R, Z = blend(w)
    return R + eps * Z + (LAY if lay else 0.0) + k * A


log("=== A. reproduce s42_q41_h42w9 and ablations")
REF = "ref s42_q41_h42w9"
S_REF = mix(LW)
N = rep(REF, S_REF)
rep("q41 (h42 w0)", mix(wset(h42=0)), REF)
rep(
    "drop all 16 base",
    mix(
        wset(
            lagc2=0,
            t4c4=0,
            n3ac2=0,
            sslc3=0,
            s103c4=0,
            m17c3_lo=0,
            m24c2_lo=0,
            m28c3_lo=0,
        )
    ),
    REF,
)
rep(
    "drop base + hm12 (h30, h33)",
    mix(
        wset(
            lagc2=0,
            t4c4=0,
            n3ac2=0,
            sslc3=0,
            s103c4=0,
            m17c3_lo=0,
            m24c2_lo=0,
            m28c3_lo=0,
            h30=0,
            h33=0,
        )
    ),
    REF,
)
rep(
    "big only equal w (h37 h39 h41 h42)",
    mix(
        wset(
            lagc2=0,
            t4c4=0,
            n3ac2=0,
            sslc3=0,
            s103c4=0,
            m17c3_lo=0,
            m24c2_lo=0,
            m28c3_lo=0,
            h30=0,
            h33=0,
            h42=6,
        )
    ),
    REF,
)
for g in ["h37", "h39", "h41", "h42"]:
    rep(f"group alone {g} (+layers, model)", mix(np.where(LN == g, 1.0, 0.0)))
log("=== B. single big lines (ftval lo, hm sid0) and c2 snapshots")
SINGLE = {}
for g in sorted(set(LN)):
    if (
        g.startswith("m4")
        or g.startswith("m3")
        or g in ("h37", "h39", "h40", "h41", "h42")
    ):
        for n in [x for x, gg in zip(LNM, LN) if gg == g][:2]:
            i = LNM.index(n)
            s = LR[i] + 0.6 * LZ[i] + LAY + 0.3 * A
            nn = ndcg(s)
            SINGLE[n] = {
                "all": round(float(nn.mean()), 6),
                "early": round(float(nn[early_f].mean()), 6),
                "late": round(float(nn[~early_f].mean()), 6),
            }
            log(
                f"  single {n:28s} {SINGLE[n]['all']:.6f} / {SINGLE[n]['early']:.6f} / {SINGLE[n]['late']:.6f}"
            )
OUT["single"] = SINGLE
for g in sorted(EXTRA):
    for w in [3, 6, 9]:
        rep(f"+{g} w{w}", mix(wset(**{g: w})), REF)
if "m42c2lo" in EXTRA and "m42c3lo" in EXTRA:
    rep("+m42c2lo w6 +m42c3lo w6", mix(wset(m42c2lo=6, m42c3lo=6)), REF)
    rep("+m42c2lo w9 (h42 w0)", mix(wset(m42c2lo=9, h42=0)), REF)
    rep(
        "+m42c2lo w6 +m42c1lo w3",
        mix(wset(m42c2lo=6, m42c1lo=3)) if "m42c1lo" in EXTRA else S_REF,
        REF,
    )
names_b = [n for n in TAB if n.startswith("+")]
for pick, ev, nm in [
    (early_f, ~early_f, "early->late"),
    (~early_f, early_f, "late->early"),
]:
    best = max(names_b, key=lambda n: TAB[n][pick].mean())
    d = TAB[best][ev] - TAB[REF][ev]
    log(
        f"  honest B {nm}: pick [{best}], gain on other half vs ref {d.mean():+.6f} (se {d.std() / np.sqrt(ev.sum()):.6f})"
    )
    OUT[f"honest|B|{nm}"] = {
        "pick": best,
        "d": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(ev.sum())), 6),
    }
log("=== B2. z-correlation between big lines (sid0) and old groups")
reps = {
    g: LNM.index([x for x, gg in zip(LNM, LN) if gg == g][0])
    for g in ["m17c3_lo", "h30", "h33", "h37", "h39", "h41", "h42"]
    + [k for k in EXTRA if k.endswith("c2lo")]
}
Zs = {g: LZ[i] for g, i in reps.items()}
CM = {}
for a in reps:
    CM[a] = {b: round(float(np.corrcoef(Zs[a], Zs[b])[0, 1]), 4) for b in reps}
    log("  corr", a, CM[a])
OUT["zcorr"] = CM
log(
    "=== C. oracle: reorder inside top-K of the final ranking (ceiling of a second level)"
)
RK = ranks(S_REF)
base = N.mean()
OUT["oracle_topk"] = {}
for K in [3, 5, 10, 20, 30]:
    s2 = S_REF.copy()
    inK = RK < K
    s2[inK] += (
        1e6 * y[inK]
    )  # positives inside top-K go first, order among the rest unchanged
    nn = ndcg(s2)
    OUT["oracle_topk"][K] = {
        "all": round(float(nn.mean()), 6),
        "gain": round(float(nn.mean() - base), 6),
        "pos_share_inK": round(float(y[inK].sum() / y.sum()), 4),
    }
    log(
        f"  oracle top-{K:2d}: {nn.mean():.6f} (+{nn.mean() - base:.6f}); positives inside top-{K}: {y[inK].sum() / y.sum():.3f}"
    )
# a partial oracle: the second level is right on only a fraction p of swaps -> linear share of the gain (informative only)
rk_pos = RK[y > 0]
OUT["pos_rank_hist"] = {
    "1": round(float((rk_pos == 0).mean()), 4),
    "2-3": round(float(((rk_pos >= 1) & (rk_pos <= 2)).mean()), 4),
    "4-10": round(float(((rk_pos >= 3) & (rk_pos <= 9)).mean()), 4),
    "11-30": round(float(((rk_pos >= 10) & (rk_pos <= 29)).mean()), 4),
    "31+": round(float((rk_pos >= 30).mean()), 4),
}
log("  positive rank histogram", OUT["pos_rank_hist"])
log("=== D. positives outside top-10 of every line")
ALLRK = np.stack([ranks(LR[i] + 0.6 * LZ[i]) for i in range(len(LNM)) if LW[i] > 0])
best_rk = ALLRK.min(0)
pos = y > 0
out10 = (best_rk[pos] >= 10).mean()
big = [
    i for i in range(len(LNM)) if LW[i] > 0 and LN[i] in ("h37", "h39", "h41", "h42")
]
best_big = np.stack(
    [
        ALLRK[j]
        for j, i in enumerate([i for i in range(len(LNM)) if LW[i] > 0])
        if i in big
    ]
).min(0)
OUT["invisible"] = {
    "outside_top10_all_lines": round(float(out10), 4),
    "outside_top10_big_lines": round(float((best_big[pos] >= 10).mean()), 4),
    "outside_top10_final": round(float((RK[pos] >= 10).mean()), 4),
}
log("  ", OUT["invisible"])
log("=== E. segment deltas h42 (s42 vs q41)")
NQ = TAB["q41 (h42 w0)"]
d = N - NQ
OUT["seg"] = {}
nc = va.n_cand
cold_p = os.path.exists("research_fable/_cold_val.npy")
if cold_p:
    cold = np.load("research_fable/_cold_val.npy")
    if len(cold) == len(y):
        cs = np.bincount(fidr, weights=cold.astype(float), minlength=nf) / nc
    else:
        cold_p = False
segs = {
    "ncand<=20": nc <= 20,
    "ncand 21-67": (nc > 20) & (nc <= 67),
    "ncand 68-200": (nc > 67) & (nc <= 200),
    "ncand>200": nc > 200,
    "early": early_f,
    "late": ~early_f,
}
if cold_p:
    segs.update(
        {
            "cold<0.2": cs < 0.2,
            "cold 0.2-0.35": (cs >= 0.2) & (cs < 0.35),
            "cold 0.35-0.5": (cs >= 0.35) & (cs < 0.5),
            "cold>=0.5": cs >= 0.5,
        }
    )
for k, m in segs.items():
    OUT["seg"][k] = {
        "feeds": int(m.sum()),
        "ndcg": round(float(N[m].mean()), 5),
        "d": round(float(d[m].mean()), 5),
        "se": round(float(d[m].std() / np.sqrt(max(m.sum(), 1))), 5),
    }
    log(
        f"  {k:14s} feeds {m.sum():6d} ndcg {N[m].mean():.5f} d {d[m].mean():+.5f} (se {d[m].std() / np.sqrt(max(m.sum(), 1)):.5f})"
    )
json.dump(OUT, open("research_improve/probe1.json", "w"), indent=1, ensure_ascii=False)
log("DONE")
