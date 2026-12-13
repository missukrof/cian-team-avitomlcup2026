"""09.11 (research_improve, probe5): weight soups (ftval_soup_m4xc23_lo) in the current best recipe s42_q41_h42w9 (val 0.399913, public 0.397554).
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
LOG = open("research_improve/probe5b.log", "a")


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
cfg = json.load(open("research_claude/subs/s42_q41_h40w6_h42w6.json"))
NAMES = [r[0] for r in cfg["runs"]]
W0 = np.array([r[1] for r in cfg["runs"]], float)


def grp(n):
    if n.startswith("hm_fut2full_m"):
        return "h" + n.split("_m")[1].split("c")[0]
    return n.replace("ftval_", "").rsplit("_s", 1)[0]


GRP = np.array([grp(n) for n in NAMES])
EXTRA = {}
for m in ["40", "41", "42"]:
    for s in (0, 1):
        n = f"ftval_soup_m{m}c23_lo_s{s}"
        if os.path.exists(f"{RUNS}/{n}/val_scores.npy"):
            EXTRA.setdefault(f"soup{m}", []).append(n)
    for c in ("2", "3"):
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
log("lines", len(LW), "weight sum", LW.sum())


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
        f"{name:50s} {r['all']:.6f} / {r['early']:.6f} / {r['late']:.6f}"
        + (f"  d {r['d']:+.6f} (se {r['se']:.6f})" if "d" in r else "")
    )
    return n


def mix(w, eps=0.6, k=0.3, lay=True):
    R, Z = blend(w)
    return R + eps * Z + (LAY if lay else 0.0) + k * A


def mixl(w):
    R, Z = blend(w)
    return R + 0.6 * Z


log("=== singles (with layers)")
for g in sorted(EXTRA):
    for n in EXTRA[g]:
        i = LNM.index(n)
        nn = ndcg(LR[i] + 0.6 * LZ[i] + LAY + 0.3 * A)
        OUT[f"single {n}"] = round(float(nn.mean()), 6)
        log(
            f"  single {n:28s} {nn.mean():.6f} / {nn[early_f].mean():.6f} / {nn[~early_f].mean():.6f}"
        )
log("=== full recipe: ref and additions")
REF = "ref s42_q41_h40w6_h42w6"
rep(REF, mix(LW))
for g in [k for k in sorted(EXTRA) if k.startswith("soup")]:
    for w in [3, 6, 9, 12]:
        rep(f"+{g} w{w}", mix(wset(**{g: w})), REF)
rep("+soup40 w6 +soup41 w6 +soup42 w6", mix(wset(soup40=6, soup41=6, soup42=6)), REF)
rep("+soup42 w9, h42 w0", mix(wset(soup42=9, h42=0)), REF)
rep("+soup41 w9, h41 w0", mix(wset(soup41=9, h41=0)), REF)
rep(
    "+all soups w6, h40-42 w0",
    mix(wset(soup40=6, soup41=6, soup42=6, h41=0, h42=0)),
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
        f"  honest {nm}: pick [{best}], gain on other half {d.mean():+.6f} (se {d.std() / np.sqrt(ev.sum()):.6f})"
    )
    OUT[f"honest|{nm}"] = {"pick": best, "d": round(float(d.mean()), 6)}
log("=== lines only (rank + 0.6 z, no layers): ref and additions")
REFL = "lines ref s42"
rep(REFL, mixl(LW))
for g in [k for k in sorted(EXTRA) if k.startswith("soup")]:
    for w in [6, 9]:
        rep(f"lines +{g} w{w}", mixl(wset(**{g: w})), REFL)
rep("lines +all soups w6", mixl(wset(soup40=6, soup41=6, soup42=6)), REFL)
json.dump(OUT, open("research_improve/probe5b.json", "w"), indent=1, ensure_ascii=False)
log("DONE")
