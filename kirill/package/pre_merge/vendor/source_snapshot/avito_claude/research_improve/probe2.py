"""09.11 (research_improve): which offline estimate orders the submitted recipes like public.
For each submitted recipe since 07.11 (json in research_claude/subs) compute: val as built (hm = horizon-matched OOF of future lines),
val_full (fut2full val_scores with full future, as public sees it), each all/early/late, lines-only variants (no layers, k 0),
and the same for unsent candidates. Fits public ~ a + b x estimate over sent recipes (residual sd, Spearman).
Writes research_improve/probe2.{log,json}. Read-only on runs/."""

import json, os, sys, time, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
from blend import RUNS, future_flags
from train_nn import Split

t0 = time.time()
OUT = {}
LOG = open("research_improve/probe2.log", "a")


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
# honest-horizon model adjustment (leak4hm), if present
AH = None
for cand in [
    "research_claude/adj/leak4hm_adj_val.npy",
    "research_fable/leak4hm_adj_val.npy",
]:
    if os.path.exists(cand):
        ah = np.load(cand).astype(np.float64)
        AH = np.where(ah != 0, ah - ah[ah != 0].mean(), 0.0)
        log("leak4hm from", cand, "cover", round(float((ah != 0).mean()), 4))
        break
CACHE = {}


def line(n):
    if n not in CACHE:
        p = f"{RUNS}/{n}/val_scores.npy"
        if not os.path.exists(p):
            return None
        CACHE[n] = rank_z(np.load(p).astype(np.float64))
    return CACHE[n]


SENT = {  # json name -> public (journal of the main session)
    "rh_hm12_e60": 0.3940891055,
    "m7_h12m33w1_e60k25": 0.3935551181,
    "rh_hm12_e60_f5nonight": 0.3940010430,
    "n7b_h12_h37w6": 0.3956769170,
    "p9_h37w6_h39w6": 0.3957460491,
    "q41_h37w6_h39w6_h41w6": 0.39628785783,
    "r40_q41_h40w9": 0.39611506039,
    "s42_q41_h42w9": 0.3975541334,
}
UNSENT = [
    "s42_q41_h40w6_h42w6",
    "s42_q41_h40w9_h42w9",
    "s42_q41_h42w12",
    "s42_q41_h42w15",
    "s42_q41_h42w6",
    "b42_h37w3_w3",
    "r40_q41_h40w6",
    "q41_h37w6_h41w12",
]


def recipe(name, mode):
    cfg = json.load(open(f"research_claude/subs/{name}.json"))
    c = cfg["cfg"]
    eps = c.get("z_eps", 0.6)
    k = c.get("k", 0.3)
    R = np.zeros(len(y))
    Z = np.zeros(len(y))
    W = 0.0
    miss = []
    for n, w in cfg["runs"]:
        nn = n
        if mode in ("full", "full_lines") and n.startswith("hm_fut2full_"):
            nn = n[3:]
        rz = line(nn)
        if rz is None:
            miss.append(nn)
            continue
        R += w * rz[0]
        Z += w * rz[1]
        W += w
    R /= W
    Z /= W
    if mode in ("hm_lines", "full_lines"):
        s = R + eps * Z
    elif mode == "hm_honest" and AH is not None:
        s = R + eps * Z + LAY + k * AH
    else:
        s = R + eps * Z + LAY + k * A
    return s, miss, c


MODES = ["hm", "full", "hm_lines", "full_lines"] + (
    ["hm_honest"] if AH is not None else []
)
TAB = {}
for name in list(SENT) + UNSENT:
    if not os.path.exists(f"research_claude/subs/{name}.json"):
        log("no json", name)
        continue
    row = {"public": SENT.get(name)}
    for mode in MODES:
        s, miss, c = recipe(name, mode)
        if miss:
            log("  missing", name, mode, miss[:4], len(miss))
        n = ndcg(s)
        row[mode] = {
            "all": round(float(n.mean()), 6),
            "early": round(float(n[early_f].mean()), 6),
            "late": round(float(n[~early_f].mean()), 6),
        }
        if name in SENT and mode in ("hm", "full"):
            TAB[(name, mode)] = n
    row["cfg"] = c
    OUT[name] = row
    log(
        f"{name:28s} pub {row['public'] if row['public'] else '-':<12} "
        + "  ".join(
            f"{m}: {row[m]['all']:.6f}/{row[m]['early']:.6f}/{row[m]['late']:.6f}"
            for m in MODES
        )
    )
log("=== fits public ~ a + b x estimate over sent recipes")
names = [n for n in SENT if n in OUT]
pub = np.array([SENT[n] for n in names])
FIT = {}


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


for mode in MODES:
    for half in ("all", "early", "late"):
        x = np.array([OUT[n][mode][half] for n in names])
        b, a = np.polyfit(x, pub, 1)
        res = pub - (a + b * x)
        FIT[f"{mode}|{half}"] = {
            "slope": round(float(b), 3),
            "intercept": round(float(a), 5),
            "resid_sd": round(float(res.std(ddof=2)), 6),
            "spearman": round(spearman(x, pub), 3),
            "pearson": round(float(np.corrcoef(x, pub)[0, 1]), 3),
        }
        log(
            f"  {mode:10s} {half:5s} slope {b:6.3f} resid sd {res.std(ddof=2):.6f} spearman {spearman(x, pub):+.3f} pearson {np.corrcoef(x, pub)[0, 1]:+.3f}"
        )
# last five (the capacity era) only
names5 = [
    n
    for n in [
        "n7b_h12_h37w6",
        "p9_h37w6_h39w6",
        "q41_h37w6_h39w6_h41w6",
        "r40_q41_h40w9",
        "s42_q41_h42w9",
    ]
    if n in OUT
]
pub5 = np.array([SENT[n] for n in names5])
for mode in MODES:
    for half in ("all", "early", "late"):
        x = np.array([OUT[n][mode][half] for n in names5])
        b, a = np.polyfit(x, pub5, 1)
        res = pub5 - (a + b * x)
        FIT[f"last5|{mode}|{half}"] = {
            "slope": round(float(b), 3),
            "resid_sd": round(float(res.std(ddof=2)), 6),
            "spearman": round(spearman(x, pub5), 3),
        }
        log(
            f"  last5 {mode:10s} {half:5s} slope {b:6.3f} resid sd {res.std(ddof=2):.6f} spearman {spearman(x, pub5):+.3f}"
        )
OUT["fit"] = FIT
log("=== per-feed se of deltas vs q41 (hm and full), sent and unsent")
ref = "q41_h37w6_h39w6_h41w6"
if ref in OUT:
    for mode in ("hm", "full"):
        sr, _, _ = recipe(ref, mode)
        nr = ndcg(sr)
        for name in list(SENT) + UNSENT:
            if name == ref or not os.path.exists(f"research_claude/subs/{name}.json"):
                continue
            s, _, _ = recipe(name, mode)
            d = ndcg(s) - nr
            OUT.setdefault("delta_vs_q41", {}).setdefault(name, {})[mode] = {
                "d": round(float(d.mean()), 6),
                "se": round(float(d.std() / np.sqrt(nf)), 6),
                "d_late": round(float(d[~early_f].mean()), 6),
            }
            log(
                f"  {mode:4s} {name:28s} d {d.mean():+.6f} (se {d.std() / np.sqrt(nf):.6f}) late {d[~early_f].mean():+.6f}  public d {('%+.5f' % (SENT[name] - SENT[ref])) if name in SENT else '-'}"
            )
json.dump(OUT, open("research_improve/probe2.json", "w"), indent=1, ensure_ascii=False)
log("DONE")
