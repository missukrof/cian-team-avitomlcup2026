"""09.11 (research_improve, probe3): feed-reweighted val (w_pub.npy = weights under public cold share; ncand-matched) - which offline estimate orders the submitted recipes like public.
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
LOG = open("research_improve/probe3.log", "a")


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


MODES = ["hm", "hm_lines", "hm_honest"]
wp = np.load("research_fable/w_pub.npy").astype(np.float64)
assert len(wp) == nf, wp.shape
wp = wp / wp.mean()
# weights matching public n_cand distribution (test pack) on top of cold weights
te = Split("test", False)
nct = np.asarray(te.n_cand)
ncv = np.asarray(va.n_cand)
edges = [0, 10, 20, 40, 67, 100, 150, 200, 250, 400]
bt = np.digitize(nct, edges)
bv = np.digitize(ncv, edges)
wn = np.ones(nf)
for b in np.unique(bv):
    wn[bv == b] = (bt == b).mean() / max((bv == b).mean(), 1e-9)
log(
    "ncand reweight: bins",
    {
        int(b): round(float((bt == b).mean() / max((bv == b).mean(), 1e-9)), 3)
        for b in np.unique(bv)
    },
)
WS = {
    "plain": np.ones(nf),
    "w_pub(cold)": wp,
    "w_ncand": wn,
    "w_pub x w_ncand": wp * wn / (wp * wn).mean(),
}
names = [n for n in SENT if os.path.exists(f"research_claude/subs/{n}.json")]
pub = np.array([SENT[n] for n in names])
names5 = [
    n
    for n in [
        "n7b_h12_h37w6",
        "p9_h37w6_h39w6",
        "q41_h37w6_h39w6_h41w6",
        "r40_q41_h40w9",
        "s42_q41_h42w9",
    ]
]
pub5 = np.array([SENT[n] for n in names5])


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


ND = {}
for name in names + ["s42_q41_h40w6_h42w6", "s42_q41_h40w9_h42w9", "s42_q41_h42w12"]:
    for mode in MODES:
        s, miss, c = recipe(name, mode)
        ND[(name, mode)] = ndcg(s)
for mode in MODES:
    for wname, w in WS.items():
        for half, m in (("all", np.ones(nf, bool)), ("late", ~early_f)):
            x = np.array([np.average(ND[(n, mode)][m], weights=w[m]) for n in names])
            b, a = np.polyfit(x, pub, 1)
            res = pub - (a + b * x)
            x5 = np.array([np.average(ND[(n, mode)][m], weights=w[m]) for n in names5])
            b5, a5 = np.polyfit(x5, pub5, 1)
            res5 = pub5 - (a5 + b5 * x5)
            vals = " ".join(f"{v:.5f}" for v in x5)
            OUT[f"{mode}|{wname}|{half}"] = {
                "resid_sd8": round(float(res.std(ddof=2)), 6),
                "spearman8": round(spearman(x, pub), 3),
                "resid_sd5": round(float(res5.std(ddof=2)), 6),
                "spearman5": round(spearman(x5, pub5), 3),
                "last5": [round(float(v), 6) for v in x5],
            }
            log(
                f"  {mode:9s} {wname:16s} {half:4s} 8: resid {res.std(ddof=2):.6f} sp {spearman(x, pub):+.2f} | last5: resid {res5.std(ddof=2):.6f} sp {spearman(x5, pub5):+.2f} | n7b p9 q41 r40 s42: {vals}"
            )
for name in ["s42_q41_h40w6_h42w6", "s42_q41_h40w9_h42w9", "s42_q41_h42w12"]:
    for mode in MODES:
        d = ND[(name, mode)] - ND[("q41_h37w6_h39w6_h41w6", mode)]
        log(
            f"  unsent {name:24s} {mode:9s} d vs q41 plain {d.mean():+.6f} | w_pub {np.average(d, weights=wp):+.6f} | w_pub x w_ncand {np.average(d, weights=wp * wn):+.6f}"
        )
json.dump(OUT, open("research_improve/probe3.json", "w"), indent=1, ensure_ascii=False)
log("DONE")
