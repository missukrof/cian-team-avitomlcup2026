"""07.11: anatomy of the best submission on val (sub_rh_hm12_e60: 16 base lines + 12 future-feature lines (hm), eps 0.6, ext buckets, k 0.3 x avg(v3,v4,v5)).
A ablations and per-feed oracles (upper bounds); B where positives land and what they are; C feed-level losses by segment; D margins at the top;
E line agreement on positives (what blending can still fix); F val vs test distributions. research_fable/best_anatomy.{log,json}. Read-only."""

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
log("val keys", sorted(va.a.keys()))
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
    return rk  # 0-based, ties: negatives first (as the metric)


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
}
LR, LZ, LW, LN, RAW = [], [], [], [], []
for g, (names, w) in GROUPS.items():
    for n in names:
        s = np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64)
        r, z = rank_z(s)
        LR.append(r)
        LZ.append(z)
        LW.append(w)
        LN.append(g)
        RAW.append(s)
LR = np.stack(LR)
LZ = np.stack(LZ)
LW = np.array(LW, float)
LN = np.array(LN)
log("lines", len(LW), "weight sum", LW.sum())


def blend(mask=None):
    m = np.ones(len(LW), bool) if mask is None else mask
    w = LW[m]
    return (w[:, None] * LR[m]).sum(0) / w.sum(), (w[:, None] * LZ[m]).sum(0) / w.sum()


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
ext = np.zeros(len(y))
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
R, Z = blend()
S = R + 0.6 * Z + corr + ext + 0.3 * A
N = ndcg(S)
RK = ranks(S)


def rep(name, n, ref=N):
    d = n - ref
    r = {
        "all": round(float(n.mean()), 6),
        "early": round(float(n[early_f].mean()), 6),
        "late": round(float(n[~early_f].mean()), 6),
        "d": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(nf)), 6),
    }
    OUT[name] = r
    log(
        f"{name:46s} {r['all']:.6f} / {r['early']:.6f} / {r['late']:.6f}  d {r['d']:+.6f} (se {r['se']:.6f})"
    )
    return n


log("=== A. ablations of the best recipe")
rep("best", N)
rep("no z (eps 1e-7)", ndcg(R + 1e-7 * Z + corr + ext + 0.3 * A))
rep("no ext buckets", ndcg(R + 0.6 * Z + corr + 0.3 * A))
rep("no model", ndcg(R + 0.6 * Z + corr + ext))
rep("no future flags corr", ndcg(R + 0.6 * Z + ext + 0.3 * A))
rep("no rank (pure z 0.6 scale)", ndcg(0.6 * Z + corr + ext + 0.3 * A))
for g in GROUPS:
    Rg, Zg = blend(LN != g)
    rep(f"drop group {g}", ndcg(Rg + 0.6 * Zg + corr + ext + 0.3 * A))
log("=== A2. per-feed oracles (upper bounds, not achievable)")
cands = {
    f"eps{e}": ndcg(R + e * Z + corr + ext + 0.3 * A)
    for e in [0.05, 0.3, 0.6, 1.0, 2.0]
}
rep("oracle per-feed eps", np.max(np.stack(list(cands.values())), 0))
cands = {
    f"k{k}": ndcg(R + 0.6 * Z + corr + ext + k * A) for k in [0.0, 0.15, 0.3, 0.45, 0.6]
}
rep("oracle per-feed k", np.max(np.stack(list(cands.values())), 0))
single = np.stack(
    [ndcg(LR[i] + 0.6 * LZ[i] + corr + ext + 0.3 * A) for i in range(len(LW))]
)
rep("oracle best single line per feed", single.max(0))
rep("mean single line", single.mean(0))
grp = {
    g: ndcg((lambda rz: rz[0] + 0.6 * rz[1] + corr + ext + 0.3 * A)(blend(LN == g)))
    for g in GROUPS
}
rep("oracle best group per feed", np.max(np.stack(list(grp.values())), 0))
for g, n in grp.items():
    OUT[f"group alone {g}"] = round(float(n.mean()), 6)
log("group alone:", {g: round(float(n.mean()), 5) for g, n in grp.items()})
log("=== B. positives: where they land and what they are")
P = y > 0
rk = RK[P]
nc = va.n_cand[fidr][P]
nh = va.n_hist[fidr][P]
cold = np.load("runs/_cold_val.npy").astype(bool)
h_item = np.asarray(va.a["h_item"])
c_item = np.asarray(va.a["c_item"])
inhist = np.zeros(len(y), bool)
for i in range(nf):
    hs = set(h_item[va.h_off[i] : va.h_off[i + 1]].tolist())
    cs = slice(va.c_off[i], va.c_off[i + 1])
    inhist[cs] = np.fromiter((x in hs for x in c_item[cs]), bool, va.n_cand[i])
zdis = LZ.std(0)  # disagreement of lines (std of z over 28 lines)
top10 = np.stack([ranks(LR[i] + 1e-7 * LZ[i]) for i in range(len(LW))]) < 10
agree = top10.sum(0)  # how many lines put the row in their own top-10
rb = np.digitize(rk, [1, 3, 10, 30])
labels = ["1", "2-3", "4-10", "11-30", "31+"]
gain = disc[0] * 0 + 1.0 / np.log2(rk + 2.0)
ideal = np.ones(len(rk))
tab = {}
for b, lab in enumerate(labels):
    m = rb == b
    tab[lab] = {
        "share_pos": round(float(m.mean()), 4),
        "dcg_share": round(float(gain[m].sum() / gain.sum()), 4),
        "lost_vs_rank1": round(float((1 - gain[m]).sum() / len(rk)), 4),
    }
OUT["pos_rank_hist"] = tab
log("positives by final rank:", json.dumps(tab))


def seg_rate(name, cond_rows):
    """share of positives with final rank > 10, by a per-positive condition"""
    res = {}
    for k, m in cond_rows.items():
        if m.sum() > 30:
            res[k] = {
                "n": int(m.sum()),
                "rank>10": round(float((rk[m] > 9).mean()), 3),
                "rank1": round(float((rk[m] == 0).mean()), 3),
                "mean_gain": round(float(gain[m].mean()), 3),
            }
    OUT[f"pos_seg|{name}"] = res
    log(f"positives by {name}:", json.dumps(res))


seg_rate("cold", {"cold": cold[P], "warm": ~cold[P]})
seg_rate("in own history", {"yes": inhist[P], "no": ~inhist[P]})
seg_rate(
    "n_cand",
    {
        "<=20": nc <= 20,
        "21-67": (nc > 20) & (nc <= 67),
        "68-200": (nc > 67) & (nc <= 200),
        ">200": nc > 200,
    },
)
seg_rate(
    "n_hist", {"<=20": nh <= 20, "21-100": (nh > 20) & (nh <= 100), ">100": nh > 100}
)
seg_rate(
    "f5 bucket group",
    {
        "none": bE[P] >= 15,
        "<30m": bE[P] <= 2,
        "30m-24h": (bE[P] >= 3) & (bE[P] <= 8),
        "1-2d": (bE[P] >= 9) & (bE[P] <= 11),
        "2-4d": (bE[P] >= 12) & (bE[P] <= 14),
    },
)
seg_rate(
    "model adj sign (covered)",
    {
        "adj>0.2": (A[P] > 0.2) & hv[P],
        "adj -0.2..0.2": (np.abs(A[P]) <= 0.2) & hv[P],
        "adj<-0.2": (A[P] < -0.2) & hv[P],
        "uncovered": ~hv[P],
    },
)
qd = np.quantile(zdis[P], [0.25, 0.5, 0.75])
seg_rate(
    "line disagreement (std z) quartile",
    {
        "q1 low": zdis[P] <= qd[0],
        "q2": (zdis[P] > qd[0]) & (zdis[P] <= qd[1]),
        "q3": (zdis[P] > qd[1]) & (zdis[P] <= qd[2]),
        "q4 high": zdis[P] > qd[2],
    },
)
seg_rate(
    "lines with row in own top-10 (of 28)",
    {
        "0": agree[P] == 0,
        "1-7": (agree[P] >= 1) & (agree[P] <= 7),
        "8-20": (agree[P] >= 8) & (agree[P] <= 20),
        "21-28": agree[P] >= 21,
    },
)
seg_rate("future flag (in later feed history)", {"yes": fh[P], "no": ~fh[P]})
log("=== C. feeds: NDCG distribution and losses by segment")
cs = np.bincount(fidr, weights=cold.astype(float), minlength=nf) / va.n_cand
nhf = np.asarray(va.n_hist)
ncf = va.n_cand
ql = {
    "ndcg=1": float((N > 0.999).mean()),
    "ndcg<0.1": float((N < 0.1).mean()),
    "0.1-0.5": float(((N >= 0.1) & (N < 0.5)).mean()),
    "0.5-0.999": float(((N >= 0.5) & (N <= 0.999)).mean()),
}
OUT["ndcg_dist"] = {k: round(v, 4) for k, v in ql.items()}
log("feed NDCG distribution:", OUT["ndcg_dist"])
segs = {
    "hist<=20": nhf <= 20,
    "hist21-100": (nhf > 20) & (nhf <= 100),
    "hist>100": nhf > 100,
    "cold<0.2": cs < 0.2,
    "cold0.2-0.35": (cs >= 0.2) & (cs < 0.35),
    "cold0.35-0.5": (cs >= 0.35) & (cs < 0.5),
    "cold>=0.5": cs >= 0.5,
    "ncand<=20": ncf <= 20,
    "ncand21-67": (ncf > 20) & (ncf <= 67),
    "ncand68-200": (ncf > 67) & (ncf <= 200),
    "ncand>200": ncf > 200,
    "1pos": npos == 1,
    "2-3pos": (npos >= 2) & (npos <= 3),
    "4+pos": npos >= 4,
    "early": early_f,
    "late": ~early_f,
}
st = {}
for k, m in segs.items():
    st[k] = {
        "feeds": int(m.sum()),
        "ndcg": round(float(N[m].mean()), 4),
        "share_of_loss": round(float((1 - N[m]).sum() / (1 - N).sum()), 3),
        "ndcg<0.1": round(float((N[m] < 0.1).mean()), 3),
    }
OUT["feed_segments"] = st
log("feed segments:", json.dumps(st))
log("=== D. margins at the top")
o = np.lexsort((y, -S, fidr))
Ss = S[o]
top1 = Ss[va.c_off[:-1]]
pos2 = P & (RK >= 1) & (RK <= 2)
gap = (top1[fidr] - S)[pos2]
OUT["margin_pos_rank2_3"] = {
    "n": int(pos2.sum()),
    "gap_p25": round(float(np.percentile(gap, 25)), 4),
    "gap_p50": round(float(np.percentile(gap, 50)), 4),
    "gap_p75": round(float(np.percentile(gap, 75)), 4),
    "share_gap<0.02": round(float((gap < 0.02).mean()), 3),
}
log(
    "gap of positives at rank 2-3 to the top score (score units: rank 0-1 + 0.6 z):",
    OUT["margin_pos_rank2_3"],
)
neg1 = (
    (RK == 0) & (y == 0) & (npos[fidr] > 0)
)  # negative at rank 1 in a feed with positives
OUT["neg_at_rank1"] = {
    "feeds_share": round(float(neg1.sum() / (npos > 0).sum()), 3),
    "cold": round(float(cold[neg1].mean()), 3),
    "inhist": round(float(inhist[neg1].mean()), 3),
    "future_flag": round(float(fh[neg1].mean()), 3),
    "adj>0.2": round(float((A[neg1] > 0.2).mean()), 3),
    "f5 bucket not none": round(float((bE[neg1] < 15).mean()), 3),
}
OUT["pos_at_rank1"] = {
    "cold": round(float(cold[P & (RK == 0)].mean()), 3),
    "inhist": round(float(inhist[P & (RK == 0)].mean()), 3),
    "future_flag": round(float(fh[P & (RK == 0)].mean()), 3),
    "adj>0.2": round(float((A[P & (RK == 0)] > 0.2).mean()), 3),
    "f5 bucket not none": round(float((bE[P & (RK == 0)] < 15).mean()), 3),
}
OUT["all_rows"] = {
    "cold": round(float(cold.mean()), 3),
    "inhist": round(float(inhist.mean()), 3),
    "future_flag": round(float(fh.mean()), 4),
    "adj>0.2": round(float((A > 0.2).mean()), 3),
    "f5 bucket not none": round(float((bE < 15).mean()), 3),
}
log("negatives at rank 1:", OUT["neg_at_rank1"])
log("positives at rank 1:", OUT["pos_at_rank1"])
log("all rows:", OUT["all_rows"])
log("=== E. agreement: what blending can still fix")
pos_top = top10[:, P]
maj = pos_top.mean(0)
OUT["agreement"] = {
    "pos_no_line_top10": round(float((agree[P] == 0).mean()), 4),
    "pos_all_lines_top10": round(float((agree[P] == 28).mean()), 4),
    "pos_majority_top10_but_final>10": round(
        float(((maj >= 0.5) & (rk > 9)).mean()), 4
    ),
    "pos_minority_top10_but_final<=10": round(
        float(((maj < 0.5) & (maj > 0) & (rk <= 9)).mean()), 4
    ),
    "pos_final_top10": round(float((rk <= 9).mean()), 4),
    "pos_any_line_top10": round(float((agree[P] > 0).mean()), 4),
}
log("agreement:", OUT["agreement"])
best_rank_any = np.stack([ranks(LR[i] + 1e-7 * LZ[i]) for i in range(len(LW))]).min(0)
OUT["oracle_rank"] = {
    "pos_mean_final_gain": round(float(gain.mean()), 4),
    "pos_mean_gain_if_best_line_rank": round(
        float((1 / np.log2(best_rank_any[P] + 2.0)).mean()), 4
    ),
}
log("oracle rank (best line per row):", OUT["oracle_rank"])
json.dump(OUT, open("research_fable/best_anatomy.json", "w"), indent=1)
log("done")
