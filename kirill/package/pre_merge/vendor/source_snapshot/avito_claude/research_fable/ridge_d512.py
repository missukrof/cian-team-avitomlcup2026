"""08.11: the new best recipe n7b_h12_h37w6 (16 base + hm12 w1 + 6 hm_fut2full_m37c3 (d512 x 8) w6, eps 0.6, k 0.3, avg v3,v4,v5, ext; val 0.398855, public 0.395677)
A reproduce + ablations (groups, all base, hm12, h37 only); B extra sets (ftval_m37c3_lo, h38, m38 lo) and h37 weight; C eps x k grid on the new composition, honest by halves;
D anatomy with the capacity line: agreement over 34 lines, positives seen only by h37, segment deltas vs the previous best (rh_hm12_e60); E diversity of h37 vs old lines.
research_fable/ridge_d512.{log,json}. Read-only on runs/."""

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
    "h37": ([f"hm_fut2full_m37c3_s{i}" for i in range(6)], 6),
}
EXTRA = {
    "m37lo": [f"ftval_m37c3_lo_s{i}" for i in (0, 1)],
    "h38": [f"hm_fut2full_m38c3_s{i}" for i in range(6)],
    "m38lo": [f"ftval_m38c3_lo_s{i}" for i in (0, 1)],
}
LR, LZ, LW, LN, LNM = [], [], [], [], []
for g, (names, w) in list(GROUPS.items()) + [(k, (v, 0)) for k, v in EXTRA.items()]:
    for n in names:
        s = np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64)
        r, z = rank_z(s)
        LR.append(r)
        LZ.append(z)
        LW.append(w)
        LN.append(g)
        LNM.append(n)
LR = np.stack(LR)
LZ = np.stack(LZ)
LW = np.array(LW, float)
LN = np.array(LN)
log("lines", len(LW), "weight sum", LW.sum(), "(extra sets at weight 0)")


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
TAB = {}


def rep(name, s, ref=None, eps=None):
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
        f"{name:52s} {r['all']:.6f} / {r['early']:.6f} / {r['late']:.6f}"
        + (f"  d {r['d']:+.6f} (se {r['se']:.6f})" if "d" in r else "")
    )
    return n


def mix(w, eps=0.6, k=0.3, lay=True):
    R, Z = blend(w)
    return R + eps * Z + (LAY if lay else 0.0) + k * A


log("=== A. reproduce and ablations (eps 0.6, k 0.3)")
REF = "ref n7b_h12_h37w6"
N = rep(REF, mix(LW))
RK = ranks(mix(LW))
PREV = "prev best rh_hm12_e60 (h37 w0)"
NP = rep(PREV, mix(wset(h37=0)), REF)
rep("no model (k 0)", mix(LW, k=0.0), REF)
rep("no layers, no model (lines only)", mix(LW, k=0.0, lay=False), REF)
rep("no z (eps 1e-7)", mix(LW, eps=1e-7), REF)
rep("no rank (pure 0.6 z)", (lambda rz: 0.6 * rz[1] + LAY + 0.3 * A)(blend(LW)), REF)
for g in GROUPS:
    if g != "h37":
        rep(f"drop group {g}", mix(wset(**{g: 0})), REF)
rep(
    "drop all 16 base lines (hm12 + h37)",
    mix(wset(lagc2=0, t4c4=0, n3ac2=0, sslc3=0, s103c4=0, m17c3=0, m24c2=0, m28c3=0)),
    REF,
)
rep(
    "h37 only (+ layers, model)",
    mix(
        wset(
            lagc2=0,
            t4c4=0,
            n3ac2=0,
            sslc3=0,
            s103c4=0,
            m17c3=0,
            m24c2=0,
            m28c3=0,
            hm12=0,
        )
    ),
    REF,
)
rep(
    "h37 only, lines only",
    mix(
        wset(
            lagc2=0,
            t4c4=0,
            n3ac2=0,
            sslc3=0,
            s103c4=0,
            m17c3=0,
            m24c2=0,
            m28c3=0,
            hm12=0,
        ),
        k=0.0,
        lay=False,
    ),
    REF,
)
rep("16 base + h37 (no hm12)", mix(wset(hm12=0)), REF)
log("=== B. h37 weight and extra sets")
for w in [2, 3, 4, 6, 8, 10, 15]:
    rep(f"h37 w{w}", mix(wset(h37=w)), REF)
for s in EXTRA:
    rep(
        f"group alone {s} (+layers, model)",
        (lambda rz: rz[0] + 0.6 * rz[1] + LAY + 0.3 * A)(
            blend(np.where(LN == s, 1.0, 0.0))
        ),
    )
    for w in [1, 2, 4, 6]:
        rep(f"+{s} w{w}", mix(wset(**{s: w})), REF)
rep("+m37lo w6 +h37 w6", mix(wset(m37lo=6)), REF)
rep("+h38 w2 +m38lo w2", mix(wset(h38=2, m38lo=2)), REF)
for pick, ev, nm in [
    (early_f, ~early_f, "early->late"),
    (~early_f, early_f, "late->early"),
]:
    names = [n for n in TAB if n.startswith("+") or n.startswith("h37 w")]
    best = max(names, key=lambda n: TAB[n][pick].mean())
    d = TAB[best][ev] - TAB[REF][ev]
    log(
        f"  honest B {nm}: pick [{best}], gain on other half vs ref {d.mean():+.6f} (se {d.std() / np.sqrt(ev.sum()):.6f})"
    )
    OUT[f"honest|B|{nm}"] = {
        "pick": best,
        "d": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(ev.sum())), 6),
    }
log("=== C. eps x k grid on the new composition")
EPS = [0.3, 0.45, 0.6, 0.8, 1.0, 1.5]
KS = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
R0, Z0 = blend(LW)
gnames = []
for eps in EPS:
    for k in KS:
        nm = f"grid eps{eps} k{k}"
        gnames.append(nm)
        rep(nm, R0 + eps * Z0 + LAY + k * A, REF)
for pick, ev, nm in [
    (early_f, ~early_f, "early->late"),
    (~early_f, early_f, "late->early"),
]:
    best = max(gnames, key=lambda n: TAB[n][pick].mean())
    d = TAB[best][ev] - TAB[REF][ev]
    log(
        f"  honest C {nm}: pick [{best}], gain on other half vs ref {d.mean():+.6f} (se {d.std() / np.sqrt(ev.sum()):.6f})"
    )
    OUT[f"honest|C|{nm}"] = {
        "pick": best,
        "d": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(ev.sum())), 6),
    }
log("=== D. anatomy with the capacity line")
P = y > 0
rk = RK[P]
rkp = ranks(mix(wset(h37=0)))[P]
gain = 1.0 / np.log2(rk + 2.0)
gainp = 1.0 / np.log2(rkp + 2.0)
rb = np.digitize(rk, [1, 3, 10, 30])
labels = ["1", "2-3", "4-10", "11-30", "31+"]
tab = {}
for b, lab in enumerate(labels):
    m = rb == b
    mp = np.digitize(rkp, [1, 3, 10, 30]) == b
    tab[lab] = {
        "share_pos": round(float(m.mean()), 4),
        "prev_share_pos": round(float(mp.mean()), 4),
        "dcg_share": round(float(gain[m].sum() / gain.sum()), 4),
    }
OUT["pos_rank_hist"] = tab
log("positives by final rank (new / prev):", json.dumps(tab))
old = np.isin(LN, [g for g in GROUPS if g != "h37"])
new = LN == "h37"
top10 = np.stack([ranks(LR[i] + 1e-7 * LZ[i]) for i in range(len(LW))]) < 10
agree_old = top10[old].sum(0)
agree_new = top10[new].sum(0)
agree_all = top10[old | new].sum(0)
OUT["agreement"] = {
    "pos_no_old_line_top10": round(float((agree_old[P] == 0).mean()), 4),
    "pos_no_line_top10_of_34": round(float((agree_all[P] == 0).mean()), 4),
    "pos_only_h37_sees (no old, >=1 h37)": round(
        float(((agree_old[P] == 0) & (agree_new[P] >= 1)).mean()), 4
    ),
    "pos_h37_all6_top10": round(float((agree_new[P] == 6).mean()), 4),
    "pos_final_top10": round(float((rk <= 9).mean()), 4),
    "prev_pos_final_top10": round(float((rkp <= 9).mean()), 4),
    "pos_old_majority_top10_but_h37_none": round(
        float(((agree_old[P] >= 14) & (agree_new[P] == 0)).mean()), 4
    ),
}
log("agreement:", OUT["agreement"])
m_only = (agree_old[P] == 0) & (agree_new[P] >= 1)
OUT["only_h37_rows"] = {
    "n": int(m_only.sum()),
    "final_rank<=10": round(float((rk[m_only] <= 9).mean()), 3),
    "prev_rank<=10": round(float((rkp[m_only] <= 9).mean()), 3),
    "mean_gain": round(float(gain[m_only].mean()), 3),
    "prev_mean_gain": round(float(gainp[m_only].mean()), 3),
}
log("positives only h37 sees:", OUT["only_h37_rows"])
cold = np.load("runs/_cold_val.npy").astype(bool)
nc = va.n_cand[fidr][P]
nh = np.asarray(va.n_hist)[fidr][P]


def seg_pos(name, conds):
    res = {}
    for k_, m in conds.items():
        if m.sum() > 30:
            res[k_] = {
                "n": int(m.sum()),
                "rank>10": round(float((rk[m] > 9).mean()), 3),
                "prev_rank>10": round(float((rkp[m] > 9).mean()), 3),
                "d_gain": round(float((gain[m] - gainp[m]).mean()), 4),
            }
    OUT[f"pos_seg|{name}"] = res
    log(f"positives by {name}:", json.dumps(res))


seg_pos("cold", {"cold": cold[P], "warm": ~cold[P]})
seg_pos(
    "n_cand",
    {
        "<=20": nc <= 20,
        "21-67": (nc > 20) & (nc <= 67),
        "68-200": (nc > 67) & (nc <= 200),
        ">200": nc > 200,
    },
)
seg_pos(
    "n_hist", {"<=20": nh <= 20, "21-100": (nh > 20) & (nh <= 100), ">100": nh > 100}
)
seg_pos(
    "old lines with row in top-10 (of 28)",
    {
        "0": agree_old[P] == 0,
        "1-7": (agree_old[P] >= 1) & (agree_old[P] <= 7),
        "8-20": (agree_old[P] >= 8) & (agree_old[P] <= 20),
        "21-28": agree_old[P] >= 21,
    },
)
cs = np.bincount(fidr, weights=cold.astype(float), minlength=nf) / va.n_cand
nhf = np.asarray(va.n_hist)
ncf = va.n_cand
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
for k_, m in segs.items():
    d = N[m] - NP[m]
    st[k_] = {
        "feeds": int(m.sum()),
        "ndcg": round(float(N[m].mean()), 4),
        "d_vs_prev": round(float(d.mean()), 5),
        "se": round(float(d.std() / np.sqrt(m.sum())), 5),
        "share_of_loss": round(float((1 - N[m]).sum() / (1 - N).sum()), 3),
    }
OUT["feed_segments"] = st
log("feed segments (new best, delta vs prev):", json.dumps(st))
log("=== E. diversity of h37 vs old lines")
Zold = LZ[old].mean(0)
Zh37 = LZ[new].mean(0)
Zhm = LZ[LN == "hm12"].mean(0)


def corr_(a, b):
    return float(np.corrcoef(a, b)[0, 1])


OUT["corr"] = {
    "h37_mean_z vs old_mean_z": round(corr_(Zh37, Zold), 4),
    "hm12_mean_z vs rest_old": round(corr_(Zhm, LZ[old & (LN != "hm12")].mean(0)), 4),
    "h37 lines among themselves (mean pairwise)": round(
        float(
            np.mean(
                [
                    corr_(LZ[i], LZ[j])
                    for i in np.where(new)[0]
                    for j in np.where(new)[0]
                    if i < j
                ]
            )
        ),
        4,
    ),
    "h37 line vs old mean (per line)": [
        round(corr_(LZ[i], Zold), 4) for i in np.where(new)[0]
    ],
    "m37lo vs old mean": [
        round(corr_(LZ[i], Zold), 4) for i in np.where(LN == "m37lo")[0]
    ],
}
log("corr:", OUT["corr"])
single = {
    LNM[i]: round(float(ndcg(LR[i] + 0.6 * LZ[i] + LAY + 0.3 * A).mean()), 6)
    for i in np.where(new | (LN == "m37lo") | (LN == "hm12"))[0]
}
OUT["single_lines_with_layers"] = single
log("single lines (+layers, model):", json.dumps(single))
json.dump(OUT, open("research_fable/ridge_d512.json", "w"), indent=1)
log("done")
