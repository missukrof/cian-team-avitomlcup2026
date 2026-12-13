"""07.11: V11 (Codex, ext/codex_v11.parquet) share in the ridge blend on test, where no labels exist. Indirect signals:
(1) corr of V11 rank/z with the rank/z blend of the 16 lines on test, public vs private rows; (2) how much the final test ranking changes
when V11's weight is 0 / 0.78 / 1.5556 (current) / 3.1 / 6.2 (rows with changed rank, rows leaving top-10) at the ridge vs z05;
(3) V11 as a line vs each own line: agreement with the blend, so its weight can be compared with lines whose val is known.
research_fable/v11_ridge_test.{log,json}. Read-only."""

import json, os, sys, time, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
from blend import RUNS, future_flags, extra_scores
from train_nn import Split

t0 = time.time()


def log(*a):
    print(*a, f"[{time.time() - t0:.0f}s]", flush=True)


te = Split("test")
nf = len(te)
ts = np.asarray(te.a["timestamp"]).astype(np.int64)
fidr = np.repeat(np.arange(nf), te.n_cand)
pos_in = np.arange(len(fidr)) - te.c_off[fidr]
denom = np.maximum(te.n_cand - 1, 1)[fidr].astype(np.float64)


def rank_z(s):
    o = np.lexsort((pos_in, s, fidr))
    r = np.empty(len(s))
    r[o] = np.arange(len(s)) - te.c_off[fidr[o]]
    r = r / denom
    mu = np.bincount(fidr, weights=s, minlength=nf) / te.n_cand
    sd = (
        np.sqrt(
            np.maximum(
                np.bincount(fidr, weights=s * s, minlength=nf) / te.n_cand - mu * mu, 0
            )
        )
        + 1e-9
    )
    return r, (s - mu[fidr]) / sd[fidr]


fh, fc, _ = future_flags(te)
corr = 10.0 * fh - 0.5 * fc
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
LR, LZ, names = [], [], []
for k, w_ in W.items():
    for i in (0, 1):
        r, z = rank_z(
            np.load(f"{RUNS}/ftval_{k}_s{i}/test_scores.npy").astype(np.float64)
        )
        LR.append((r, w_))
        LZ.append((z, w_))
        names.append(f"{k}_s{i}")
rv, zv = rank_z(extra_scores(te, "ext/codex_v11.parquet"))
BW = sum(w for _, w in LR)
R = sum(r * w for r, w in LR) / BW
Z = sum(z * w for z, w in LZ) / BW
order = np.argsort(ts, kind="stable")
pub_f = np.zeros(nf, bool)
pub_f[order[: int(round(0.3 * nf))]] = True
pub = pub_f[fidr]
log("feeds", nf, "rows", len(fidr), "public rows share", round(float(pub.mean()), 4))
OUT = {}


def cc(a, b, m):
    return round(float(np.corrcoef(a[m], b[m])[0, 1]), 4)


OUT["corr_rank_v11_blend"] = {
    "all": cc(rv, R, np.ones(len(R), bool)),
    "public": cc(rv, R, pub),
    "private": cc(rv, R, ~pub),
}
OUT["corr_z_v11_blend"] = {
    "all": cc(zv, Z, np.ones(len(R), bool)),
    "public": cc(zv, Z, pub),
    "private": cc(zv, Z, ~pub),
}
log(
    "corr V11 with blend (rank / z):",
    OUT["corr_rank_v11_blend"],
    OUT["corr_z_v11_blend"],
)
# each own line vs the blend of the others (leave-one-out), to place V11 among lines
loo = {}
for j, nm in enumerate(names):
    r_j, w_j = LR[j]
    z_j, _ = LZ[j]
    Ro = (R * BW - r_j * w_j) / (BW - w_j)
    Zo = (Z * BW - z_j * w_j) / (BW - w_j)
    loo[nm] = {
        "rank": cc(r_j, Ro, np.ones(len(R), bool)),
        "z": cc(z_j, Zo, np.ones(len(R), bool)),
    }
loo["V11"] = {
    "rank": OUT["corr_rank_v11_blend"]["all"],
    "z": OUT["corr_z_v11_blend"]["all"],
}
OUT["loo_corr"] = loo
log("leave-one-out corr with the rest (rank / z):", json.dumps(loo))


# effect of V11 weight on the final ranking at ridge and z05 (adjustments from the candidate recipe)
def load_adj_t(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    at = np.load(f"research_fable/{V}_adj_test.npy").astype(np.float64)
    ht = np.load(f"research_fable/{V}_hasfut_test.npy")
    c = av[hv].mean()
    return np.where(ht, at - c, 0.0)


a345 = (load_adj_t("leak3") + load_adj_t("leak4") + load_adj_t("leak5")) / 3
a34 = 0.5 * (load_adj_t("leak3") + load_adj_t("leak4"))
va = Split("val")
y = np.asarray(va.a["c_y"]).astype(np.float64)
bEv = np.load("research_fable/f5_bucket_ext_val.npy")
bEt = np.load("research_fable/f5_bucket_ext_test.npy")
GB = {
    "<30m": [0, 1, 2],
    "30m-24h": [3, 4, 5, 6, 7, 8],
    "1-2d": [9, 10, 11],
    "2-4d": [12, 13, 14],
}
KG = {"<30m": 0.1, "30m-24h": 0.07, "1-2d": 0.1, "2-4d": 0.1}
lift = np.zeros(19)
base_ctr = y.mean()
for g, ks in GB.items():
    for b in ks:
        m = bEv == b
        if m.sum() > 50:
            lift[b] = KG[g] * (y[m].mean() / base_ctr - 1)
ext = lift[bEt]


def final(wv, eps, k, adj):
    Rt = (R * BW + rv * wv) / (BW + wv)
    Zt = (Z * BW + zv * wv) / (BW + wv)
    s = Rt + eps * Zt + corr + ext + k * adj
    o = np.lexsort((pos_in, -s, fidr))
    rk = np.empty(len(s), np.int64)
    rk[o] = np.arange(len(s)) - te.c_off[fidr[o]]
    return rk


for tag, eps, k, adj in [("ridge", 0.5, 0.25, a345), ("z05", 0.05, 0.05, a34)]:
    ref = final(1.5556, eps, k, adj)
    res = {}
    for wv in [0.0, 0.78, 3.11, 6.22]:
        rk = final(wv, eps, k, adj)
        ch = rk != ref
        top_ref = ref < 10
        left = top_ref & (rk >= 10)
        res[f"w{wv}"] = {
            "rows_changed": round(float(ch.mean()), 4),
            "rows_changed_public": round(float(ch[pub].mean()), 4),
            "rows_changed_private": round(float(ch[~pub].mean()), 4),
            "top10_left": round(float(left.sum() / top_ref.sum()), 4),
            "mean_abs_shift": round(float(np.abs(rk - ref).mean()), 3),
        }
        log(tag, f"V11 w{wv} vs w1.5556:", res[f"w{wv}"])
    OUT[f"v11_weight_effect_{tag}"] = res
# the same for dropping one own line of weight 1 at the ridge (scale of 'one line' changes)
ref = final(1.5556, 0.5, 0.25, a345)
for j in [0, 10, 14]:
    r_j, w_j = LR[j]
    z_j, _ = LZ[j]
    Ro = (R * BW - r_j * w_j) / (BW - w_j)
    Zo = (Z * BW - z_j * w_j) / (BW - w_j)
    Rt = (Ro * (BW - w_j) + rv * 1.5556) / (BW - w_j + 1.5556)
    Zt = (Zo * (BW - w_j) + zv * 1.5556) / (BW - w_j + 1.5556)
    s = Rt + 0.5 * Zt + corr + ext + 0.25 * a345
    o = np.lexsort((pos_in, -s, fidr))
    rk = np.empty(len(s), np.int64)
    rk[o] = np.arange(len(s)) - te.c_off[fidr[o]]
    ch = rk != ref
    OUT[f"drop_line_{names[j]}"] = {
        "rows_changed": round(float(ch.mean()), 4),
        "top10_left": round(
            float(((ref < 10) & (rk >= 10)).sum() / (ref < 10).sum()), 4
        ),
    }
    log("drop own line", names[j], "w", w_j, OUT[f"drop_line_{names[j]}"])
json.dump(OUT, open("research_fable/v11_ridge_test.json", "w"), indent=1)
log("done")
