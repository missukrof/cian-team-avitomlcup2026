"""09.11 (research_improve, probe4): why a new big line moves public more than val - disagreement of lines on test vs val.
A val: lines of s42_q41_h42w9; q41 = same without h42; per-feed Spearman between final s42 and q41, top-1 changes, corr(z h42, z q41 blend),
pairwise z-corr among big lines / old lines, on val; the NDCG delta s42 - q41 per feed binned by disagreement.
B test: the same on test_scores (lines-only blends) and on the two submitted parquet files, split public (first 30% feeds by time) / private;
cold share per feed (runs/_cold_test.npy). C projection: val delta-by-disagreement bins applied to the public/private disagreement distribution.
Writes research_improve/probe4.{log,json}. Read-only on runs/."""

import json, os, sys, time, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
from blend import RUNS, future_flags, extra_scores
from train_nn import Split

t0 = time.time()
OUT = {}
LOG = open("research_improve/probe4.log", "a")


def log(*a):
    s = " ".join(str(x) for x in a) + f" [{time.time() - t0:.0f}s]"
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


cfg = json.load(open("research_claude/subs/s42_q41_h42w9.json"))
NAMES = [r[0] for r in cfg["runs"]]
W = np.array([r[1] for r in cfg["runs"]], float)


def grp(n):
    if n.startswith("hm_fut2full_m"):
        return "h" + n.split("_m")[1].split("c")[0]
    return n.replace("ftval_", "").rsplit("_s", 1)[0]


GRP = np.array([grp(n) for n in NAMES])
BIG = {"h37", "h39", "h41", "h42"}


def prep(sp, split):
    nf = len(sp)
    nc = np.asarray(sp.n_cand)
    fidr = np.repeat(np.arange(nf), nc)
    pos_in = np.arange(len(fidr)) - sp.c_off[fidr]
    denom = np.maximum(nc - 1, 1)[fidr].astype(np.float64)

    def rank_z(s):
        o = np.lexsort((pos_in, s, fidr))
        r = np.empty(len(s))
        r[o] = np.arange(len(s)) - sp.c_off[fidr[o]]
        r = r / denom
        mu = np.bincount(fidr, weights=s, minlength=nf) / nc
        sd = (
            np.sqrt(
                np.maximum(
                    np.bincount(fidr, weights=s * s, minlength=nf) / nc - mu * mu, 0
                )
            )
            + 1e-9
        )
        return r, (s - mu[fidr]) / sd[fidr]

    R = np.zeros((len(NAMES), len(fidr)), np.float32)
    Z = np.zeros((len(NAMES), len(fidr)), np.float32)
    for i, n in enumerate(NAMES):
        s = np.load(f"{RUNS}/{n}/{split}_scores.npy").astype(np.float64)
        r, z = rank_z(s)
        R[i] = r
        Z[i] = z
    log(split, "lines loaded", len(NAMES), "rows", len(fidr))
    return nf, nc, fidr, pos_in, R, Z, rank_z


def blend(R, Z, w):
    m = w > 0
    ww = w[m].astype(np.float32)
    return (ww[:, None] * R[m]).sum(0) / ww.sum() + 0.6 * (ww[:, None] * Z[m]).sum(
        0
    ) / ww.sum()


def feed_spearman(a, b, fidr, nf, nc, rank_z):
    ra = rank_z(a.astype(np.float64))[0]
    rb = rank_z(b.astype(np.float64))[0]
    ma = np.bincount(fidr, weights=ra, minlength=nf) / nc
    mb = np.bincount(fidr, weights=rb, minlength=nf) / nc
    da = ra - ma[fidr]
    db = rb - mb[fidr]
    cov = np.bincount(fidr, weights=da * db, minlength=nf)
    va_ = np.bincount(fidr, weights=da * da, minlength=nf)
    vb_ = np.bincount(fidr, weights=db * db, minlength=nf)
    return np.where(
        (va_ > 0) & (vb_ > 0), cov / np.sqrt(np.maximum(va_ * vb_, 1e-18)), 1.0
    )


def top1(s, fidr, nf):
    o = np.lexsort((-s, fidr))
    first = np.zeros(nf, np.int64)
    first[fidr[o]] = 0
    idx = np.empty(nf, np.int64)
    # first occurrence of each feed in o
    seen = np.ones(nf, bool)
    for k in range(len(o) - 1, -1, -1):
        idx[fidr[o[k]]] = o[k]
    return idx


def zcorr(Z, idx_a, idx_b, rows):
    a = Z[idx_a][:, rows].astype(np.float64)
    b = Z[idx_b][:, rows].astype(np.float64)
    return float(np.corrcoef(a.mean(0), b.mean(0))[0, 1])


def pair_stats(Z, rows, tag):
    big = [
        NAMES.index([n for n, g in zip(NAMES, GRP) if g == h][0])
        for h in ["h37", "h39", "h41", "h42"]
    ]
    old = [
        NAMES.index(n)
        for n in [
            "ftval_m17c3_lo_s0",
            "ftval_m24c2_lo_s0",
            "ftval_m28c3_lo_s0",
            "ftval_sslc3_lo_s0",
            "hm_fut2full_m30c3_s0",
            "hm_fut2full_m33c3_s0",
        ]
    ]

    def mean_pair(ix):
        cs = [
            np.corrcoef(Z[i][rows].astype(np.float64), Z[j][rows].astype(np.float64))[
                0, 1
            ]
            for a_, i in enumerate(ix)
            for j in ix[a_ + 1 :]
        ]
        return round(float(np.mean(cs)), 4)

    def cross(ix, jx):
        cs = [
            np.corrcoef(Z[i][rows].astype(np.float64), Z[j][rows].astype(np.float64))[
                0, 1
            ]
            for i in ix
            for j in jx
        ]
        return round(float(np.mean(cs)), 4)

    r = {
        "big_big": mean_pair(big),
        "old_old": mean_pair(old),
        "big_old": cross(big, old),
        "sd_z_big_mean": round(
            float(Z[big][:, rows].astype(np.float64).mean(0).std()), 4
        ),
    }
    log(
        f"  {tag}: pairwise z-corr big-big {r['big_big']} old-old {r['old_old']} big-old {r['big_old']}"
    )
    return r


# ---------- A. val
va = Split("val")
y = np.asarray(va.a["c_y"]).astype(np.float64)
ts = np.asarray(va.a["timestamp"]).astype(np.int64)
nf, nc, fidr, pos_in, R, Z, rank_z = prep(va, "val")
disc = 1.0 / np.log2(pos_in + 2.0)
npos = np.bincount(fidr, weights=y, minlength=nf)
cd = np.cumsum(1.0 / np.log2(np.arange(2, nc.max() + 2)))
idcg = np.where(npos > 0, cd[np.maximum(npos.astype(int) - 1, 0)], 1.0)


def ndcg(s):
    o = np.lexsort((y, -s, fidr))
    return np.where(
        npos > 0, np.bincount(fidr, weights=y[o] * disc, minlength=nf) / idcg, 1.0
    )


fh, fc, _ = future_flags(va)
corr = 10.0 * fh - 0.5 * fc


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
LAY = corr + lift[bE]
Wq = W.copy()
Wq[GRP == "h42"] = 0
Lq = blend(R, Z, Wq)
Ls = blend(R, Z, W)
Fq = Lq + LAY + 0.3 * A
Fs = Ls + LAY + 0.3 * A
Nq = ndcg(Fq)
Ns = ndcg(Fs)
d = Ns - Nq
early = ts < np.median(ts)
log(
    f"val: q41 {Nq.mean():.6f} s42 {Ns.mean():.6f} d {d.mean():+.6f} (se {d.std() / np.sqrt(nf):.6f})"
)
sp_val = feed_spearman(Fs, Fq, fidr, nf, nc, rank_z)
sp_val_lines = feed_spearman(Ls, Lq, fidr, nf, nc, rank_z)
t1q = top1(Fq, fidr, nf)
t1s = top1(Fs, fidr, nf)
cold_v = np.load("runs/_cold_val.npy").astype(bool)
cs_v = np.bincount(fidr, weights=cold_v, minlength=nf) / nc
OUT["val"] = {
    "spearman_final_mean": round(float(sp_val.mean()), 5),
    "spearman_lines_mean": round(float(sp_val_lines.mean()), 5),
    "top1_changed": round(float((t1q != t1s).mean()), 4),
    "z_corr_h42_vs_q41lines": round(
        float(
            np.corrcoef(
                Z[GRP == "h42"].astype(np.float64).mean(0), Lq.astype(np.float64)
            )[0, 1]
        ),
        4,
    ),
    "cold_share": round(float(cold_v.mean()), 4),
    "pairs": pair_stats(Z, np.ones(len(fidr), bool), "val"),
}
log("val", {k: v for k, v in OUT["val"].items() if k != "pairs"})
# delta by disagreement bins (1 - spearman of final)
dis = 1 - sp_val
edges = [0, 0.002, 0.005, 0.01, 0.02, 0.05, 1.0]
bins = np.digitize(dis, edges) - 1
OUT["val_bins"] = {}
for b in range(len(edges) - 1):
    m = bins == b
    OUT["val_bins"][b] = {
        "lo": edges[b],
        "hi": edges[b + 1],
        "feeds": int(m.sum()),
        "share": round(float(m.mean()), 4),
        "d": round(float(d[m].mean()), 6) if m.sum() else 0.0,
        "se": round(float(d[m].std() / np.sqrt(max(m.sum(), 1))), 6),
        "top1_changed": round(float((t1q != t1s)[m].mean()), 4) if m.sum() else 0.0,
    }
    log(
        f"  val disagreement [{edges[b]}, {edges[b + 1]}): feeds {m.sum():5d} ({m.mean():.3f}) d {OUT['val_bins'][b]['d']:+.6f} (se {OUT['val_bins'][b]['se']:.6f}) top1 changed {OUT['val_bins'][b]['top1_changed']:.3f}"
    )
for lab, m in [
    ("early", early),
    ("late", ~early),
    ("cold>=0.5", cs_v >= 0.5),
    ("cold<0.5", cs_v < 0.5),
]:
    log(
        f"  val {lab:10s} disagreement mean {dis[m].mean():.5f} top1 changed {(t1q != t1s)[m].mean():.4f} d {d[m].mean():+.6f}"
    )
del R, Z
# ---------- B. test
te = Split("test")
tst = np.asarray(te.a["timestamp"]).astype(np.int64)
order = np.argsort(tst, kind="stable")
pub = np.zeros(len(te), bool)
pub[order[: int(round(0.3 * len(te)))]] = True
nft, nct, fidt, pos_t, Rt, Zt, rank_zt = prep(te, "test")
Lqt = blend(Rt, Zt, Wq)
Lst = blend(Rt, Zt, W)
Fqt = extra_scores(te, "research_claude/subs/q41_h37w6_h39w6_h41w6.parquet")
Fst = extra_scores(te, "research_claude/subs/s42_q41_h42w9.parquet")
sp_t = feed_spearman(Fst, Fqt, fidt, nft, nct, rank_zt)
sp_t_lines = feed_spearman(Lst, Lqt, fidt, nft, nct, rank_zt)
t1qt = top1(Fqt, fidt, nft)
t1st = top1(Fst, fidt, nft)
cold_t = np.load("runs/_cold_test.npy").astype(bool)
cs_t = np.bincount(fidt, weights=cold_t, minlength=nft) / nct
rows_pub = pub[fidt]
for lab, m in [("public", pub), ("private", ~pub)]:
    OUT[lab] = {
        "feeds": int(m.sum()),
        "spearman_final_mean": round(float(sp_t[m].mean()), 5),
        "spearman_lines_mean": round(float(sp_t_lines[m].mean()), 5),
        "top1_changed": round(float((t1qt != t1st)[m].mean()), 4),
        "z_corr_h42_vs_q41lines": round(
            float(
                np.corrcoef(
                    Zt[GRP == "h42"][:, m[fidt]].astype(np.float64).mean(0),
                    Lqt[m[fidt]].astype(np.float64),
                )[0, 1]
            ),
            4,
        ),
        "cold_share": round(float(cold_t[m[fidt]].mean()), 4),
        "pairs": pair_stats(Zt, m[fidt], lab),
    }
    log(lab, {k: v for k, v in OUT[lab].items() if k != "pairs"})
    dis_t = 1 - sp_t[m]
    bt = np.digitize(dis_t, edges) - 1
    proj = 0.0
    shares = {}
    for b in range(len(edges) - 1):
        sh = float((bt == b).mean())
        shares[b] = round(sh, 4)
        proj += sh * OUT["val_bins"][b]["d"]
    OUT[lab]["disagreement_shares"] = shares
    OUT[lab]["projected_gain_from_val_bins"] = round(float(proj), 6)
    log(
        f"  {lab}: disagreement shares {shares}; projected gain (val delta per bin x test share) {proj:+.6f}; val own projection {sum(OUT['val_bins'][b]['share'] * OUT['val_bins'][b]['d'] for b in OUT['val_bins']):+.6f}"
    )
    for lab2, m2 in [
        ("cold>=0.5", m & (cs_t >= 0.5)),
        ("cold<0.5", m & (cs_t < 0.5)),
        ("ncand>200", m & (nct > 200)),
        ("ncand<=67", m & (nct <= 67)),
    ]:
        log(
            f"    {lab2:10s} feeds {m2.sum():5d} disagreement mean {(1 - sp_t[m2]).mean():.5f} top1 changed {(t1qt != t1st)[m2].mean():.4f}"
        )
json.dump(OUT, open("research_improve/probe4.json", "w"), indent=1, ensure_ascii=False)
log("DONE")
