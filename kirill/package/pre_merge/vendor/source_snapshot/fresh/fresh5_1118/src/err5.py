# H4/H4b: error analysis of eq46 on val (clean feeds) and comparison with Kirill's base A on val (read-only exception from the brief).
import numpy as np, sys, os, json

sys.path.insert(0, "work/fresh5_1118/src")
from ev5 import *

KA = "work/avito_claude/research_claude/lastfeed/u4749_s42_h47w3_h49w3_val_corr.npy"
zM = fz(np.load("work/fresh2_1117/subs/f2_eq46_stack_val.npy").astype(np.float64))
Hv = np.load(KA).astype(np.float64)
print("A val shape", Hv.shape)
zA = fz(Hv[:, 0] if Hv.ndim > 1 else Hv)
nM = ndcg_np(zM, y, fx)
nA = ndcg_np(zA, y, fx)
print("eq46", line(zM))
print("A   ", line(zA))
print("corr", round(float(np.mean(zM * zA)), 4))
for w in [0.2, 0.35, 0.5, 0.65, 0.8]:
    print(f"blend w_mine={w}", line((1 - w) * zA + w * zM))
nB = ndcg_np(0.35 * zA + 0.65 * zM, y, fx)
X = np.load(f"{D}/feat/val_v1_X.npy", mmap_mode="r")
names = json.load(open(f"{D}/feat/val_v1_names.json"))
col = lambda k: np.asarray(X[:, names.index(k)]).astype(np.float64)
I = np.load(f"{D}/feat/val_ist2.npy").astype(np.float64)
cold = (I[:, 0] == 0).astype(np.float64)
H = np.load(f"{D}/val/H.npy").astype(np.int64)
uid = np.load(f"{D}/val/user_id.npy")
cat = np.load(f"{D}/val/c_cat.npy").astype(np.int64)
hour = ((ts + 3 * 3600) % 86400) // 3600
npos = np.bincount(fx, y, minlength=N)
het = np.load(f"{D}/val/h_etype.npy").astype(np.int64)
hes = np.load(f"{D}/val/h_esrc.npy").astype(np.int64)
hfx = np.repeat(np.arange(N), H)
recsh = np.bincount(
    hfx, ((het == 1) & (hes == 1)).astype(float), minlength=N
) / np.maximum(H, 1)
actsh = np.bincount(hfx, (het >= 4).astype(float), minlength=N) / np.maximum(H, 1)
coldsh = np.bincount(fx, cold, minlength=N) / M
tru = (
    np.isin(uid, np.unique(np.load(f"{D}/train/user_id.npy")))
    if os.path.exists(f"{D}/train/user_id.npy")
    else np.zeros(N, bool)
)


def seg(name, key, edges):
    b = np.searchsorted(np.array(edges), key, side="right")
    for k in range(len(edges) + 1):
        m = clean & (b == k) & (npos > 0)
        if m.sum() < 150:
            continue
        lo = edges[k - 1] if k > 0 else "-inf"
        hi = edges[k] if k < len(edges) else "inf"
        print(
            f"  {name:10s} [{lo},{hi}) feeds {m.sum():5d} ({m.sum() / clean.sum():.3f}) eq46 {nM[m].mean():.4f} A {nA[m].mean():.4f} A-eq46 {nA[m].mean() - nM[m].mean():+.4f} blend-eq46 {nB[m].mean() - nM[m].mean():+.4f}"
        )


print("== feed segments (clean)")
seg("H", H, [1, 10, 30, 100, 256])
seg("M", M, [30, 60, 90, 120, 200])
seg("anon", (uid == 0).astype(int), [1])
seg("in_train", tru.astype(int), [1])
seg("coldshare", coldsh, [0.15, 0.3, 0.45, 0.6])
seg("hour", hour, [6, 10, 14, 18, 21])
seg("nclicks", npos, [2, 3])
seg("recshare", recsh, [0.1, 0.25, 0.4, 0.6])
seg("actshare", actsh, [0.1, 0.25, 0.4])
# click-level: where do clicks rank, by properties of the clicked candidate
o = np.lexsort((-zM, fx))
rk = np.empty(len(zM), np.int64)
rk[o] = np.arange(len(zM)) - np.repeat(st, M)  # 0-based rank inside the feed
oA = np.lexsort((-zA, fx))
rkA = np.empty(len(zA), np.int64)
rkA[oA] = np.arange(len(zA)) - np.repeat(st, M)
cl = clean[fx]
pos = (y > 0) & cl
g = 1 / np.log2(rk + 2)
gA = 1 / np.log2(rkA + 2)
mx = np.maximum.reduceat(zM, st)[fx]
e = np.exp(zM - mx)
p = e / np.bincount(fx, e)[fx] * npos[fx]


def cseg(name, key, edges, lab=None):
    b = np.searchsorted(np.array(edges), key, side="right")
    for k in range(len(edges) + 1):
        m = b == k
        if (m & pos).sum() < 200:
            continue
        lo = edges[k - 1] if k > 0 else "-inf"
        hi = edges[k] if k < len(edges) else "inf"
        print(
            f"  {name:12s} [{lo},{hi}) rows {(m & cl).mean() / cl.mean():.3f} clicks {(m & pos).sum() / pos.sum():.3f} CTR {y[m & cl].mean():.4f} fact/exp {y[m & cl].sum() / p[m & cl].sum():.3f} | click rank pct eq46 {np.mean(rk[m & pos] / M[fx[m & pos]]):.3f} A {np.mean(rkA[m & pos] / M[fx[m & pos]]):.3f} | gain eq46 {g[m & pos].mean():.4f} A {gA[m & pos].mean():.4f}"
        )


print(
    "== click segments (clean); fact/exp = clicks / sum softmax(z_eq46)*clicks_in_feed"
)
cseg("cold", cold, [0.5])
cseg("catshare", col("catshare"), [1e-9, 0.05, 0.2, 0.5])
cseg("smax", col("smax"), [0.6, 0.7, 0.8, 0.9, 0.97])
cseg("f1", col("f1"), [0.02, 0.2, 0.5, 0.8])
cseg("f2", col("f2"), [1e-9, 0.3, 0.7])
cseg("f4", col("f4"), [0.1, 0.3, 0.6, 0.9])
cseg("f5", col("f5"), [0.02, 0.2, 0.5, 0.8])
cseg("cnt_s80", col("cnt_s80"), [0.5, 1.5, 3.5, 10])
cseg("smax_t1", col("smax_t1"), [0.6, 0.8, 0.9])
cseg("smax_samecat", col("smax_samecat"), [0.01, 0.7, 0.85, 0.95])
cseg("cand_meansim", col("cand_meansim"), [0.4, 0.5, 0.6])
cseg("cold*lowsim", cold * 2 + (col("smax") < 0.75), [0.5, 1.5, 2.5])
print("== categories with >=1.5% of clicks")
for c_ in np.unique(cat):
    m = cat == c_
    if (m & pos).sum() / pos.sum() >= 0.015:
        print(
            f"  cat {c_:3d} rows {(m & cl).mean() / cl.mean():.3f} clicks {(m & pos).sum() / pos.sum():.3f} CTR {y[m & cl].mean():.4f} fact/exp {y[m & cl].sum() / p[m & cl].sum():.3f} gain eq46 {g[m & pos].mean():.4f} A {gA[m & pos].mean():.4f}"
        )
