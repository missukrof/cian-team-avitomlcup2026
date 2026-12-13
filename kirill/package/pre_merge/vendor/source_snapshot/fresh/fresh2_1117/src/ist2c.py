# H2: time-causal item click stats for TRAIN rows. Original ist2 (fresh_1113) uses leave-one-out over ALL train days, i.e. includes the item's
# future impressions/clicks; val/test only ever see the past (gap 3-10 days). Here a train row of day d uses only train days <= d-g, g in 3..10 per feed.
# Columns as in ist2: log1p(n), log1p(c), (c+1)/(e+1), 20(c+.5)/(n+25), log1p(pop) [copied], log1p(expo) [copied].
import numpy as np, time, os, sys

sys.path.insert(0, "work/fresh_1113/src")
D = "work/fresh_1113/data"
O = "work/fresh2_1117/data/feat"
os.makedirs(O, exist_ok=True)
t0 = time.time()
rate = np.load(f"{D}/istat_rate.npy")
pb = lambda p: np.minimum(
    np.searchsorted(
        np.array([1, 2, 3, 5, 8, 12, 20, 30, 45, 60, 80, 100, 130, 160, 200, 250]),
        p,
        side="right",
    ),
    16,
)
mb = lambda m: np.searchsorted(
    np.array([8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]), m, side="right"
)
M = np.load(f"{D}/train/M.npy").astype(np.int64)
off = np.r_[0, np.cumsum(M)]
N = len(M)
ci = np.load(f"{D}/train/c_item_id.npy", mmap_mode="r")
cy = np.load(f"{D}/train/c_target.npy", mmap_mode="r")
cp = np.load(f"{D}/train/c_pos.npy", mmap_mode="r")
ts = np.load(f"{D}/train/ts.npy").astype(np.int64)
day = (ts + 3 * 3600) // 86400
dmin = int(day.min())
ND = int(day.max()) - dmin + 1
items = np.unique(np.asarray(ci))
NI = len(items)
print(
    "items",
    NI,
    "days",
    ND,
    sorted(np.unique(day - dmin).tolist()),
    round(time.time() - t0),
    flush=True,
)
n = np.zeros((ND, NI), np.float32)
c = np.zeros((ND, NI), np.float32)
e = np.zeros((ND, NI), np.float32)
CH = 200000
for a in range(0, N, CH):
    b = min(N, a + CH)
    r0, r1 = off[a], off[b]
    j = np.searchsorted(items, np.asarray(ci[r0:r1]))
    y = np.asarray(cy[r0:r1]).astype(np.float64)
    ex = rate[pb(np.asarray(cp[r0:r1]).astype(np.int64)), mb(np.repeat(M[a:b], M[a:b]))]
    dd = np.repeat(day[a:b] - dmin, M[a:b])
    for k in np.unique(dd):
        m = dd == k
        n[k] += np.bincount(j[m], minlength=NI)
        c[k] += np.bincount(j[m], weights=y[m], minlength=NI)
        e[k] += np.bincount(j[m], weights=ex[m], minlength=NI)
np.cumsum(n, axis=0, out=n)
np.cumsum(c, axis=0, out=c)
np.cumsum(e, axis=0, out=e)
print("cum done", round(time.time() - t0), flush=True)
g = (
    3 + (np.arange(N) * 2654435761 % 1000003) % 8
)  # gap 3..10 days, deterministic per feed
tt_f = day - dmin - g
src = np.load(f"{D}/feat/train_ist2.npy", mmap_mode="r")
X = np.lib.format.open_memmap(
    f"{O}/train_ist2c.npy", mode="w+", dtype=np.float16, shape=(int(off[-1]), 6)
)
for a in range(0, N, CH):
    b = min(N, a + CH)
    r0, r1 = off[a], off[b]
    j = np.searchsorted(items, np.asarray(ci[r0:r1]))
    tt = np.repeat(tt_f[a:b], M[a:b])
    ok = tt >= 0
    t_ = np.maximum(tt, 0)
    nn_ = np.where(ok, n[t_, j], 0.0)
    cc = np.where(ok, c[t_, j], 0.0)
    ee = np.where(ok, e[t_, j], 0.0)
    old = np.asarray(src[r0:r1])
    X[r0:r1] = np.column_stack(
        [
            np.log1p(nn_),
            np.log1p(cc),
            (cc + 1.0) / (np.maximum(ee, 0) + 1.0),
            20.0 * (cc + 0.5) / (nn_ + 25.0),
            old[:, 4],
            old[:, 5],
        ]
    ).astype(np.float16)
X.flush()
print("written", round(time.time() - t0), flush=True)
for s in ["val", "test"]:
    p = f"{O}/{s}_ist2c.npy"
    if not os.path.exists(p):
        os.symlink(f"{D}/feat/{s}_ist2.npy", p)
# diagnostics: share of rows without stats, and within-feed power of the smoothed CTR column, train(orig / causal) vs val
from nn import ndcg_np

rg = np.random.default_rng(0)
fs = np.sort(rg.choice(N, 100000, replace=False))
rows = np.concatenate([np.arange(off[f], off[f + 1]) for f in fs])
fx = np.repeat(np.arange(len(fs)), M[fs])
y = np.asarray(cy[rows]).astype(np.float64)
A = np.asarray(src[rows]).astype(np.float64)
B = np.asarray(X[rows]).astype(np.float64)
jit = lambda: 1e-6 * rg.random(len(rows))
for nm, Z in [("orig", A), ("causal", B)]:
    print(
        f"train {nm}: n==0 {np.mean(Z[:, 0] == 0):.3f} | ndcg ctr {ndcg_np(Z[:, 3] + jit(), y, fx).mean():.4f} ratio {ndcg_np(Z[:, 2] + jit(), y, fx).mean():.4f} logn {ndcg_np(Z[:, 0] + jit(), y, fx).mean():.4f} rand {ndcg_np(jit(), y, fx).mean():.4f}",
        flush=True,
    )
Mv = np.load(f"{D}/val/M.npy").astype(np.int64)
fv = np.repeat(np.arange(len(Mv)), Mv)
yv = np.load(f"{D}/val/c_target.npy").astype(np.float64)
V = np.load(f"{D}/feat/val_ist2.npy").astype(np.float64)
jv = lambda: 1e-6 * rg.random(len(yv))
print(
    f"val: n==0 {np.mean(V[:, 0] == 0):.3f} | ndcg ctr {ndcg_np(V[:, 3] + jv(), yv, fv).mean():.4f} ratio {ndcg_np(V[:, 2] + jv(), yv, fv).mean():.4f} logn {ndcg_np(V[:, 0] + jv(), yv, fv).mean():.4f} rand {ndcg_np(jv(), yv, fv).mean():.4f}",
    flush=True,
)
