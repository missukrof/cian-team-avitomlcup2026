# fresh4 H1: "val-as-test" item stats. Original val_ist2 uses ALL train days (6-14, 17-19.09) -> gap to val 3-5 days.
# Here: train days <= LAST (default 14.09) only -> gap 8-10 days, like test (7-10). Also rebuilds the full version as a sanity check.
# usage: python mk_vt.py [LASTDAY=14] [TAG=vt]
import numpy as np, time, os, sys

D = "work/fresh_1113/data"
O = "work/fresh4_1118/data/feat"
os.makedirs(O, exist_ok=True)
t0 = time.time()
LAST = int(sys.argv[1]) if len(sys.argv) > 1 else 14
TAG = sys.argv[2] if len(sys.argv) > 2 else "vt"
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
dom = (
    np.array(
        [int(time.strftime("%d", time.gmtime(int(t) + 3 * 3600))) for t in ts[::1]]
    )
    if False
    else None
)
day = (ts + 3 * 3600) // 86400
ud = np.unique(day)
dmap = {int(d): int(time.strftime("%d", time.gmtime(int(d) * 86400))) for d in ud}
dom = np.vectorize(dmap.get)(day)
print(
    "train days",
    sorted(set(dmap.values())),
    "keep <=",
    LAST,
    "feeds kept",
    int((dom <= LAST).sum()),
    "of",
    N,
    flush=True,
)
sv = ["val", "test"]
cand = {s: np.load(f"{D}/{s}/c_item_id.npy") for s in sv}
items = np.unique(np.concatenate(list(cand.values())))
n = np.zeros((2, len(items)))
c = np.zeros((2, len(items)))
e = np.zeros((2, len(items)))
CH = 200000
for a in range(0, N, CH):
    b = min(N, a + CH)
    r0, r1 = off[a], off[b]
    x = np.asarray(ci[r0:r1])
    j = np.searchsorted(items, x)
    j[j >= len(items)] = 0
    hit = items[j] == x
    y = np.asarray(cy[r0:r1]).astype(np.float64)
    ex = rate[pb(np.asarray(cp[r0:r1]).astype(np.int64)), mb(np.repeat(M[a:b], M[a:b]))]
    kp = np.repeat(dom[a:b] <= LAST, M[a:b])
    for k, m in enumerate([hit, hit & kp]):
        n[k] += np.bincount(j[m], minlength=len(items))
        c[k] += np.bincount(j[m], weights=y[m], minlength=len(items))
        e[k] += np.bincount(j[m], weights=ex[m], minlength=len(items))
print("counted", round(time.time() - t0), flush=True)
for s in sv:
    old = np.load(f"{D}/feat/{s}_ist2.npy")
    j = np.searchsorted(items, cand[s])
    for k, nm in [(0, "full"), (1, TAG)]:
        nn_, cc, ee = n[k][j], c[k][j], e[k][j]
        X = np.column_stack(
            [
                np.log1p(nn_),
                np.log1p(cc),
                (cc + 1.0) / (np.maximum(ee, 0) + 1.0),
                20.0 * (cc + 0.5) / (nn_ + 25.0),
                old[:, 4],
                old[:, 5],
            ]
        ).astype(np.float16)
        if k == 0:
            print(
                s,
                "sanity max|full-orig| per col",
                np.abs(X.astype(np.float32) - old.astype(np.float32))
                .max(0)
                .round(3)
                .tolist(),
                flush=True,
            )
        else:
            np.save(f"{O}/{s}_ist2{TAG}.npy", X)
        print(
            s,
            nm,
            "cold share (n==0)",
            round(float((X[:, 0] == 0).mean()), 4),
            flush=True,
        )
print("done", round(time.time() - t0), flush=True)
