# fresh4 H12t: train f5w "worlds" with a test-like horizon. Train days (MSK) are cut into 4-day blocks (like test 26-29.09);
# inside a block feeds are randomly split into worlds with the test feed density per day. Same 22 columns as f5w.
import sys, os, time

os.environ.setdefault("POLARS_MAX_THREADS", "2")
sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, polars as pl
from multiprocessing import Pool

D = "work/fresh_1113/data"
O = "work/fresh4_1118/data/feat"
t0 = time.time()
NW = int(sys.argv[1])
BL = int(sys.argv[2])
TAG = sys.argv[3]
ns = {"np": np, "pl": pl}
s = open("work/fresh_1113/src/f5w.py").read()
a = s.index("def world_feats")
b = s.index("NC=22", a)
exec(s[a:b], ns)
wf = ns["world_feats"]


def day(ts):
    return (ts.astype(np.int64) + 3 * 3600) // 86400


tts = np.load(f"{D}/test/ts.npy")
td = day(tts)
dens = len(tts) / len(np.unique(td))
ts = np.load(f"{D}/train/ts.npy")
dd = day(ts)
d0 = dd.min()
blk = (dd - d0) // BL
rg = np.random.default_rng(777)
wid = np.full(len(ts), -1, np.int64)
nxt = 0
for bb in np.unique(blk):
    idx = np.flatnonzero(blk == bb)
    nd = len(np.unique(dd[idx]))
    k = max(1, int(round(len(idx) / (dens * nd))))
    wid[idx] = nxt + rg.permutation(len(idx)) % k
    print("block", bb, "days", nd, "feeds", len(idx), "worlds", k, flush=True)
    nxt += k
np.save(f"{O}/train_{TAG}_world.npy", wid.astype(np.int32))
print("test dens/day", round(dens), "worlds", nxt, flush=True)
M = np.load(f"{D}/train/M.npy").astype(np.int64)
off = np.r_[0, np.cumsum(M)]
X = np.lib.format.open_memmap(
    f"{O}/train_{TAG}.npy", mode="w+", dtype=np.float16, shape=(int(M.sum()), 22)
)
del X
order = np.argsort(wid, kind="stable")
bounds = np.r_[0, np.cumsum(np.bincount(wid))]


def job(w):
    feeds = order[bounds[w] : bounds[w + 1]]
    rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in feeds])
    ci = np.load(f"{D}/train/c_item_id.npy", mmap_mode="r")
    f5 = np.load(f"{D}/train/c_f5.npy", mmap_mode="r")
    F = wf(np.asarray(ci[rows]), np.repeat(ts[feeds], M[feeds]), np.asarray(f5[rows]))
    X = np.load(f"{O}/train_{TAG}.npy", mmap_mode="r+")
    X[rows] = F
    X.flush()
    return w, len(rows), float(F[:, 19].astype(np.float32).mean())


with Pool(NW) as pool:
    tot = 0
    acc = 0.0
    for w, n, nx in pool.imap_unordered(job, range(nxt)):
        tot += n
        acc += nx * n
        print(
            "world",
            w,
            "rows",
            n,
            "nextobs",
            round(nx, 3),
            round(time.time() - t0),
            flush=True,
        )
print("done nextobs", round(acc / tot, 3), round(time.time() - t0), flush=True)
