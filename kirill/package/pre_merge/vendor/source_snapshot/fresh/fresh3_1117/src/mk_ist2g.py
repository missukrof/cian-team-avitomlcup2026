# H1 (fresh3): ist2c + staleness of the item stats: col6 = number of train days in the stats window, col7 = gap (days between last stats day and feed day).
# train: same deterministic g = 3..10 per feed as fresh2 ist2c (window = train days <= d-g). val/test: stats over all 12 train days, gap = day - last train day.
import numpy as np, time, os

D = "work/fresh_1113/data"
D2 = "work/fresh2_1117/data/feat"
O = "work/fresh3_1117/data/feat"
os.makedirs(O, exist_ok=True)
t0 = time.time()
day_of = lambda s: (np.load(f"{D}/{s}/ts.npy").astype(np.int64) + 3 * 3600) // 86400
dtr = day_of("train")
tdays = np.unique(dtr)
last = int(tdays.max())
print("train days", (tdays - tdays.min()).tolist(), flush=True)
CH = 20_000_000


def write(s, src, win_f, gap_f):
    M = np.load(f"{D}/{s}/M.npy").astype(np.int64)
    R = int(M.sum())
    S = np.load(src, mmap_mode="r")
    assert S.shape == (R, 6), S.shape
    w = np.repeat(win_f.astype(np.float32), M)
    g = np.repeat(gap_f.astype(np.float32), M)
    X = np.lib.format.open_memmap(
        f"{O}/{s}_ist2g.npy", mode="w+", dtype=np.float16, shape=(R, 8)
    )
    for a in range(0, R, CH):
        b = min(R, a + CH)
        X[a:b, :6] = S[a:b]
        X[a:b, 6] = w[a:b]
        X[a:b, 7] = g[a:b]
    X.flush()
    print(
        s,
        R,
        "win mean",
        round(float(w.mean()), 2),
        "gap",
        np.unique(gap_f).tolist()[:12],
        round(time.time() - t0),
        flush=True,
    )


N = len(dtr)
g = 3 + (np.arange(N) * 2654435761 % 1000003) % 8
win = np.searchsorted(tdays, dtr - g, side="right")  # number of train days <= d-g
write("train", f"{D2}/train_ist2c.npy", win, g)
for s in ["val", "test"]:
    d = day_of(s)
    write(s, f"{D}/feat/{s}_ist2.npy", np.full(len(d), len(tdays)), d - last)
print("done", flush=True)
