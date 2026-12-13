import numpy as np

D = "work/fresh_1113/data"
for s in ["train", "val"]:
    t = np.load(f"{D}/{s}/c_target.npy", mmap_mode="r")
    t = np.asarray(t[:20_000_000] if s == "train" else t)
    u, c = np.unique(t, return_counts=True)
    print(s, "target values", list(zip(u.round(3).tolist(), c.tolist()))[:12])
    M = (
        np.load(f"{D}/{s}/M.npy")
        if __import__("os").path.exists(f"{D}/{s}/M.npy")
        else None
    )
    if M is not None and s == "val":
        st = np.r_[0, np.cumsum(M)[:-1]]
        pos = np.add.reduceat((t > 0).astype(np.int32), st)
        print(
            s,
            "clicks/feed dist",
            np.bincount(np.minimum(pos, 6)).tolist(),
            "mean M",
            M.mean().round(1),
        )
K = np.load(f"{D}/feat/test_v1_K.npy")
ft = K[:, 0]
hasf = np.load(f"{D}/leak/test_hasf.npy").astype(bool)
ts = np.load(f"{D}/test/ts.npy").astype(np.int64)
day = (ts + 3 * 3600) // 86400
d0 = day.min()
import time

print(
    "test feeds per day",
    [
        (time.strftime("%a %d.%m", time.gmtime(int(k) * 86400)), int((day == k).sum()))
        for k in np.unique(day)
    ],
)
print(
    "hasf feeds per day",
    [(int(k - d0), int((day[hasf] == k).sum())) for k in np.unique(day)],
    "total",
    int(hasf.sum()),
)
vts = np.load(f"{D}/val/ts.npy").astype(np.int64)
vd = (vts + 3 * 3600) // 86400
print(
    "val days",
    [
        (time.strftime("%a %d.%m", time.gmtime(int(k) * 86400)), int((vd == k).sum()))
        for k in np.unique(vd)
    ],
)
