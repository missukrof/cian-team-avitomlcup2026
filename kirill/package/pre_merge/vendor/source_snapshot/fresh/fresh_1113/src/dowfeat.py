# Per-candidate time-of-week inputs (MSK): sin/cos hour, sin/cos day of week, weekend flag. -> data/feat/{split}_dow.npy (float16, N x 5), for --xfr dow
import numpy as np

D = "work/fresh_1113/data"
for s in ["train", "val", "test"]:
    M = np.load(f"{D}/{s}/M.npy").astype(np.int64)
    t = np.load(f"{D}/{s}/ts.npy").astype(np.int64) + 3 * 3600
    h = (t % 86400) / 3600.0
    dw = ((t // 86400) + 3) % 7
    f = np.stack(
        [
            np.sin(2 * np.pi * h / 24),
            np.cos(2 * np.pi * h / 24),
            np.sin(2 * np.pi * dw / 7),
            np.cos(2 * np.pi * dw / 7),
            (dw >= 5).astype(np.float64),
        ],
        1,
    ).astype(np.float16)
    X = np.lib.format.open_memmap(
        f"{D}/feat/{s}_dow.npy", mode="w+", dtype=np.float16, shape=(int(M.sum()), 5)
    )
    off = np.r_[0, np.cumsum(M)]
    CH = 200000
    for a in range(0, len(M), CH):
        b = min(len(M), a + CH)
        X[off[a] : off[b]] = np.repeat(f[a:b], M[a:b], axis=0)
    X.flush()
    print(
        s,
        X.shape,
        "weekend share of feeds",
        round(float((dw >= 5).mean()), 3),
        flush=True,
    )
