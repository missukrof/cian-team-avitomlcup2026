# H1c: ist2c counts rescaled to a 12-day window: cols 0,1 = log1p(n*12/win), log1p(c*12/win) (train); val/test unchanged (win=12). From ist2g.
import numpy as np

O = "work/fresh3_1117/data/feat"
CH = 20_000_000
for s in ["train", "val", "test"]:
    G = np.load(f"{O}/{s}_ist2g.npy", mmap_mode="r")
    R = G.shape[0]
    X = np.lib.format.open_memmap(
        f"{O}/{s}_ist2s.npy", mode="w+", dtype=np.float16, shape=(R, 6)
    )
    for a in range(0, R, CH):
        g = np.asarray(G[a : a + CH]).astype(np.float32)
        f = 12.0 / np.maximum(g[:, 6], 1.0)
        g[:, 0] = np.log1p(np.expm1(g[:, 0]) * f)
        g[:, 1] = np.log1p(np.expm1(g[:, 1]) * f)
        X[a : a + len(g)] = g[:, :6].astype(np.float16)
    X.flush()
    print(s, "ok", flush=True)
print("done", flush=True)
