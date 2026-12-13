# chk_cold.py A B : mean within-feed z-score shift (B - A) for items without train stats (ist2 n==0) vs with, val and test
import numpy as np

W = "work/fresh_1113"
S = "work/fresh2_1117/subs"
import sys

a, b = sys.argv[1], sys.argv[2]
for s in ["val", "test"]:
    f = np.load(f"{W}/data/feat/{s}_v1_K.npy", mmap_mode="r")[:, 0]
    cold = np.load(f"{W}/data/feat/{s}_ist2.npy", mmap_mode="r")[:, 0] == 0
    _, inv, cnt = np.unique(f, return_inverse=True, return_counts=True)

    def z(x):
        m = np.bincount(inv, x) / cnt
        v = np.bincount(inv, x * x) / cnt - m * m
        return (x - m[inv]) / np.sqrt(np.maximum(v, 1e-12))[inv]

    d = z(np.load(f"{S}/{b}_{s}.npy").astype(np.float64)) - z(
        np.load(f"{S}/{a}_{s}.npy").astype(np.float64)
    )
    print(
        s,
        "cold share",
        round(cold.mean(), 3),
        "z shift cold",
        round(d[cold].mean(), 4),
        "warm",
        round(d[~cold].mean(), 4),
        "|d| mean",
        round(np.abs(d).mean(), 4),
    )
