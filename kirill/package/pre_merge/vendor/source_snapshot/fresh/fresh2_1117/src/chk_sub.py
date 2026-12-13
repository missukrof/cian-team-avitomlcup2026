# chk_sub.py A B : compare two candidate submissions in fresh2_1117/subs (or full paths): shape, columns, score correlation on val/test
import sys

sys.path.insert(0, "work/fresh_1113/pylib")
import polars as pl, numpy as np, os


def P(n):
    return n if n.startswith("/") else f"work/fresh2_1117/subs/{n}"


a, b = sys.argv[1], sys.argv[2]
A = pl.read_parquet(P(a) + ".parquet")
B = pl.read_parquet(P(b) + ".parquet")
print(a, A.shape, b, B.shape, A.columns == B.columns, A.columns)
print(B.head(3))
for s in ["val", "test"]:
    x = np.load(P(a) + f"_{s}.npy")
    y = np.load(P(b) + f"_{s}.npy")
    print(
        s,
        "corr",
        round(float(np.corrcoef(x, y)[0, 1]), 4),
        "nan",
        int(np.isnan(y).sum()),
    )
k = [c for c in A.columns if c in B.columns]
print("same key order", A.select(k[:1]).equals(B.select(k[:1])))
