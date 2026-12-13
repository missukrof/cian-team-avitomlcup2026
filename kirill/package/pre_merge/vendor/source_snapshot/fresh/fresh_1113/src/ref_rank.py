# Within-feed percentile ranks of a submitted parquet, aligned with my test row order. usage: python src/ref_rank.py <file.parquet> <name>  -> data/feat/test_rank_<name>.npy
import sys

sys.path.insert(0, "work/fresh_1113/pylib")
import polars as pl, numpy as np, pandas as pd

W = "work/fresh_1113"
D = W + "/data"
src, name = sys.argv[1:3]
K = np.load(f"{D}/feat/test_v1_K.npy")
ft = K[:, 0]
fid = np.load(f"{D}/test/feed_id.npy")
me = pl.DataFrame(
    {"feed_id": fid[ft].astype(np.int32), "item_id": K[:, 1].astype(np.int32)}
)
ref = pl.read_parquet(src).select(
    pl.col("feed_id").cast(pl.Int32),
    pl.col("item_id").cast(pl.Int32),
    pl.col("score").cast(pl.Float64),
)
j = me.join(ref, on=["feed_id", "item_id"], how="left")
assert len(j) == len(me) and j["score"].null_count() == 0, "rows do not match"
r = pd.Series(j["score"].to_numpy()).groupby(ft).rank(pct=True).to_numpy()
np.save(f"{D}/feat/test_rank_{name}.npy", r)
print("saved test_rank_" + name, r.shape, flush=True)
for o in ["best3937", "noleak3877"]:
    print(
        "rank corr with",
        o,
        np.corrcoef(r, np.load(f"{D}/feat/test_rank_{o}.npy"))[0, 1].round(4),
    )
