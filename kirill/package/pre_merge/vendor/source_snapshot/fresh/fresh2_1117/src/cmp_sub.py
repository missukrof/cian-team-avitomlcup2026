# cmp_sub.py A.parquet B.parquet : row-aligned comparison of two submission parquets (join on feed_id,item_id): score corr, within-feed rank corr, exact equality
import sys

sys.path.insert(0, "work/fresh_1113/pylib")
import polars as pl, numpy as np

a = pl.read_parquet(sys.argv[1])
b = pl.read_parquet(sys.argv[2])
j = a.join(b, on=["feed_id", "item_id"], how="inner", suffix="_b")
print(
    "rows",
    len(a),
    len(b),
    "joined",
    len(j),
    "| identical scores",
    bool((j["score"] == j["score_b"]).all()),
    "| corr",
    round(float(np.corrcoef(j["score"], j["score_b"])[0, 1]), 6),
)
j = j.with_columns(
    pl.col("score").rank().over("feed_id").alias("ra"),
    pl.col("score_b").rank().over("feed_id").alias("rb"),
)
print(
    "within-feed rank corr",
    round(float(np.corrcoef(j["ra"], j["rb"])[0, 1]), 6),
    "| same order rows",
    round(float((j["ra"] == j["rb"]).mean()), 4),
)
