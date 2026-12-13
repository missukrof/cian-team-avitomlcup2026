# Combination files in rank space: my no-leak base + Kirill's submitted no-leak file + the difference between his best and his no-leak file
# (his "future" layers taken at full strength instead of being halved by a plain 50/50 blend).
# usage: python src/transplant.py <my_base_sub (without f5corr)> <out_tag>
import sys

sys.path.insert(0, "work/fresh_1113/pylib")
import polars as pl, numpy as np, pandas as pd
import os

W = "work/fresh_1113"
D = W + "/data"
base, tag = sys.argv[1:3]
BEST = os.environ.get("BEST", "best3937")
NOLEAK = os.environ.get(
    "NOLEAK", "noleak3877"
)  # names of data/feat/test_rank_<name>.npy
K = np.load(f"{D}/feat/test_v1_K.npy")
ft = K[:, 0]
fid = np.load(f"{D}/test/feed_id.npy")
ss = pl.read_parquet(
    "work/avito_jupyter_bundle/work/data/competition/sample_submission.parquet"
)


def zf(x):
    s = pd.Series(x)
    g = s.groupby(ft)
    return ((s - g.transform("mean")) / (g.transform("std") + 1e-9)).to_numpy()


my = np.load(f"{W}/subs/{base}_test.npy")
rm = pd.Series(my).groupby(ft).rank(pct=True).to_numpy()
zm = zf(my)
tb = 1e-3 * zm / (np.abs(zm).max() + 1e-9)
rb = np.load(f"{D}/feat/test_rank_{BEST}.npy")
rn = np.load(f"{D}/feat/test_rank_{NOLEAK}.npy")
hasf = np.load(f"{D}/leak/test_hasf.npy")[ft]
dl = rb - rn
print(
    "corr within feed (pearson of pct ranks): my~best",
    np.corrcoef(rm, rb)[0, 1].round(3),
    "my~noleak",
    np.corrcoef(rm, rn)[0, 1].round(3),
    "best~noleak",
    np.corrcoef(rb, rn)[0, 1].round(3),
    "| mean |delta|",
    np.abs(dl).mean().round(4),
    flush=True,
)


def write(name, s):
    s = np.where(hasf, 0.3 * rb + 0.7 * rm + tb, s)
    sub = pl.DataFrame(
        {
            "feed_id": fid[ft].astype(np.int32),
            "item_id": K[:, 1].astype(np.int32),
            "score": s.astype(np.float32),
        }
    )
    ties = 1 - sub.select(pl.struct(["feed_id", "score"]).n_unique()).item() / len(sub)
    chk = ss.select(["feed_id", "item_id"]).join(
        sub, on=["feed_id", "item_id"], how="left"
    )
    assert (
        len(chk) == len(ss) and chk["score"].null_count() == 0 and np.isfinite(s).all()
    )
    chk.write_parquet(f"{W}/subs/{name}.parquet", compression="zstd")
    r = pd.Series(s).groupby(ft).rank(pct=True).to_numpy()
    print(
        "written",
        name,
        "ties",
        round(ties, 6),
        "| corr with best",
        np.corrcoef(r, rb)[0, 1].round(3),
        "with mine",
        np.corrcoef(r, rm)[0, 1].round(3),
        flush=True,
    )


write(f"tp_{tag}_my_d10", rm + 1.0 * dl + 1e-3 * rb + tb)  # my base + his leak layers
write(
    f"tp_{tag}_mix50_d10", 0.5 * rm + 0.5 * rn + 1.0 * dl + 1e-3 * rb + tb
)  # = his best + 0.5*(mine - his no-leak)
write(
    f"tp_{tag}_mix35_d10", 0.35 * rm + 0.65 * rn + 1.0 * dl + 1e-3 * rb + tb
)  # = his best + 0.35*(mine - his no-leak)
for w in (0.35, 0.5):
    write(
        f"tp_{tag}_blend{int(w * 100)}", (1 - w) * rb + w * rm + 1e-3 * rb + tb
    )  # plain rank blend with his best
