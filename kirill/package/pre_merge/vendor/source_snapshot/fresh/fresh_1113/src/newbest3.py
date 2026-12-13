# Next-day candidates on top of Kirill's part A (public 0.39438): leak-strength axis and future-feed fix.
import sys

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, pandas as pd, polars as pl
import os

W = "work/fresh_1113"
D = W + "/data"
P = os.environ.get("PREF", "sub_v15")
TG = P.replace("sub_", "")
K = np.load(f"{D}/feat/test_v1_K.npy")
ft = K[:, 0]
fid = np.load(f"{D}/test/feed_id.npy")
ss = pl.read_parquet(
    "work/avito_jupyter_bundle/work/data/competition/sample_submission.parquet"
)
start = np.r_[0, np.flatnonzero(np.diff(ft)) + 1]
cnt = np.diff(np.r_[start, len(ft)])
inv = np.repeat(np.arange(len(start)), cnt)


def z(x):
    x = np.asarray(x, dtype=np.float64)
    mu = np.add.reduceat(x, start) / cnt
    d = x - mu[inv]
    sd = np.sqrt(np.add.reduceat(d * d, start) / cnt)
    return d / (sd[inv] + 1e-12)


def pr(x):
    return pd.Series(x).groupby(ft).rank(pct=True).to_numpy()


L = lambda n: np.load(f"{W}/subs/{n}_test.npy").astype(np.float64)
A = np.load(f"{D}/feat/test_score_anchorA.npy")
zb = z(L(P + "b"))
c15 = L(P + "b_f5") - zb
zs_ = z(L(P + "s"))
dex = np.load(f"{D}/feat/test_layer_ext.npy").astype(np.float64)
hasf = np.load(f"{D}/leak/test_hasf.npy")[ft]
ref = pr(A + (0.35 / 0.65) * zs_)
ts = np.load(f"{D}/test/ts.npy")
pub = (ts <= 1790497920)[ft]
print(
    "future-feed rows",
    hasf.mean().round(4),
    "feeds",
    len(np.unique(ft[hasf])),
    "public feeds",
    len(np.unique(ft[hasf & pub])),
    flush=True,
)


def write(name, sc):
    sub = pl.DataFrame(
        {
            "feed_id": fid[ft].astype(np.int32),
            "item_id": K[:, 1].astype(np.int32),
            "score": sc.astype(np.float32),
        }
    )
    ties = 1 - sub.select(pl.struct(["feed_id", "score"]).n_unique()).item() / len(sub)
    chk = ss.select(["feed_id", "item_id"]).join(
        sub, on=["feed_id", "item_id"], how="left"
    )
    assert (
        len(chk) == len(ss) and chk["score"].null_count() == 0 and np.isfinite(sc).all()
    )
    chk.write_parquet(f"{W}/subs/{name}.parquet", compression="zstd")
    print(
        "written",
        name,
        "ties",
        round(ties, 6),
        "| rank corr with current best (v15s w35)",
        round(float(np.corrcoef(pr(sc), ref)[0, 1]), 4),
        flush=True,
    )


best = A + (0.35 / 0.65) * zs_
write(
    f"t3_1_{TG}s_w35_futfix", np.where(hasf, 0.3 * z(A) + 0.7 * zb, best)
)  # current best + my own ranking on the 116 future-feed feeds
write(f"t3_2_{TG}s_w40", A + (0.40 / 0.60) * zs_)  # same component, weight 0.40
write(
    f"t3_3_{TG}_lam20_w35", A + (0.35 / 0.65) * (zb + 2.0 * c15)
)  # my f5 correction at double strength
write(
    f"t3_4_{TG}s_w35_ext03", best + 0.3 * dex
)  # + 0.3 of Kirill's own clean external layer on top of the blend
write(
    f"t3_5_{TG}s_w40_futfix_ext03",
    np.where(hasf, 0.3 * z(A) + 0.7 * zb, A + (0.40 / 0.60) * zs_ + 0.3 * dex),
)  # all three changes together
