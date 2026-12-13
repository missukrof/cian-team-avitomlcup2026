# Joint-stacker files (sub_j1 = my stack columns + Kirill's base as a free column, fit on val). Same f5 correction and future-feed fix as t3_1.
import sys, os

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, pandas as pd, polars as pl

W = "work/fresh_1113"
D = W + "/data"
J = os.environ.get("J", "sub_j1")
TG = J.replace("sub_", "")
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


def fsd(x):
    x = np.asarray(x, dtype=np.float64)
    mu = np.add.reduceat(x, start) / cnt
    d = x - mu[inv]
    return np.sqrt(np.add.reduceat(d * d, start) / cnt)


pr = lambda x: pd.Series(x).groupby(ft).rank(pct=True).to_numpy()
L = lambda n: np.load(f"{W}/subs/{n}_test.npy").astype(np.float64)
G = np.load(
    f"{D}/feat/test_as2_v1_X_covis2_ist2_prev_cf_svd64_f5dyn_pte_cfrec_prev2.npy"
)
A = z(np.load(f"{D}/feat/test_his_base.npy")) + 0.2 * z(G)
zA = z(A)
zb = z(L("sub_v18b"))
c = L("sub_v18b_f5") - zb
hasf = np.load(f"{D}/leak/test_hasf.npy")[ft]
zj = z(L(J))
kap = 0.35 / 0.65 / float(np.median(fsd(A + (0.35 / 0.65) * zb)))
print("kappa for f5 correction on joint score", round(kap, 4), flush=True)
ref = pr(
    np.where(hasf, 0.3 * zA + 0.7 * zb, A + (0.35 / 0.65) * (zb + c))
)  # t3_1 recipe on v18


def write(name, sc):
    sub = pl.DataFrame(
        {
            "feed_id": fid[ft].astype(np.int32),
            "item_id": K[:, 1].astype(np.int32),
            "score": sc.astype(np.float32),
        }
    )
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
        "| rank corr with t3_1 recipe (v18)",
        round(float(np.corrcoef(pr(sc), ref)[0, 1]), 4),
        flush=True,
    )


write(
    f"j1_{TG}_f5_futfix", np.where(hasf, 0.3 * zA + 0.7 * zb, zj + kap * c)
)  # main: joint stacker + f5 correction + future-feed fix
write(
    f"j2_{TG}_nof5_futfix", np.where(hasf, 0.3 * zA + 0.7 * zb, zj)
)  # same without my f5 correction
write(
    "j3_v18_w50_f5_futfix", np.where(hasf, 0.3 * zA + 0.7 * zb, A + 1.0 * (zb + c))
)  # control: plain blend at the weight 0.5 (is the gain just the weight?)
