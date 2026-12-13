# Follow-ups to t3_1 (v17s, w=0.35, future-feed fix = public 0.39651): every file keeps the future-feed fix.
import sys, os

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, pandas as pd, polars as pl

W = "work/fresh_1113"
D = W + "/data"
P = os.environ.get("PREF", "sub_v17")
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
zA = z(A)
zb = z(L(P + "b"))
c = L(P + "b_f5") - zb
hasf = np.load(f"{D}/leak/test_hasf.npy")[ft]
ref = pr(np.where(hasf, 0.3 * zA + 0.7 * zb, A + (0.35 / 0.65) * (zb + c)))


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
        "| rank corr with t3_1 recipe",
        round(float(np.corrcoef(pr(sc), ref)[0, 1]), 4),
        flush=True,
    )


def blend(lam, w):
    return A + (w / (1 - w)) * (zb + lam * c)


write(
    f"t4_1_{TG}_lam20_w35_futfix", np.where(hasf, 0.3 * zA + 0.7 * zb, blend(2.0, 0.35))
)  # f5 correction at double strength
write(
    f"t4_2_{TG}s_w35_futfull", np.where(hasf, zb, blend(1.0, 0.35))
)  # future-feed feeds: my ranking only
write(
    f"t4_3_{TG}_lam15_w30_futfix", np.where(hasf, 0.3 * zA + 0.7 * zb, blend(1.5, 0.30))
)  # strength 1.5, weight 0.30
write(
    f"t4_0_{TG}s_w35_futfix", np.where(hasf, 0.3 * zA + 0.7 * zb, blend(1.0, 0.35))
)  # same recipe as t3_1 (for v18 later)
