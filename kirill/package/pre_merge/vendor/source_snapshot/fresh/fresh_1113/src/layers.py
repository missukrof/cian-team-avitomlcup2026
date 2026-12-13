# Pure "future" and "external" layers taken as differences between pairs of Kirill's own submitted files
# (rh - noleak: all future layers, +0.0023 public; s42 - s42_nocorr: external corrections, +0.0024 public),
# added to my base at full strength, then blended with his part A of the current best file.
# usage: python src/layers.py <my base sub, e.g. sub_v15b>
import sys, os

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, pandas as pd, polars as pl

W = "work/fresh_1113"
D = W + "/data"
base = sys.argv[1]
R = W + "/subs_ref/"
tag = base.replace("sub_", "")
K = np.load(f"{D}/feat/test_v1_K.npy")
ft = K[:, 0]
fid = np.load(f"{D}/test/feed_id.npy")
ss = pl.read_parquet(
    "work/avito_jupyter_bundle/work/data/competition/sample_submission.parquet"
)
me = pl.DataFrame(
    {"feed_id": fid[ft].astype(np.int32), "item_id": K[:, 1].astype(np.int32)}
)


def load(p):
    j = me.join(
        pl.read_parquet(p).select(
            pl.col("feed_id").cast(pl.Int32),
            pl.col("item_id").cast(pl.Int32),
            pl.col("score").cast(pl.Float64),
        ),
        on=["feed_id", "item_id"],
        how="left",
    )
    assert j["score"].null_count() == 0
    return j["score"].to_numpy()


start = np.r_[0, np.flatnonzero(np.diff(ft)) + 1]
cnt = np.diff(np.r_[start, len(ft)])
inv = np.repeat(np.arange(len(start)), cnt)


def z(x):
    mu = np.add.reduceat(x, start) / cnt
    d = x - mu[inv]
    sd = np.sqrt(np.add.reduceat(d * d, start) / cnt)
    return d / (sd[inv] + 1e-12)


def pr(x):
    return pd.Series(x).groupby(ft).rank(pct=True).to_numpy()


cc = lambda a, b: round(float(np.corrcoef(a, b)[0, 1]), 4)
zrh = z(load(R + "rh_3900.parquet"))
znl = z(load(R + "noleak_3877.parquet"))
zs = z(load(R + "s42_3935.parquet"))
zsn = z(load(R + "s42nocorr_3911.parquet"))
dfu = zrh - znl
dex = zs - zsn
A = np.load(f"{D}/feat/test_score_anchorA.npy")
zA = z(A)
zm = z(np.load(f"{W}/subs/{base}_test.npy").astype(np.float64))
c15 = np.load(f"{W}/subs/{base}_f5_test.npy").astype(np.float64) - zm
print(
    "pairs: corr z(rh)~z(noleak)",
    cc(zrh, znl),
    "z(s42)~z(s42_nocorr)",
    cc(zs, zsn),
    "| std future layer",
    dfu.std().round(4),
    "external layer",
    dex.std().round(4),
    "my f5corr (lam 1)",
    c15.std().round(4),
)
print(
    "corr future~external",
    cc(dfu, dex),
    "| future~my f5corr",
    cc(dfu, c15),
    "| external~my f5corr",
    cc(dex, c15),
    flush=True,
)
X = np.stack([znl, dfu, dex], 1)
co, _, _, _ = np.linalg.lstsq(X, zA, rcond=None)
pred = X @ co
print(
    "z(A) ~ a*z(noleak) + b*future + c*external:",
    co.round(3),
    "R2",
    round(1 - ((zA - pred) ** 2).sum() / (zA**2).sum(), 4),
)
X = np.stack([zs, dfu, dex], 1)
co, _, _, _ = np.linalg.lstsq(X, zA, rcond=None)
pred = X @ co
print(
    "z(A) ~ a*z(s42) + b*future + c*external:",
    co.round(3),
    "R2",
    round(1 - ((zA - pred) ** 2).sum() / (zA**2).sum(), 4),
)
X = np.stack([zsn, dfu, dex], 1)
co, _, _, _ = np.linalg.lstsq(X, zA, rcond=None)
pred = X @ co
print(
    "z(A) ~ a*z(s42_nocorr) + b*future + c*external:",
    co.round(3),
    "R2",
    round(1 - ((zA - pred) ** 2).sum() / (zA**2).sum(), 4),
)
X = np.stack([zsn, dfu], 1)
co, _, _, _ = np.linalg.lstsq(X, zs, rcond=None)
print(
    "is 'future' already inside s42_nocorr?  z(s42_nocorr) ~ a*z(noleak)+b*future:",
    np.linalg.lstsq(np.stack([znl, dfu], 1), zsn, rcond=None)[0].round(3),
    flush=True,
)
ts = np.load(f"{D}/test/ts.npy")
pub = (ts <= 1790497920)[ft]
print(
    "layer std public/private: future",
    dfu[pub].std().round(4),
    dfu[~pub].std().round(4),
    "external",
    dex[pub].std().round(4),
    dex[~pub].std().round(4),
)
rs = pr(np.load(f"{D}/feat/test_rank_best3953.npy"))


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
        "| rank corr with Kirill's best 0.3953 file",
        cc(pr(sc), rs),
        flush=True,
    )


CF = float(os.environ.get("CF", "1.0"))
CE = float(os.environ.get("CE", "1.0"))
m_full = zm + CF * dfu + CE * dex
np.save(f"{W}/subs/lt_{tag}_full_test.npy", m_full)
write(
    f"lt_{tag}_fe10", m_full
)  # my model + both of his layers, no blending with his model
for w in (0.35, 0.45, 0.55):
    write(f"nb_lt_{tag}_fe10_w{int(w * 100)}", A + (w / (1 - w)) * m_full)
write(f"nb_lt_{tag}_fe05_w40", A + (0.4 / 0.6) * (zm + 0.5 * dfu + 0.5 * dex))
write(f"nb_lt_{tag}_e10_w40", A + (0.4 / 0.6) * (zm + dex))
write(f"nb_lt_{tag}_f10_w40", A + (0.4 / 0.6) * (zm + dfu))
