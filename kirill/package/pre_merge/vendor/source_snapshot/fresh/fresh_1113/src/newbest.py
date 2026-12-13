# Files on top of Kirill's new best submission (0.39527 = his fgcp20 file + my sub_v9 at 30% in z-space).
# His part is recovered as A = s - (3/7)*z(sub_v9); then my newer file replaces sub_v9.
# usage: python src/newbest.py <ref parquet> <my old sub mixed in> <b_old>
import sys

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, pandas as pd, polars as pl

W = "work/fresh_1113"
D = W + "/data"
ref, old = sys.argv[1:3]
B = float(sys.argv[3]) if len(sys.argv) > 3 else 3 / 7
K = np.load(f"{D}/feat/test_v1_K.npy")
ft = K[:, 0]
fid = np.load(f"{D}/test/feed_id.npy")
ss = pl.read_parquet(
    "work/avito_jupyter_bundle/work/data/competition/sample_submission.parquet"
)
me = pl.DataFrame(
    {"feed_id": fid[ft].astype(np.int32), "item_id": K[:, 1].astype(np.int32)}
)
s = (
    me.join(pl.read_parquet(ref), on=["feed_id", "item_id"], how="left")["score"]
    .to_numpy()
    .astype(np.float64)
)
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


L = lambda n: np.load(f"{W}/subs/{n}_test.npy").astype(np.float64)
A = s - B * z(L(old))
rA = pr(A)
np.save(f"{D}/feat/test_rank_anchorA.npy", rA)
np.save(f"{D}/feat/test_score_anchorA.npy", A)
rn = np.load(f"{D}/feat/test_rank_noleak3877.npy")
hasf = np.load(f"{D}/leak/test_hasf.npy")[ft]
rs = pr(s)
print(
    "anchor A: corr with new best",
    np.corrcoef(rA, rs)[0, 1].round(4),
    "with old best",
    np.corrcoef(rA, np.load(f"{D}/feat/test_rank_best3937.npy"))[0, 1].round(4),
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
    r = pr(sc)
    print(
        "written",
        name,
        "ties",
        round(ties, 6),
        "| rank corr with new best",
        np.corrcoef(r, rs)[0, 1].round(4),
        "| top-1 same as new best in",
        round(
            float(
                (
                    pd.Series(sc).groupby(ft).idxmax().to_numpy()
                    == pd.Series(s).groupby(ft).idxmax().to_numpy()
                ).mean()
            ),
            3,
        ),
        flush=True,
    )


chk = A + B * z(L(old))
print("identity check max abs diff", np.abs(chk - s).max())
import os

P = os.environ.get("PREF", "sub_v13")
ONLY = os.environ.get("ONLY", "")  # e.g. "sub_v15b:0.35" - write just these and stop
for mine, w in (
    [(x.split(":")[0], float(x.split(":")[1])) for x in ONLY.split(",")]
    if ONLY
    else [(P, 0.30), (P, 0.37), (P + "b", 0.30), (P + "s", 0.35)]
):
    write(
        f"nb_{mine}_w{int(w * 100)}", A + (w / (1 - w)) * z(L(mine))
    )  # his recipe, my newer file instead of sub_v9
if ONLY:
    sys.exit(0)
rm = pr(L(P + "b"))
zm = z(L(P + "b"))
tb = 1e-3 * zm / (np.abs(zm).max() + 1e-9)
for w in (0.35, 0.5):
    write(
        f"nb_tp_{P[4:]}b_mix{int(w * 100)}",
        np.where(hasf, 0.3 * rA + 0.7 * rm + tb, rA + w * (rm - rn) + 1e-3 * rA + tb),
    )  # his part at full strength + w*(mine - his no-leak file)
