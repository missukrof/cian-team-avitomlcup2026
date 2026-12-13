# Final files from a base submission: apply the f5 correction with weight LAM, then build blends with Kirill's best submitted file (rank space, tie-broken, own ranking favoured on future-feed feeds).
# usage: python finalize.py <base_sub> <f5corr_sub> <out_prefix> [lam=0.5]
import sys

sys.path.insert(0, "work/fresh_1113/pylib")
import polars as pl, numpy as np, pandas as pd

W = "work/fresh_1113"
D = W + "/data"
base, f5s, pref = sys.argv[1:4]
LAM = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5


def run(split):
    K = np.load(f"{D}/feat/{split}_v1_K.npy")
    f = K[:, 0]

    def zf(x):
        s = pd.Series(x)
        g = s.groupby(f)
        return ((s - g.transform("mean")) / (g.transform("std") + 1e-9)).to_numpy()

    z = zf(np.load(f"{W}/subs/{base}_{split}.npy"))
    c = np.load(f"{W}/subs/{f5s}_{split}.npy") - z
    fin = z + LAM * c
    np.save(f"{W}/subs/{pref}_{split}.npy", fin)
    return K, f, fin, zf


Kv, fv, finv, _ = run("val")
yv = Kv[:, 2].astype(np.float64)


def ndcg(score, y, fidx):
    order = np.lexsort((y, -score, fidx))
    ys = y[order]
    f = fidx[order]
    start = np.r_[0, np.flatnonzero(np.diff(f)) + 1]
    cnt = np.diff(np.r_[start, len(f)])
    rank = np.arange(len(f)) - np.repeat(start, cnt)
    disc = 1 / np.log2(rank + 2)
    uf, inv = np.unique(f, return_inverse=True)
    dcg = np.bincount(inv, weights=ys * disc)
    npos = np.bincount(inv, weights=ys).astype(int)
    cd = np.r_[0, np.cumsum(1 / np.log2(np.arange(1, 400) + 1))]
    return np.where(npos > 0, dcg / np.maximum(cd[npos], 1e-9), 1.0)


clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")
n = ndcg(finv, yv, fv)
print(f"{pref} val: all {n.mean():.4f} clean {n[clean].mean():.4f}", flush=True)
Kt, ft, fin, zf = run("test")
fid = np.load(f"{D}/test/feed_id.npy")
ss = pl.read_parquet(
    "work/avito_jupyter_bundle/work/data/competition/sample_submission.parquet"
)
rb = np.load(f"{D}/feat/test_rank_best3937.npy")
hasf = np.load(f"{D}/leak/test_hasf.npy")[ft]
rm = pd.Series(fin).groupby(ft).rank(pct=True).to_numpy()
zm = zf(fin)
tb = 1e-3 * zm / (np.abs(zm).max() + 1e-9)


def write(name, s):
    sub = pl.DataFrame(
        {
            "feed_id": fid[ft].astype(np.int32),
            "item_id": Kt[:, 1].astype(np.int32),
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
    print("written", name, "ties", round(ties, 6), flush=True)


write(pref, fin)
for w in (0.65, 0.5):
    write(
        f"blend_best{int(w * 100)}_{pref}",
        np.where(
            hasf, 0.3 * rb + 0.7 * rm + tb, w * rb + (1 - w) * rm + 1e-3 * rb + tb
        ),
    )
