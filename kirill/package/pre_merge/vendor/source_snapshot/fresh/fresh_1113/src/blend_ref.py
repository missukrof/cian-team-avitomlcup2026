# Blend my submission with one of Kirill's already submitted files (rank space within feed). usage: python blend_ref.py <my_sub_name> <ref_rank_npy> <w_ref> <out>
import sys, os, numpy as np, pandas as pd

sys.path.insert(0, "work/fresh_1113/pylib")
import polars as pl

W = "work/fresh_1113"
D = W + "/data"
mine = np.load(f"{W}/subs/{sys.argv[1]}_test.npy")
ref = np.load(sys.argv[2])
w = float(sys.argv[3])
out = sys.argv[4]
Kt = np.load(f"{D}/feat/test_v1_K.npy")
ft = Kt[:, 0]
fid = np.load(f"{D}/test/feed_id.npy")
rm = pd.Series(mine).groupby(ft).rank(pct=True).to_numpy()
s = w * ref + (1 - w) * rm
sub = pl.DataFrame(
    {
        "feed_id": fid[ft].astype(np.int32),
        "item_id": Kt[:, 1].astype(np.int32),
        "score": s.astype(np.float32),
    }
)
ss = pl.read_parquet(
    "work/avito_jupyter_bundle/work/data/competition/sample_submission.parquet"
)
chk = ss.select(["feed_id", "item_id"]).join(sub, on=["feed_id", "item_id"], how="left")
assert len(sub) == len(ss) and chk["score"].null_count() == 0 and np.isfinite(s).all()
chk.write_parquet(f"{W}/subs/{out}.parquet", compression="zstd")
print("written", out, len(sub))
