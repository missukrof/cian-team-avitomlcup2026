"""Blend our submitted model mix with a second score file: (1 - w) * our within-feed rank + w * the file's within-feed rank,
then our leak corrections (own later feeds +10 / -0.5, f5 dynamics 0.07 x lift). Val all / early / late halves (feed timestamp vs median).
python ext_blend.py --val EXT_VAL.parquet [--test EXT_TEST.parquet --w W --out NAME]   (parquet: feed_id, item_id, score)"""

import argparse, json, os, sys
import numpy as np

os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import blend as B
from train_nn import Split

ap = argparse.ArgumentParser()
ap.add_argument("--val", required=True)
ap.add_argument("--test", default="")
ap.add_argument("--w", type=float, default=-1)
ap.add_argument("--out", default="")
args = ap.parse_args()
R = "research_claude"
OURS = (
    "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,ftval_n3ac2_lo_s0:1,ftval_n3ac2_lo_s1:1,ftval_sslc3_lo_s0:1,"
    "ftval_sslc3_lo_s1:1,ftval_s103c4_lo_s0:1,ftval_s103c4_lo_s1:1,ftval_m17c3_lo_s0:2,ftval_m17c3_lo_s1:2,"
    "ftval_m24c2_lo_s0:2,ftval_m24c2_lo_s1:2,ftval_m28c3_lo_s0:1,ftval_m28c3_lo_s1:1"
)
EXTRA = [("ext/codex_v11.parquet", 1.5556)]
runs = [(x.split(":")[0], float(x.split(":")[1])) for x in OURS.split(",")]
lift = np.r_[json.load(open(f"{R}/f5_leak_g1800.json"))["lift"], 0.0]
va = Split("val")
bv = np.load(f"{R}/f5_bucket_val_g1800.npy")
fh, fc, _ = B.future_flags(va)
ours, _ = B.combine(va, "val", runs, False)
theirs = B.feed_rank(va, B.extra_scores(va, args.val))


def ev(s):
    m, _ = B.evaluate(va, s)
    return m["val_all"], m["val_early"], m["val_late"]


print(
    "their model alone, no leak corrections  : %.6f early %.6f late %.6f" % ev(theirs)
)
print(
    "their model alone, + our leak corrections: %.6f early %.6f late %.6f"
    % ev(theirs + 10 * fh - 0.5 * fc + 0.07 * lift[bv])
)
print(
    "ours (submitted mix, public 0.38910)     : %.6f early %.6f late %.6f"
    % ev(ours + 10 * fh - 0.5 * fc + 0.07 * lift[bv])
)
c = np.corrcoef(ours, theirs)[0, 1]
print(f"rank correlation inside feeds (pooled): {c:.3f}")
res = {}
for w in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6]:
    res[w] = ev((1 - w) * ours + w * theirs + 10 * fh - 0.5 * fc + 0.07 * lift[bv])
    print(f"w {w:.2f}: %.6f early %.6f late %.6f" % res[w], flush=True)
if args.test and args.out:
    import pyarrow as pa, pyarrow.parquet as pq

    w = args.w if args.w >= 0 else max(res, key=lambda k: res[k][0])
    te = Split("test")
    bt = np.load(f"{R}/f5_bucket_test_g1800.npy")
    fht, fct, _ = B.future_flags(te)
    o_t, _ = B.combine(te, "test", runs, False, EXTRA)
    s = (
        (1 - w) * o_t
        + w * B.feed_rank(te, B.extra_scores(te, args.test))
        + 10 * fht
        - 0.5 * fct
        + 0.07 * lift[bt]
    )
    s = B.int_ranks(te, s)
    fid = np.repeat(np.asarray(te.a["feed_id"]), te.n_cand)
    t = pa.table(
        {
            "feed_id": pa.array(fid, pa.int32()),
            "item_id": pa.array(np.asarray(te.a["c_item"]), pa.int32()),
            "score": pa.array(s.astype(np.float32), pa.float32()),
        }
    )
    path = f"{B.SUB}/{args.out}.parquet"
    assert not os.path.exists(path)
    pq.write_table(t, path, compression="zstd")
    print("WROTE", path, "w", w)
