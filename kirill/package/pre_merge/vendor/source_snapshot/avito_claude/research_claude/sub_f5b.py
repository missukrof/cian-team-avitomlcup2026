"""Best submission blend (l4_m17c3x2_best_v11p10) + optional extra runs (argv 3) + k * f5-dynamics lift (MIN_GAP 1800, lift on all val)."""

import json, os, sys
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.expanduser("~/avito_claude"))
import blend as B
from train_nn import Split

K = float(sys.argv[1])
OUT = sys.argv[2]
ADD = sys.argv[3] if len(sys.argv) > 3 else ""
R = os.path.expanduser("~/avito_claude/research_claude")
RUNS = (
    "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,ftval_n3ac2_lo_s0:1,ftval_n3ac2_lo_s1:1,"
    "ftval_sslc3_lo_s0:1,ftval_sslc3_lo_s1:1,ftval_s103c4_lo_s0:1,ftval_s103c4_lo_s1:1,ftval_m17c3_lo_s0:2,ftval_m17c3_lo_s1:2"
)
EXTRA = [("ext/codex_v11.parquet", 1.5556)]
RUNS = RUNS + ("," + ADD if ADD else "")
runs = [(x.split(":")[0], float(x.split(":")[1])) for x in RUNS.split(",")]
lift = np.r_[json.load(open(f"{R}/f5_leak_g1800.json"))["lift"], 0.0]
va, te = Split("val"), Split("test")
bv, bt = (
    np.load(f"{R}/f5_bucket_val_g1800.npy"),
    np.load(f"{R}/f5_bucket_test_g1800.npy"),
)
vs, _ = B.combine(va, "val", runs, True)
m0, _ = B.evaluate(va, vs)
m1, _ = B.evaluate(va, vs + K * lift[bv])
print(
    "val base",
    m0["val_all"],
    m0["val_early"],
    m0["val_late"],
    " +f5",
    m1["val_all"],
    m1["val_early"],
    m1["val_late"],
    flush=True,
)
ts_, info = B.combine(te, "test", runs, True, EXTRA)
ts_ = B.int_ranks(te, ts_ + K * lift[bt])
fid = np.repeat(np.asarray(te.a["feed_id"]), te.n_cand)
t = pa.table(
    {
        "feed_id": pa.array(fid, pa.int32()),
        "item_id": pa.array(np.asarray(te.a["c_item"]), pa.int32()),
        "score": pa.array(ts_.astype(np.float32), pa.float32()),
    }
)
sample = pq.read_table(
    f"{B.DATA}/sample_submission.parquet", columns=["feed_id", "item_id"]
)
k1 = np.sort(np.asarray(fid, np.int64) << 32 | np.asarray(te.a["c_item"], np.int64))
k2 = np.sort(
    sample["feed_id"].to_numpy().astype(np.int64) << 32
    | sample["item_id"].to_numpy().astype(np.int64)
)
assert (
    len(k1) == len(k2)
    and np.array_equal(k1, k2)
    and len(np.unique(k1)) == len(k1)
    and np.isfinite(ts_).all()
)
path = f"{B.SUB}/{OUT}.parquet"
assert not os.path.exists(path)
pq.write_table(t, path, compression="zstd")
json.dump(
    {
        "runs": runs,
        "extra": EXTRA,
        "f5_k": K,
        "f5_lift": lift.tolist(),
        "val_base": m0,
        "val_f5": m1,
        "test_cover": float(np.mean(bt >= 0)),
        **info,
    },
    open(f"{B.SUB}/{OUT}.json", "w"),
    indent=1,
)
ref = pq.read_table(f"{B.SUB}/l4_m17c3x2_best_v11p10.parquet")
print(
    "WROTE",
    path,
    "test rows with f5 bucket",
    round(float(np.mean(bt >= 0)), 4),
    flush=True,
)
