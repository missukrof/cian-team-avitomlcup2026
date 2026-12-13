"""08.11 noleak: test submission from clean lines only (no later-feed flags, no f5 buckets, no future model, no future-feature lines).
Blend = mean rank + z_eps x mean z over the runs (B.combine as in sub_leak_r.py), int ranks, parquet + json with val metrics and md5.
argv 1 = name, argv 2 = z_eps, argv 3 = V11 weight (0 = without). Writes research_claude/noleak/<name>.parquet (+ .json). Not sent."""

import hashlib, json, os, sys

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
import blend as B
from train_nn import Split

NAME, Z_EPS, V11_W = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
RUNS = (
    "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,ftval_n3ac2_lo_s0:1,ftval_n3ac2_lo_s1:1,"
    "ftval_sslc3_lo_s0:1,ftval_sslc3_lo_s1:1,ftval_s103c4_lo_s0:1,ftval_s103c4_lo_s1:1,ftval_m17c3_lo_s0:2,ftval_m17c3_lo_s1:2,"
    "ftval_m24c2_lo_s0:2,ftval_m24c2_lo_s1:2,ftval_m28c3_lo_s0:1,ftval_m28c3_lo_s1:1,"
    "ftval_m37c3_lo_s0:6,ftval_m37c3_lo_s1:6,ftval_m38c3_lo_s0:4,ftval_m38c3_lo_s1:4,ftval_m39c2_lo_s0:6,ftval_m39c2_lo_s1:6,"
    + ",".join(f"ftval_m35c3_lo_s{i}:1" for i in range(6))
)
runs = [(x.split(":")[0], float(x.split(":")[1])) for x in RUNS.split(",")]
EXTRA = [("ext/codex_v11.parquet", V11_W)] if V11_W > 0 else []
va, te = Split("val"), Split("test")


def combine_z(sp, split, extras=()):
    B.MODE = "z"
    z, _ = B.combine(sp, split, runs, False, extras)
    B.MODE = "rank"
    return z


vs, _ = B.combine(va, "val", runs, False)
if Z_EPS:
    vs = vs + Z_EPS * combine_z(va, "val")
m, _ = B.evaluate(va, vs)
print("val", m, flush=True)
ts_, info = B.combine(te, "test", runs, False, EXTRA)
if Z_EPS:
    ts_ = ts_ + Z_EPS * combine_z(te, "test", EXTRA)
ts_ = B.int_ranks(te, ts_)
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
path = f"research_claude/noleak/{NAME}.parquet"
assert not os.path.exists(path)
pq.write_table(t, path, compression="zstd")
md5 = hashlib.md5(open(path, "rb").read()).hexdigest()
json.dump(
    {
        "runs": runs,
        "extra": EXTRA,
        "z_eps": Z_EPS,
        "future_flags": False,
        "f5_buckets": False,
        "future_model": False,
        "val": m,
        "rows": len(k1),
        "md5": md5,
        "weight_sum_lines": sum(w for _, w in runs),
    },
    open(f"research_claude/noleak/{NAME}.json", "w"),
    indent=1,
)
print("WROTE", path, "rows", len(k1), "md5", md5, flush=True)
