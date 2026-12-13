"""06.11: candidate = submitted blend (best + m24c2 x2 + m28c3, V11 1.5556) + extended f5-dynamics correction:
18 gap x sign buckets (f5_ext.py), per-group k (argv 1 as json), lifts estimated on all val; >4d buckets get k 0 (absent in test).
Writes research_fable/subs/<name>.parquet + .json; nothing in submissions/. Not sent anywhere."""

import json, os, sys

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import blend as B
from train_nn import Split

KG = json.loads(sys.argv[1])
OUT = sys.argv[2]
RUNS = (
    "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,ftval_n3ac2_lo_s0:1,ftval_n3ac2_lo_s1:1,"
    "ftval_sslc3_lo_s0:1,ftval_sslc3_lo_s1:1,ftval_s103c4_lo_s0:1,ftval_s103c4_lo_s1:1,ftval_m17c3_lo_s0:2,ftval_m17c3_lo_s1:2,"
    "ftval_m24c2_lo_s0:2,ftval_m24c2_lo_s1:2,ftval_m28c3_lo_s0:1,ftval_m28c3_lo_s1:1"
)
EXTRA = [("ext/codex_v11.parquet", 1.5556)]
runs = [(x.split(":")[0], float(x.split(":")[1])) for x in RUNS.split(",")]
va, te = Split("val"), Split("test")
bv, bt = (
    np.load("research_fable/f5_bucket_ext_val.npy"),
    np.load("research_fable/f5_bucket_ext_test.npy"),
)
y = np.asarray(va.a["c_y"]).astype(np.float64)
base = y.mean()
G = {
    "<30m": [0, 1, 2],
    "30m-24h": [3, 4, 5, 6, 7, 8],
    "1-2d": [9, 10, 11],
    "2-4d": [12, 13, 14],
    ">4d": [15, 16, 17],
}
lift = np.zeros(19)
kb = np.zeros(19)
for g, ks in G.items():
    for k in ks:
        m = bv == k
        lift[k] = y[m].mean() / base - 1 if m.sum() > 50 else 0.0
        kb[k] = KG.get(g, 0.0)
adj = kb * lift  # per bucket; index 18 (no bucket) = 0
ts = np.asarray(va.a["timestamp"])
early = np.repeat(ts < np.median(ts), va.n_cand)


# OOF check with the same k: lifts of each half from the other half
def lifts(mask):
    bs = y[mask].mean()
    return np.r_[
        [
            y[mask & (bv == k)].mean() / bs - 1
            if (mask & (bv == k)).sum() > 50
            else 0.0
            for k in range(18)
        ],
        0.0,
    ]


L_e, L_l = lifts(early), lifts(~early)
oof = np.where(early, (kb * L_l)[bv], (kb * L_e)[bv])
vs, _ = B.combine(va, "val", runs, True)
m0, _ = B.evaluate(va, vs)
m1, _ = B.evaluate(va, vs + adj[bv])
m2, _ = B.evaluate(va, vs + oof)
print("val base", m0, "\n+f5ext in-sample", m1, "\n+f5ext oof", m2, flush=True)
ts_, info = B.combine(te, "test", runs, True, EXTRA)
ts_ = B.int_ranks(te, ts_ + adj[bt])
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
os.makedirs("research_fable/subs", exist_ok=True)
path = f"research_fable/subs/{OUT}.parquet"
assert not os.path.exists(path)
pq.write_table(t, path, compression="zstd")
cover = {g: round(float(np.isin(bt, ks).mean()), 4) for g, ks in G.items()}
json.dump(
    {
        "runs": runs,
        "extra": EXTRA,
        "k_by_group": KG,
        "lift18": lift[:18].round(4).tolist(),
        "val_base": m0,
        "val_f5ext": m1,
        "val_f5ext_oof": m2,
        "test_cover_by_group": cover,
        "test_cover_adjusted": round(float((adj[bt] != 0).mean()), 4),
        **info,
    },
    open(f"research_fable/subs/{OUT}.json", "w"),
    indent=1,
)
print("WROTE", path, cover, flush=True)
