"""06.11: candidate = submitted blend (best + m24c2 x2 + m28c3, V11 1.5556) + future-dynamics adjustment learned on train (leak_train3/4.py)
[+ extended f5 buckets or the 6-bucket f5 correction]. argv 1 = json config {"ver": "leak3", "avg_with": "leak4", "k": 0.05, "clip": 0.5, "tanh": 0, "ext": true, "f5_6": 0.0}, argv 2 = name.
Each adjustment is centered on its covered val rows (as validated) and zero elsewhere. Writes research_claude/subs/<name>.parquet + .json. Not sent."""

import json, os, sys

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import blend as B
from train_nn import Split

CFG = json.loads(sys.argv[1])
OUT = sys.argv[2]
ADJ = os.environ.get("ADJ_DIR", "research_fable")
RUNS = (
    "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,ftval_n3ac2_lo_s0:1,ftval_n3ac2_lo_s1:1,"
    "ftval_sslc3_lo_s0:1,ftval_sslc3_lo_s1:1,ftval_s103c4_lo_s0:1,ftval_s103c4_lo_s1:1,ftval_m17c3_lo_s0:2,ftval_m17c3_lo_s1:2,"
    "ftval_m24c2_lo_s0:2,ftval_m24c2_lo_s1:2,ftval_m28c3_lo_s0:1,ftval_m28c3_lo_s1:1"
)
EXTRA = [("ext/codex_v11.parquet", 1.5556)]
RUNS = RUNS + os.environ.get("ADD_RUNS", "")
if os.environ.get("RUN_PREFIX"):
    RUNS = RUNS.replace("ftval_", os.environ["RUN_PREFIX"])
runs = [(x.split(":")[0], float(x.split(":")[1])) for x in RUNS.split(",")]
va, te = Split("val"), Split("test")
y = np.asarray(va.a["c_y"]).astype(np.float64)
base = y.mean()


def load_adj(V):
    av, at = (
        np.load(f"{ADJ}/{V}_adj_val.npy").astype(np.float64),
        np.load(f"{ADJ}/{V}_adj_test.npy").astype(np.float64),
    )
    Xv = np.load(f"{ADJ}/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    ht = np.load(f"{ADJ}/{V}_hasfut_test.npy")
    c = av[hv].mean()
    return np.where(hv, av - c, 0.0), np.where(ht, at - c, 0.0), hv, ht, c


a_v, a_t, hf_v, hf_t, c = load_adj(CFG.get("ver", "leak3"))
info = {"adj_center_val": round(float(c), 4)}
AVG = CFG.get("avg_with") or []
AVG = (
    [AVG] if isinstance(AVG, str) else list(AVG)
)  # one or several versions averaged with ver (equal weights)
for i, V2 in enumerate(AVG):
    b_v, b_t, h2v, h2t, c2 = load_adj(V2)
    a_v, a_t = a_v + b_v, a_t + b_t
    hf_v, hf_t = hf_v | h2v, hf_t | h2t
    info[f"adj_center_val_{i + 2}"] = round(float(c2), 4)
a_v, a_t = a_v / (1 + len(AVG)), a_t / (1 + len(AVG))
if CFG.get(
    "min_h"
):  # no model adjustment for test rows with less than min_h hours of data after the feed (val never has such rows; see leak_horizon.py)
    te0 = Split("test")
    ts_t = np.repeat(np.asarray(te0.a["timestamp"]).astype(np.int64), te0.n_cand)
    h_t = (ts_t.max() - ts_t) / 3600.0
    short = h_t < CFG["min_h"]
    a_t = np.where(short, 0.0, a_t)
    info["min_h_rows_zeroed"] = round(float(short.mean()), 4)


def tr(a):
    if CFG.get("tanh"):
        T = CFG["tanh"]
        return CFG["k"] * T * np.tanh(a / T)
    C = CFG.get("clip", 99.0)
    return CFG["k"] * np.clip(a, -C, C)


corr_v, corr_t = tr(a_v), tr(a_t)
info.update(
    {
        "cover_val": round(float(hf_v.mean()), 4),
        "cover_test": round(float(hf_t.mean()), 4),
        "adj_test_mean_covered": round(float(a_t[hf_t].mean()), 4),
    }
)
if CFG.get("ext"):
    bv, bt = (
        np.load("research_fable/f5_bucket_ext_val.npy"),
        np.load("research_fable/f5_bucket_ext_test.npy"),
    )
    G = {
        "<30m": [0, 1, 2],
        "30m-24h": [3, 4, 5, 6, 7, 8],
        "1-2d": [9, 10, 11],
        "2-4d": [12, 13, 14],
    }
    KG = CFG.get("ext_k", {"<30m": 0.1, "30m-24h": 0.07, "1-2d": 0.1, "2-4d": 0.1})
    lift = np.zeros(19)
    for g, ks in G.items():
        for k in ks:
            m = bv == k
            lift[k] = KG[g] * (y[m].mean() / base - 1) if m.sum() > 50 else 0.0
    corr_v = corr_v + lift[bv]
    corr_t = corr_t + lift[bt]
if CFG.get("f5_6", 0) > 0:
    l6 = np.r_[json.load(open("research_claude/f5_leak_g1800.json"))["lift"], 0.0]
    b6v, b6t = (
        np.load("research_claude/f5_bucket_val_g1800.npy"),
        np.load("research_claude/f5_bucket_test_g1800.npy"),
    )
    corr_v = corr_v + CFG["f5_6"] * l6[b6v]
    corr_t = corr_t + CFG["f5_6"] * l6[b6t]
vs, _ = B.combine(va, "val", runs, True)
Z_EPS = CFG.get(
    "z_eps", 0.0
)  # blend = mean(rank) + z_eps * mean(z-score) (+ future flags); feed_rank's own z term is 1e-7, see rank_z_eps2.py


def combine_z(sp, split, extras=()):
    B.MODE = "z"
    z, _ = B.combine(sp, split, runs, False, extras)
    B.MODE = "rank"
    return z


if Z_EPS:
    vs = vs + Z_EPS * combine_z(va, "val")
NW = float(
    os.environ.get("NEGMEM_W", "0")
)  # negative memory: w * std(blend) * (max cos to the user's 300 latest train non-contacts, centered on covered val rows)
if NW or os.environ.get("NEGMEM_GRID"):
    nv_, nt_ = (
        np.load("research_claude/adj/negmem_val.npy").astype(np.float64),
        np.load("research_claude/adj/negmem_test.npy").astype(np.float64),
    )
    cv_, ct_ = np.isfinite(nv_), np.isfinite(nt_)
    mu_ = nv_[cv_].mean()
    fzv, fzt = np.where(cv_, nv_ - mu_, 0.0), np.where(ct_, nt_ - mu_, 0.0)
    sdv = vs.std()
    info = {
        "negmem_w": NW,
        "negmem_cover_val": round(float(cv_.mean()), 4),
        "negmem_cover_test": round(float(ct_.mean()), 4),
    }
    if os.environ.get("NEGMEM_GRID"):
        for w in [-1.0, -0.5, -0.25, -0.1, 0.0, 0.1]:
            mm, _ = B.evaluate(va, vs + corr_v + w * sdv * fzv)
            print(
                "negmem grid",
                w,
                {
                    k: round(v, 6)
                    for k, v in mm.items()
                    if k in ("val_all", "val_early", "val_late")
                },
                flush=True,
            )
    corr_v = corr_v + NW * sdv * fzv
    corr_t = corr_t + NW * sdv * fzt
m0, _ = B.evaluate(va, vs)
m1, _ = B.evaluate(va, vs + corr_v)
print("val base", m0, "\n+corr", m1, flush=True)
ts_, info2 = B.combine(te, "test", runs, True, EXTRA)
if Z_EPS:
    ts_ = ts_ + Z_EPS * combine_z(te, "test", EXTRA)
ts_ = B.int_ranks(te, ts_ + corr_t)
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
os.makedirs("research_claude/subs", exist_ok=True)
path = f"research_claude/subs/{OUT}.parquet"
assert not os.path.exists(path)
pq.write_table(t, path, compression="zstd")
json.dump(
    {
        "runs": runs,
        "extra": EXTRA,
        "cfg": CFG,
        "val_base": m0,
        "val_corr": m1,
        **info,
        **info2,
    },
    open(f"research_claude/subs/{OUT}.json", "w"),
    indent=1,
)
print("WROTE", path, info, flush=True)
