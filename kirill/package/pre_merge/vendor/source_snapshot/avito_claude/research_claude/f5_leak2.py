"""f5 dynamics leak: for each candidate row, the next show of the same item in any later feed of val/test (any user);
bucket by gap (30 min - 6 h, 6 h - 1 day) x sign of the f5 change; CTR lift per bucket on val; add k * lift to the best blend."""

import glob, json, os, sys
import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute

sys.path.insert(0, os.path.expanduser("~/avito_claude"))
import blend as B
from train_nn import Split

MIN_GAP = int(os.environ.get("MIN_GAP", "1800"))
DATA = "work/avito_jupyter_bundle/work/data/competition"
RUNS = (
    "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,ftval_n3ac2_lo_s0:1,ftval_n3ac2_lo_s1:1,"
    "ftval_sslc3_lo_s0:1,ftval_sslc3_lo_s1:1,ftval_s103c4_lo_s0:1,ftval_s103c4_lo_s1:1,ftval_m17c3_lo_s0:2,ftval_m17c3_lo_s1:2"
)


def raw(split):
    cols = ["feed_id", "timestamp", "item_id", "f5"] + (
        ["target"] if split == "val" else []
    )
    import pyarrow as pa

    t = pa.concat_tables(
        [
            pq.read_table(f, columns=cols)
            for f in sorted(glob.glob(f"{DATA}/{split}/impressions/*.parquet"))
        ]
    )
    lens = pa.compute.list_value_length(t["item_id"]).to_numpy(zero_copy_only=False)
    d = {}
    for c in cols:
        col = t[c].combine_chunks()
        if pa.types.is_list(col.type) or pa.types.is_large_list(col.type):
            d[c] = col.flatten().to_numpy(zero_copy_only=False)
        else:
            d[c] = np.repeat(col.to_numpy(zero_copy_only=False), lens)
    print(
        split,
        len(d["feed_id"]),
        "ts dtype",
        d["timestamp"].dtype,
        d["timestamp"][:2],
        "f5",
        d["f5"].dtype,
        d["f5"][:3],
        flush=True,
    )
    return d


v, t = raw("val"), raw("test")
n_v = len(v["feed_id"])
fid = np.concatenate([v["feed_id"], t["feed_id"]]).astype(np.int64)
ts = np.concatenate([v["timestamp"], t["timestamp"]]).astype(np.float64)
if ts.max() > 1e12:
    ts = ts / 1e3
item = np.concatenate([v["item_id"], t["item_id"]]).astype(np.int64)
f5 = np.concatenate([v["f5"], t["f5"]]).astype(np.float64)
o = np.lexsort((fid, ts, item))
bucket = np.full(len(fid), -1, np.int8)
gap_all = np.full(len(fid), np.nan)
it_s, ts_s, f_s, fid_s = item[o], ts[o], f5[o], fid[o]
# first later row of the same item at least MIN_GAP seconds later (f5 updates with a 10-30 min delay)
n = len(o)
nxt = np.full(n, -1, np.int64)
j = 0
for a in range(n):
    if j <= a:
        j = a + 1
    while j < n and it_s[j] == it_s[a] and ts_s[j] < ts_s[a] + MIN_GAP:
        j += 1
    if j < n and it_s[j] == it_s[a]:
        nxt[a] = j
has = nxt >= 0
gap = np.where(has, ts_s[np.maximum(nxt, 0)] - ts_s, np.nan)
d5 = np.where(has, f_s[np.maximum(nxt, 0)] - f_s, np.nan)
ok = has & (gap >= 1800) & (gap <= 86400)
sgn = np.where(d5 > 0, 0, np.where(d5 < 0, 1, 2))
b = np.where(ok, (gap > 6 * 3600) * 3 + sgn, -1).astype(np.int8)
bucket[o] = b
gap_all[o] = gap
names = ["<=6h up", "<=6h down", "<=6h same", ">6h up", ">6h down", ">6h same"]
y = v["target"].astype(np.float64)
bv = bucket[:n_v]
base = y.mean()
print(
    f"val base CTR {base:.4f}; covered val {np.mean(bv >= 0):.3f}, test {np.mean(bucket[n_v:] >= 0):.3f}; next show any gap val {np.mean(~np.isnan(gap_all[:n_v])):.3f}"
)
lift = np.zeros(6)
for k in range(6):
    m = bv == k
    lift[k] = y[m].mean() / base - 1 if m.any() else 0.0
    print(
        f"  {names[k]:10s} n {m.sum():7d} share {m.mean():.3f} ctr {y[m].mean() if m.any() else 0:.4f} lift {lift[k]:+.3f}"
    )
m = bv < 0
print(f"  {'none':10s} n {m.sum():7d} ctr {y[m].mean():.4f}")

# map raw rows to Split order
va, te = Split("val"), Split("test")


def key(f, i):
    return np.asarray(f, np.int64) << 32 | np.asarray(i, np.int64)


def to_split(sp, f_raw, i_raw, vals):
    k_sp = key(
        np.repeat(np.asarray(sp.a["feed_id"]), sp.n_cand), np.asarray(sp.a["c_item"])
    )
    k_raw = key(f_raw, i_raw)
    oo = np.argsort(k_raw)
    idx = np.searchsorted(k_raw[oo], k_sp)
    assert np.array_equal(k_raw[oo][idx], k_sp)
    return vals[oo][idx]


bv_sp = to_split(va, v["feed_id"], v["item_id"], bv)
bt_sp = to_split(te, t["feed_id"], t["item_id"], bucket[n_v:])
np.save(
    os.path.expanduser(f"~/avito_claude/research_claude/f5_bucket_val_g{MIN_GAP}.npy"),
    bv_sp,
)
np.save(
    os.path.expanduser(f"~/avito_claude/research_claude/f5_bucket_test_g{MIN_GAP}.npy"),
    bt_sp,
)
runs = [(x.split(":")[0], float(x.split(":")[1])) for x in RUNS.split(",")]
vs, _ = B.combine(va, "val", runs, True)
yv = np.asarray(va.a["c_y"]).astype(np.float64)
tsf = np.repeat(np.asarray(va.a["timestamp"]), va.n_cand)
early_row = tsf < np.median(np.asarray(va.a["timestamp"]))


def lifts(mask):
    bs = yv[mask].mean()
    return np.array(
        [
            yv[mask & (bv_sp == k)].mean() / bs - 1
            if (mask & (bv_sp == k)).any()
            else 0
            for k in range(6)
        ]
    )


L_all, L_e, L_l = lifts(np.ones(len(yv), bool)), lifts(early_row), lifts(~early_row)
oof = np.where(
    early_row, np.r_[L_l, 0][bv_sp], np.r_[L_e, 0][bv_sp]
)  # bucket -1 -> index 6 -> 0
res = {}
for kk in [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]:
    m_in, _ = B.evaluate(va, vs + kk * np.r_[L_all, 0][bv_sp])
    m_oof, _ = B.evaluate(va, vs + kk * oof)
    res[kk] = (m_in["val_all"], m_oof["val_all"], m_oof["val_early"], m_oof["val_late"])
    print(
        f"k {kk:5.2f}  in-sample {m_in['val_all']:.6f}  oof {m_oof['val_all']:.6f} early {m_oof['val_early']:.6f} late {m_oof['val_late']:.6f}",
        flush=True,
    )
json.dump(
    {
        "lift": L_all.tolist(),
        "lift_early": L_e.tolist(),
        "lift_late": L_l.tolist(),
        "res": {str(k): v for k, v in res.items()},
    },
    open(
        os.path.expanduser(f"~/avito_claude/research_claude/f5_leak_g{MIN_GAP}.json"),
        "w",
    ),
    indent=1,
)
print("DONE")
