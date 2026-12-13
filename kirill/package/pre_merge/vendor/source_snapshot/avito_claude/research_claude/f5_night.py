"""07.11: f5 buckets without night pairs. Rebuilds the 18-bucket f5 assignment of research_fable/f5_ext.py (checked equal to the saved
files), finds the hour of the batch f5 update (up-rate of f5 for pairs whose interval covers hour H vs not), and writes copies of the bucket
files where pairs shorter than 24 h that cover the update moment get bucket -1 (no lift). research_claude/adj/f5_bucket_ext_{val,test}_nonight.npy.
CPU, read-only for other folders."""

import glob, json, os, sys, time

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
import blend as B
from train_nn import Split

t0 = time.time()


def log(*a):
    print(*a, round(time.time() - t0), flush=True)


DATA = B.DATA
FS = ["f1", "f2", "f3", "f4", "f5"]


def raw(split):
    cols = ["feed_id", "timestamp", "item_id"] + FS
    t = pa.concat_tables(
        [
            pq.read_table(f, columns=cols)
            for f in sorted(glob.glob(f"{DATA}/{split}/impressions/*.parquet"))
        ]
    )
    lens = pc.list_value_length(t["item_id"]).to_numpy(zero_copy_only=False)
    d = {}
    for c in cols:
        col = t[c].combine_chunks()
        d[c] = (
            col.flatten().to_numpy(zero_copy_only=False)
            if (pa.types.is_list(col.type) or pa.types.is_large_list(col.type))
            else np.repeat(col.to_numpy(zero_copy_only=False), lens)
        )
    return d


v, t = raw("val"), raw("test")
n_v = len(v["feed_id"])
log("raw", n_v, len(t["feed_id"]))
tsr = np.concatenate([v["timestamp"], t["timestamp"]]).astype(np.int64)
if tsr.max() > 1e12:
    tsr = tsr // 1000
fid = np.concatenate([v["feed_id"], t["feed_id"]]).astype(np.int64)
item = np.concatenate([v["item_id"], t["item_id"]]).astype(np.int64)
f5 = np.concatenate([v["f5"], t["f5"]]).astype(np.float64)
o = np.lexsort((fid, tsr, item))
it_s, ts_s, f5_s = item[o], tsr[o], f5[o]
key = (it_s << 32) | ts_s
n = len(o)


def nxt_at(g):
    j = np.searchsorted(key, (it_s << 32) | (ts_s + g), side="left")
    ok = j < n
    j2 = np.minimum(j, n - 1)
    ok &= it_s[j2] == it_s
    return np.where(ok, j2, -1)


nx = nxt_at(1800)
nx0 = nxt_at(1)


def gapd(j):
    return (
        np.where(j >= 0, ts_s[np.maximum(j, 0)] - ts_s, np.nan),
        np.where(j >= 0, f5_s[np.maximum(j, 0)] - f5_s, np.nan),
        np.where(j >= 0, ts_s[np.maximum(j, 0)], -1),
    )


gap_n, d_n, tp_n = gapd(nx)
gap_0, d_0, tp_0 = gapd(nx0)
GB = [1800, 6 * 3600, 86400, 2 * 86400, 4 * 86400]
gb = np.where(np.isnan(gap_n), -1, np.digitize(np.nan_to_num(gap_n), GB))
sg = np.where(np.isnan(d_n), 2, np.where(d_n > 0, 0, np.where(d_n < 0, 1, 2)))
lt30 = (~np.isnan(gap_0)) & (gap_0 < 1800)
sg0 = np.where(d_0 > 0, 0, np.where(d_0 < 0, 1, 2))
bucket = np.where(gb >= 1, gb * 3 + sg, np.where(lt30, sg0, -1)).astype(np.int64)
partner_ts = np.where(gb >= 1, tp_n, np.where(lt30, tp_0, -1))
# update hour: pairs 30 min - 6 h, up-rate of f5 when the interval covers clock hour H (UTC) vs not
m = gb == 1
a, b = ts_s[m], partner_ts[m]
up = d_n[m] > 0
rows = []
for H in range(24):
    # first moment >= a with hour H
    day = a // 86400
    mom = day * 86400 + H * 3600
    mom = np.where(mom < a, mom + 86400, mom)
    cov = mom <= b
    rows.append(
        (
            H,
            round(float(cov.mean()), 4),
            round(float(up[cov].mean()), 4) if cov.any() else None,
            round(float(up[~cov].mean()), 4),
        )
    )
log("hour cover_share up_cov up_notcov", json.dumps(rows))
H0 = max(rows, key=lambda r: (r[2] or 0) - r[3])[0]
log("update hour UTC", H0)
day = ts_s // 86400
mom = day * 86400 + H0 * 3600
mom = np.where(mom < ts_s, mom + 86400, mom)
night = (partner_ts >= 0) & (mom <= partner_ts) & (bucket >= 0) & (bucket < 9)
inv = np.empty(n, np.int64)
inv[o] = np.arange(n)
bucket_r, night_r = bucket[inv], night[inv]


def key2(f, i):
    return (np.asarray(f, np.int64) << 32) | np.asarray(i, np.int64)


def to_split(sp, f_raw, i_raw):
    k_sp = key2(
        np.repeat(np.asarray(sp.a["feed_id"]), sp.n_cand), np.asarray(sp.a["c_item"])
    )
    k_raw = key2(f_raw, i_raw)
    oo = np.argsort(k_raw)
    idx = np.searchsorted(k_raw[oo], k_sp)
    assert np.array_equal(k_raw[oo][idx], k_sp)
    return oo[idx]


va, te = Split("val"), Split("test")
iv = to_split(va, v["feed_id"], v["item_id"])
it_ = to_split(te, t["feed_id"], t["item_id"]) + n_v
bv, bt = bucket_r[iv], bucket_r[it_]
nv, nt = night_r[iv], night_r[it_]
ov, ot = (
    np.load("research_fable/f5_bucket_ext_val.npy"),
    np.load("research_fable/f5_bucket_ext_test.npy"),
)
log("mismatch vs saved val/test", int((bv != ov).sum()), int((bt != ot).sum()))
assert (bv != ov).mean() < 1e-4 and (bt != ot).mean() < 1e-4
cov_v, cov_t = (ov >= 0) & (ov < 9), (ot >= 0) & (ot < 9)
log(
    "night share of <24h bucket rows: val",
    round(float(nv[cov_v].mean()), 4),
    "test",
    round(float(nt[cov_t].mean()), 4),
    "rows: val",
    int(nv.sum()),
    "test",
    int(nt.sum()),
    "of all test rows",
    round(float(nt.mean()), 4),
)
y = np.asarray(va.a["c_y"]).astype(np.float64)
base = y.mean()
for k in range(9):
    mk = ov == k
    md = mk & ~nv
    log(
        "bucket",
        k,
        "val day n",
        int(md.sum()),
        "lift",
        round(float(y[md].mean() / base - 1), 3) if md.sum() else None,
        "val night n",
        int((mk & nv).sum()),
        "test day",
        int(((ot == k) & ~nt).sum()),
        "test night",
        int(((ot == k) & nt).sum()),
    )
np.save("research_claude/adj/f5_bucket_ext_val_nonight.npy", np.where(nv, -1, ov))
np.save("research_claude/adj/f5_bucket_ext_test_nonight.npy", np.where(nt, -1, ot))
log("DONE")
