"""06.11, after public 0.38910 (sub = best + m24c2 x2 + m28c3 + f5 k 0.07).
(1) where the gain sits: by segment, sub_base - best, f5 - sub_base, m24c2 vs m17c3 (fine-tuned and raw c2 snapshots).
(2) f5-dynamics extension: next show of the same item in val/test at any gap (< 30 min, 30 min - 6 h, 6 - 24 h, 1 - 2 d, 2 - 4 d, > 4 d) x sign,
    d-f1..f4 of the next show, number of later shows, previous show (legit, both splits) - CTR lifts on val and OOF NDCG by halves on top of sub_base.
research_fable/f5_ext.{log,json}. CPU, 4 threads, read-only."""

import glob, json, os, sys, time

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
import blend as B
from blend import RUNS, feed_rank, future_flags
from train_nn import Split

t0 = time.time()
out = {}


def log(*a):
    print(*a, round(time.time() - t0), flush=True)


DATA = B.DATA
va = Split("val")
nf = len(va)
y = np.asarray(va.a["c_y"]).astype(np.float64)
ts = np.asarray(va.a["timestamp"]).astype(np.int64)
fh, fc, _ = future_flags(va)
corr = 10.0 * fh - 0.5 * fc
fidr = np.repeat(np.arange(nf), va.n_cand)
pos_in = np.arange(len(y)) - va.c_off[fidr]
disc = 1.0 / np.log2(pos_in + 2.0)
npos = np.bincount(fidr, weights=y, minlength=nf)
cd = np.cumsum(1.0 / np.log2(np.arange(2, va.n_cand.max() + 2)))
idcg = np.where(npos > 0, cd[np.maximum(npos.astype(int) - 1, 0)], 1.0)


def ndcg(s):
    o = np.lexsort((y, -s, fidr))
    return np.where(
        npos > 0, np.bincount(fidr, weights=y[o] * disc, minlength=nf) / idcg, 1.0
    )


def grp(runs):
    return sum(
        feed_rank(va, np.load(f"{RUNS}/{r}/val_scores.npy").astype(np.float64))
        for r in runs
    ) / len(runs)


R = {
    "lag": grp(["ftval_lagc2_s0", "ftval_lagc2_s1"]),
    "main": grp(["ftval_t4c4_s0", "ftval_t4c4_s1"]),
    "s103c3": grp(["ftval_sslc3_lo_s0", "ftval_sslc3_lo_s1"]),
    "s103c4": grp(["ftval_s103c4_lo_s0", "ftval_s103c4_lo_s1"]),
    "n3c2": grp(["ftval_n3ac2_lo_s0", "ftval_n3ac2_lo_s1"]),
    "m17c3": grp(["ftval_m17c3_lo_s0", "ftval_m17c3_lo_s1"]),
    "m24c2": grp(["ftval_m24c2_lo_s0", "ftval_m24c2_lo_s1"]),
    "m24c1": grp(["ftval_m24c1_lo_s0", "ftval_m24c1_lo_s1"]),
    "m28c3": grp(["ftval_m28c3_lo_s0", "ftval_m28c3_lo_s1"]),
    "m28c2": grp(["ftval_m28c2_lo_s0", "ftval_m28c2_lo_s1"]),
    "raw_m24c2": grp(["seed124_preM15k/snapshots/c2"]),
    "raw_m17c2": grp(["seed117_pre1_nce3/snapshots/c2"]),
    "raw_m17c3": grp(["seed117_pre1_nce3/snapshots/c3"]),
    "raw_m28c3": grp(["seed128_pre1_nce3/snapshots/c3"]),
}
best = dict(lag=2, main=2, n3c2=2, s103c3=2, s103c4=2, m17c3=4)
sub = {**best, "m24c2": 4, "m28c3": 2}


def blend(w):
    return sum(R[k] * x for k, x in w.items()) / sum(w.values()) + corr


n_best, n_sub = ndcg(blend(best)), ndcg(blend(sub))
lift6 = np.r_[json.load(open("research_claude/f5_leak_g1800.json"))["lift"], 0.0]
bv6 = np.load("research_claude/f5_bucket_val_g1800.npy")
s_sub = blend(sub)
n_subf5 = ndcg(s_sub + 0.07 * lift6[bv6])
log("best %.6f sub %.6f sub+f5 %.6f" % (n_best.mean(), n_sub.mean(), n_subf5.mean()))
cold = np.load(f"{RUNS}/_cold_val.npy").astype(bool)
cs = np.bincount(fidr, weights=cold, minlength=nf) / va.n_cand
early = ts < np.median(ts)
segs = {
    "all": np.ones(nf, bool),
    "early": early,
    "late": ~early,
    "hist<=20": va.n_hist <= 20,
    "hist21-100": (va.n_hist > 20) & (va.n_hist <= 100),
    "hist101-255": (va.n_hist > 100) & (va.n_hist < 256),
    "hist>=256": va.n_hist >= 256,
    "cold<0.2": cs < 0.2,
    "cold0.2-0.35": (cs >= 0.2) & (cs < 0.35),
    "cold0.35-0.5": (cs >= 0.35) & (cs < 0.5),
    "cold>=0.5": cs >= 0.5,
    "ncand<=50": va.n_cand <= 50,
    "ncand51-100": (va.n_cand > 50) & (va.n_cand <= 100),
    "ncand>100": va.n_cand > 100,
}


def seg(d):
    return {
        s: [
            round(float(d[m].mean()), 5),
            round(float(d[m].std() / np.sqrt(m.sum())), 5),
        ]
        for s, m in segs.items()
    }


nds = {k: ndcg(R[k] + corr) for k in R}
out["gain_by_segment"] = {
    "sub-best": seg(n_sub - n_best),
    "f5-sub": seg(n_subf5 - n_sub),
    "subf5-best": seg(n_subf5 - n_best),
    "m24c2-m17c3": seg(nds["m24c2"] - nds["m17c3"]),
    "raw_m24c2-raw_m17c2": seg(nds["raw_m24c2"] - nds["raw_m17c2"]),
    "raw_m24c2-raw_m17c3": seg(nds["raw_m24c2"] - nds["raw_m17c3"]),
    "m28c3-m17c3": seg(nds["m28c3"] - nds["m17c3"]),
    "m24c2-raw_m24c2": seg(nds["m24c2"] - nds["raw_m24c2"]),
    "m24c2-m24c1": seg(nds["m24c2"] - nds["m24c1"]),
}
out["single_all"] = {k: round(float(nds[k].mean()), 5) for k in R}
log(
    "segments",
    json.dumps({k: v["all"] for k, v in out["gain_by_segment"].items()}),
    json.dumps(out["single_all"]),
)
# ---------- (2) raw rows val + test with f1..f5 ----------
sch = pq.read_schema(sorted(glob.glob(f"{DATA}/val/impressions/*.parquet"))[0])
log("val schema", sch.names)
FS = [c for c in ["f1", "f2", "f3", "f4", "f5"] if c in sch.names]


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
fid = np.concatenate([v["feed_id"], t["feed_id"]]).astype(np.int64)
tsr = np.concatenate([v["timestamp"], t["timestamp"]]).astype(np.int64)
if tsr.max() > 1e12:
    tsr = tsr // 1000
item = np.concatenate([v["item_id"], t["item_id"]]).astype(np.int64)
F = np.stack([np.concatenate([v[c], t[c]]).astype(np.float64) for c in FS], 1)
o = np.lexsort((fid, tsr, item))
it_s, ts_s, F_s = item[o], tsr[o], F[o]
key = (it_s << 32) | ts_s
n = len(o)
ar = np.arange(n)


def nxt_at(gap_min):  # first later row of the same item at least gap_min s later
    j = np.searchsorted(key, (it_s << 32) | (ts_s + gap_min), side="left")
    ok = j < n
    j2 = np.minimum(j, n - 1)
    ok &= it_s[j2] == it_s
    return np.where(ok, j2, -1)


def prv_at(gap_min):  # latest earlier row of the same item at least gap_min s earlier
    j = np.searchsorted(key, (it_s << 32) | (ts_s - gap_min), side="right") - 1
    ok = j >= 0
    j2 = np.maximum(j, 0)
    ok &= it_s[j2] == it_s
    return np.where(ok, j2, -1)


nx = nxt_at(1800)
nx0 = nxt_at(1)
pv = prv_at(1800)


def gapd(j):
    return np.where(j >= 0, ts_s[np.maximum(j, 0)] - ts_s, np.nan), np.where(
        j[:, None] >= 0, F_s[np.maximum(j, 0)] - F_s, np.nan
    )


gap_n, dF_n = gapd(nx)
gap_0, dF_0 = gapd(nx0)
gap_p, dF_p = gapd(pv)
gap_p, dF_p = -gap_p, -dF_p  # prev: current - prev
cnt_1d = np.searchsorted(
    key, (it_s << 32) | (ts_s + 86400), side="right"
) - np.searchsorted(key, (it_s << 32) | (ts_s + 1), side="left")
inv = np.empty(n, np.int64)
inv[o] = ar


def back(a):
    return a[inv]


gap_n, dF_n, gap_0, dF_0, gap_p, dF_p, cnt_1d = (
    back(gap_n),
    back(dF_n),
    back(gap_0),
    back(dF_0),
    back(gap_p),
    back(dF_p),
    back(cnt_1d),
)


# map raw rows -> Split order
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


iv = to_split(va, v["feed_id"], v["item_id"])
te = Split("test")
it_ = to_split(te, t["feed_id"], t["item_id"]) + n_v
log("mapped")
# buckets
GB = [
    1800,
    6 * 3600,
    86400,
    2 * 86400,
    4 * 86400,
]  # gap bins: 0:<30m(from nx0) 1:30m-6h 2:6-24h 3:1-2d 4:2-4d 5:>4d


def gbin(g):  # gap from nx (>= 1800)
    return np.where(np.isnan(g), -1, np.digitize(np.nan_to_num(g, nan=0.0), GB))  # 1..5


sg5 = np.where(
    np.isnan(dF_n[:, -1]),
    2,
    np.where(dF_n[:, -1] > 0, 0, np.where(dF_n[:, -1] < 0, 1, 2)),
)
gb = gbin(gap_n)
# <30 min bucket from nx0 where nx0 gap < 1800
lt30 = (~np.isnan(gap_0)) & (gap_0 < 1800)
sg5_0 = np.where(dF_0[:, -1] > 0, 0, np.where(dF_0[:, -1] < 0, 1, 2))
bucket_ext = np.where(
    gb >= 1, (gb - 1 + 1) * 3 + sg5, np.where(lt30, sg5_0, -1)
).astype(
    np.int64
)  # 0-2: <30m; 3-5: 30m-6h; 6-8: 6-24h; 9-11: 1-2d; 12-14: 2-4d; 15-17: >4d
names = [
    f"{g} {s}"
    for g in ["<30m", "30m-6h", "6-24h", "1-2d", "2-4d", ">4d"]
    for s in ["up", "down", "same"]
]
bE_v, bE_t = bucket_ext[iv], bucket_ext[it_]
b6 = np.where(
    (gb == 1) | (gb == 2), (gb - 1) * 3 + sg5, -1
)  # reproduces the 6 buckets of f5_leak2
out["b6_mismatch_rows"] = int((b6[iv] != bv6).sum())
log("buckets vs f5_leak2 mismatch rows", out["b6_mismatch_rows"])
base_ctr = y.mean()


def lifts(b, nb, mask):
    bs = y[mask].mean()
    return np.array(
        [
            y[mask & (b == k)].mean() / bs - 1 if (mask & (b == k)).sum() > 50 else 0.0
            for k in range(nb)
        ]
    )


def table(b, nb, nm, bt):
    return {
        nm[k]: {
            "n_val": int((b == k).sum()),
            "share_val": round(float((b == k).mean()), 4),
            "share_test": round(float((bt == k).mean()), 4),
            "ctr": round(float(y[b == k].mean()), 4) if (b == k).any() else None,
            "lift": round(float(y[b == k].mean() / base_ctr - 1), 3)
            if (b == k).any()
            else None,
        }
        for k in range(nb)
    }


out["ext_buckets"] = table(bE_v, 18, names, bE_t)
out["cover"] = {
    "val_ext": round(float((bE_v >= 0).mean()), 4),
    "test_ext": round(float((bE_t >= 0).mean()), 4),
    "val_6": round(float((bv6 >= 0).mean()), 4),
    "test_6": round(float((bE_t // 3 == 1).mean() + (bE_t // 3 == 2).mean()), 4),
}
log("ext buckets", json.dumps(out["ext_buckets"]), out["cover"])
er = early[fidr]


def oof_eval(b, nb, ks, base_s, tag):
    L_all, L_e, L_l = (
        lifts(b, nb, np.ones(len(y), bool)),
        lifts(b, nb, er),
        lifts(b, nb, ~er),
    )
    oof = np.where(er, np.r_[L_l, 0.0][b], np.r_[L_e, 0.0][b])
    ins = np.r_[L_all, 0.0][b]
    res = {}
    for k in ks:
        n_o = ndcg(base_s + k * oof)
        n_i = ndcg(base_s + k * ins)
        res[str(k)] = {
            "oof": round(float(n_o.mean()), 6),
            "oof_early": round(float(n_o[early].mean()), 6),
            "oof_late": round(float(n_o[~early].mean()), 6),
            "in": round(float(n_i.mean()), 6),
        }
    log(tag, json.dumps(res))
    return res, oof, ins


KS = [0.03, 0.05, 0.07, 0.1, 0.15, 0.2]
out["f5_6_on_sub"], oof6, ins6 = oof_eval(bv6, 6, KS, s_sub, "f5 6 buckets on sub")
out["f5_ext_on_sub"], oofE, insE = oof_eval(bE_v, 18, KS, s_sub, "f5 18 buckets on sub")
# only the extra buckets (<30m and >1d) on top of the 6-bucket correction k 0.07
bX = np.where((bE_v < 3) | (bE_v >= 9), bE_v, -1)
out["extra_buckets_on_sub_f5"], _, _ = oof_eval(
    bX, 18, KS, s_sub + 0.07 * lift6[bv6], "extra buckets (<30m, >1d) on sub+f5"
)
# d-f1..f4 of the next show (30m-24h), sign buckets, on top of sub+f5
res_f = {}
for j, c in enumerate(FS[:-1]):
    within = (gb == 1) | (gb == 2)
    sg = np.where(
        ~within, -1, np.where(dF_n[:, j] > 0, 0, np.where(dF_n[:, j] < 0, 1, 2))
    )[iv]
    res_f[c], _, _ = oof_eval(
        sg, 3, [0.03, 0.05, 0.1], s_sub + 0.07 * lift6[bv6], f"d_next {c} on sub+f5"
    )
    res_f[c]["lifts"] = lifts(sg, 3, np.ones(len(y), bool)).round(3).tolist()
out["dnext_f1_f4_on_sub_f5"] = res_f
# magnitude of d5: within 30m-24h, |d5| quantile bins x sign
within = ((gb == 1) | (gb == 2))[iv]
d5v = dF_n[iv, -1]
q = np.nanquantile(np.abs(d5v[within & (d5v != 0)]), [0.33, 0.66])
out["d5_abs_q"] = q.round(4).tolist()
mag = np.where(
    ~within, -1, np.where(d5v == 0, 0, 1 + np.digitize(np.abs(np.nan_to_num(d5v)), q))
)  # 0 same, 1-3 small..large
sgm = np.where(
    mag <= 0, mag, (mag - 1) * 2 + (d5v < 0) + 1
)  # 0 same, 1..6 (small up, small down, mid up, mid down, large up, large down)
gap2 = np.where(~within, -1, (gb[iv] == 2).astype(int))
bM = np.where(sgm < 0, -1, gap2 * 7 + sgm)  # 14 buckets gap x magnitude-sign
out["f5_mag_buckets_on_sub"], _, _ = oof_eval(
    bM, 14, KS, s_sub, "f5 gap x magnitude x sign (14) on sub"
)
out["f5_mag_lifts"] = lifts(bM, 14, np.ones(len(y), bool)).round(3).tolist()
# number of later shows within 1 day (any gap) - bins, on top of sub+f5
cb = np.digitize(cnt_1d[iv], [1, 2, 4, 8]) - 0
cb = np.where(cnt_1d[iv] == 0, -1, cb)  # 1:1 2:2-3 3:4-7 4:>=8 -> shift to 0..3
cb = np.where(cb >= 0, cb - 1, -1)
out["cnt_1d_lifts"] = lifts(cb, 4, np.ones(len(y), bool)).round(3).tolist()
out["cnt_1d_share"] = [round(float((cb == k).mean()), 4) for k in range(4)]
out["cnt_1d_on_sub_f5"], _, _ = oof_eval(
    cb, 4, [0.03, 0.05, 0.1], s_sub + 0.07 * lift6[bv6], "later-show count on sub+f5"
)
# previous show (legit): gap bins x sign of f5 change since previous show
gpb = np.where(
    np.isnan(gap_p), -1, np.digitize(np.nan_to_num(gap_p), [6 * 3600, 86400])
)  # 0:30m-6h 1:6-24h 2:>1d
sgp = np.where(dF_p[:, -1] > 0, 0, np.where(dF_p[:, -1] < 0, 1, 2))
bP = np.where(gpb >= 0, gpb * 3 + sgp, -1)[iv]
out["prev_lifts"] = lifts(bP, 9, np.ones(len(y), bool)).round(3).tolist()
out["prev_share"] = [round(float((bP == k).mean()), 4) for k in range(9)]
out["prev_on_sub_f5"], _, _ = oof_eval(
    bP,
    9,
    [0.03, 0.05, 0.1],
    s_sub + 0.07 * lift6[bv6],
    "prev-show f5 dynamics on sub+f5",
)
# f5 lift by segment: where does the f5 gain sit (cold rows vs warm, by half)
d = n_subf5 - n_sub
out["f5_gain_rows"] = {
    "covered_rows_cold_share": round(float(cold[bv6 >= 0].mean()), 4),
    "all_rows_cold_share": round(float(cold.mean()), 4),
    "pos_covered_share": round(float((bv6 >= 0)[y > 0].mean()), 4),
}
np.save("research_fable/f5_bucket_ext_val.npy", bE_v)
np.save("research_fable/f5_bucket_ext_test.npy", bE_t)
json.dump(out, open("research_fable/f5_ext.json", "w"), indent=1, ensure_ascii=False)
log("done")
