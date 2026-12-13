"""06.11: the future model (leak4/leak5 A on B init) under a truncated future, as in test.
Val rows always see >= 4 d of future (val + 1 d gap + test); test rows see 0-4 d (public 2.5-4 d, private 0-2.5 d).
Simulation on val: cut off all val rows with ts >= c for c = val_start + {1, 1.5, 2, 3} d (test rows excluded), recompute features and adj
on rows ts < c only; gain of sub + ext_trunc + k * adj_trunc over sub + ext_trunc by feed horizon (c - ts) and k; the same feeds with the full
future for reference. Centering as in sub_leak.py (full-val center). research_fable/leak_horizon.{log,json}. CPU 4 threads, read-only."""

import glob, json, os, sys, time

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
import lightgbm as lgb
from blend import RUNS, feed_rank, future_flags
from train_nn import Split

t0 = time.time()
out = {}


def log(*a):
    print(*a, round(time.time() - t0), flush=True)


DATA = "work/avito_jupyter_bundle/work/data/competition"
FS = ["f1", "f2", "f3", "f4", "f5"]
D = 86400
VERS = [v for v in sys.argv[1:]] or ["leak4"]


def flat(t, cols):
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


def load(split):
    cols = ["feed_id", "timestamp", "item_id"] + FS
    parts = []
    for f in sorted(glob.glob(f"{DATA}/{split}/impressions/*.parquet")):
        t = pq.read_table(f, columns=cols)
        d = flat(t, cols)
        parts.append(
            {
                k: (v.astype(np.float32) if k in FS else v.astype(np.int64))
                for k, v in d.items()
            }
        )
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


NAMES = (
    FS
    + ["log_gap_next"]
    + [f"dn_{c}" for c in FS]
    + [f"dl1_{c}" for c in FS]
    + [f"dl4_{c}" for c in FS]
    + [
        "n_later_1d",
        "n_later_1_4d",
        "n_earlier_1d",
        "log_gap_next2",
        "dn2_f5",
        "dl2_f5",
        "dl2_f4",
        "n_later_6h",
        "t_to_end_d",
    ]
)
IX = {n: i for i, n in enumerate(NAMES)}


def feats(item, ts, F, t_end):
    """As in leak_train4/5.py; also returns the extended f5 bucket (f5_ext.py logic) of each row."""
    o = np.lexsort((ts, item))
    it_s, ts_s, F_s = item[o], ts[o], F[o]
    n = len(o)
    ar = np.arange(n)
    key = (it_s << 32) | ts_s

    def nxt_from(ts0, gap):
        j = np.searchsorted(key, (it_s << 32) | (ts0 + gap), side="left")
        ok = j < n
        j2 = np.minimum(j, n - 1)
        ok &= it_s[j2] == it_s
        return np.where(ok, j2, -1)

    def last_within(h):
        j = np.searchsorted(key, (it_s << 32) | (ts_s + h), side="right") - 1
        ok = (j >= 0) & (j > ar)
        j2 = np.maximum(j, 0)
        ok &= (it_s[j2] == it_s) & (ts_s[j2] > ts_s)
        return np.where(ok, j2, -1)

    def cnt(lo, hi):
        return (
            np.searchsorted(key, (it_s << 32) | (ts_s + hi), side="right")
            - np.searchsorted(key, (it_s << 32) | (ts_s + lo), side="left")
        ).astype(np.float32)

    def dF(j, cols=None):
        Fc = F_s if cols is None else F_s[:, cols]
        return np.where(
            j[:, None] >= 0, Fc[np.maximum(j, 0)] - Fc, np.float32(np.nan)
        ).astype(np.float32)

    def gap_of(j):
        return np.log1p(np.where(j >= 0, ts_s[np.maximum(j, 0)] - ts_s, np.nan)).astype(
            np.float32
        )

    nx = nxt_from(ts_s, 1800)
    nx2 = np.where(nx >= 0, nxt_from(ts_s[np.maximum(nx, 0)], 1800), -1)
    l1, l2, l4 = last_within(D), last_within(2 * D), last_within(4 * D)
    n_earlier = (
        np.searchsorted(key, (it_s << 32) | (ts_s - 1), side="right")
        - np.searchsorted(key, (it_s << 32) | (ts_s - D), side="left")
    ).astype(np.float32)
    X = np.column_stack(
        [
            F_s.astype(np.float32),
            gap_of(nx),
            dF(nx),
            dF(l1),
            dF(l4),
            cnt(1800, D),
            cnt(D, 4 * D),
            n_earlier,
            gap_of(nx2),
            dF(nx2, [4]),
            dF(l2, [4]),
            dF(l2, [3]),
            cnt(1800, 6 * 3600),
            (np.minimum(t_end - ts_s, 4 * D) / float(D)).astype(np.float32),
        ]
    )
    assert X.shape[1] == len(NAMES)
    # extended f5 buckets (f5_ext.py): gap bins of the first show >= 30 min later x sign of d f5; < 30 min from the first show >= 1 s later
    nx0 = nxt_from(ts_s, 1)
    gap_n = np.where(nx >= 0, ts_s[np.maximum(nx, 0)] - ts_s, np.nan).astype(np.float64)
    d5n = np.where(nx >= 0, F_s[np.maximum(nx, 0), 4] - F_s[:, 4], np.nan)
    gap_0 = np.where(nx0 >= 0, ts_s[np.maximum(nx0, 0)] - ts_s, np.nan).astype(
        np.float64
    )
    d50 = np.where(nx0 >= 0, F_s[np.maximum(nx0, 0), 4] - F_s[:, 4], np.nan)
    GB = [1800, 6 * 3600, 86400, 2 * 86400, 4 * 86400]
    gb = np.where(np.isnan(gap_n), -1, np.digitize(np.nan_to_num(gap_n, nan=0.0), GB))
    sg5 = np.where(np.isnan(d5n), 2, np.where(d5n > 0, 0, np.where(d5n < 0, 1, 2)))
    lt30 = (~np.isnan(gap_0)) & (gap_0 < 1800)
    sg5_0 = np.where(d50 > 0, 0, np.where(d50 < 0, 1, 2))
    bucket = np.where(gb >= 1, gb * 3 + sg5, np.where(lt30, sg5_0, -1)).astype(np.int64)
    inv = np.empty(n, np.int64)
    inv[o] = ar
    return X[inv], bucket[inv]


v = load("val")
te_ = load("test")
n_v = len(v["item_id"])
log("raw", n_v, len(te_["item_id"]))
va = Split("val")
nf = len(va)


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


iv_ = to_split(va, v["feed_id"], v["item_id"])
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


W = {
    "lagc2": 2,
    "t4c4": 2,
    "n3ac2_lo": 2,
    "sslc3_lo": 2,
    "s103c4_lo": 2,
    "m17c3_lo": 4,
    "m24c2_lo": 4,
    "m28c3_lo": 2,
}
s_sub = (
    sum(grp([f"ftval_{k}_s0", f"ftval_{k}_s1"]) * w_ for k, w_ in W.items())
    / sum(W.values())
    + corr
)
log("sub ready")
# extended-bucket lifts from full val (as in sub_leak.py)
bE_full = np.load("research_fable/f5_bucket_ext_val.npy")
base_ctr = y.mean()
G = {
    "<30m": [0, 1, 2],
    "30m-24h": [3, 4, 5, 6, 7, 8],
    "1-2d": [9, 10, 11],
    "2-4d": [12, 13, 14],
}
KG = {"<30m": 0.1, "30m-24h": 0.07, "1-2d": 0.1, "2-4d": 0.1}
lift = np.zeros(19)
for g, ks in G.items():
    for b in ks:
        m = bE_full == b
        lift[b] = KG[g] * (y[m].mean() / base_ctr - 1) if m.sum() > 50 else 0.0


def ext_of(b):
    return lift[np.where(b < 0, 18, b)]


models = {V: lgb.Booster(model_file=f"research_fable/{V}_A.txt") for V in VERS}
centers = {}
for V in VERS:
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    centers[V] = float(av[hv].mean())
out["centers"] = centers
# full future (val + test), as in the training scripts
item = np.concatenate([v["item_id"], te_["item_id"]])
tsr = np.concatenate([v["timestamp"], te_["timestamp"]])
F = np.stack([np.concatenate([v[c], te_[c]]) for c in FS], 1)
Xf, bf = feats(item, tsr, F, int(tsr.max()))
Xf, bf = Xf[:n_v][iv_], bf[:n_v][iv_]
out["bucket_mismatch_full"] = int((bf != bE_full).sum())
log("bucket check vs f5_bucket_ext_val mismatch rows", out["bucket_mismatch_full"])


def hasfut(Xm):
    return (
        np.isfinite(Xm[:, IX["log_gap_next"]])
        | (Xm[:, IX["n_later_1d"]] > 0)
        | (Xm[:, IX["n_later_1_4d"]] > 0)
    )


adj_full = {V: models[V].predict(Xf, raw_score=True) for V in VERS}
hf_full = hasfut(Xf)
for V in VERS:
    a = adj_full[V]
    log(
        V,
        "full adj check vs saved",
        round(float(np.abs(a - np.load(f"research_fable/{V}_adj_val.npy")).max()), 5),
    )


def cen(a, h, V):
    return np.where(h, a - centers[V], 0.0)


def A_of(V_adj, hf):
    if len(VERS) == 1:
        return cen(V_adj[VERS[0]], hf, VERS[0])
    return sum(cen(V_adj[V], hf, V) for V in VERS) / len(VERS)


ext_full = ext_of(bf)
a_full = A_of(adj_full, hf_full)
KS = [0.02, 0.03, 0.04, 0.05, 0.06, 0.08]
HB = [
    ("0-6h", 0, 6 * 3600),
    ("6-24h", 6 * 3600, D),
    ("1-2d", D, 2 * D),
    ("2-3d", 2 * D, 3 * D),
]
v0 = int(v["timestamp"].min())
v_end = int(v["timestamp"].max()) + 1
out["val_span_d"] = round((v_end - v0) / D, 3)
res = {}
for cd_ in [1.0, 1.5, 2.0, 3.0]:
    c = min(v0 + int(cd_ * D), v_end)
    keep = v["timestamp"] < c
    Xt, bt = feats(
        v["item_id"][keep],
        v["timestamp"][keep],
        np.stack([v[k][keep] for k in FS], 1),
        c,
    )
    # map truncated raw rows back to split order: rows of split with raw ts < c
    full_idx = np.flatnonzero(keep)
    pos = np.full(n_v, -1, np.int64)
    pos[full_idx] = np.arange(len(full_idx))
    p = pos[iv_]
    rows = p >= 0
    Xs = np.full((n_v, Xt.shape[1]), np.nan, np.float32)
    Xs[rows] = Xt[p[rows]]
    bs = np.full(n_v, -1, np.int64)
    bs[rows] = bt[p[rows]]
    hf_t = hasfut(Xs) & rows
    adj_t = {
        V: models[V].predict(np.nan_to_num(Xs, nan=np.nan), raw_score=True)
        for V in VERS
    }
    a_tr = A_of(adj_t, hf_t)
    ext_tr = np.where(rows, ext_of(bs), 0.0)
    feeds = ts < c
    h = c - ts
    base_tr = ndcg(s_sub + ext_tr)
    base_full = ndcg(s_sub + ext_full)
    r = {
        "cut_d": cd_,
        "feeds": int(feeds.sum()),
        "rows": int(rows.sum()),
        "cover_trunc": round(float(hf_t[rows].mean()), 4),
        "cover_full_same_rows": round(float(hf_full[rows].mean()), 4),
        "adj_trunc_mean_covered": round(float(a_tr[hf_t].mean()), 4),
        "ext_trunc_vs_full_same_rows": round(
            float((ext_tr[rows] - ext_full[rows]).mean()), 5
        ),
        "by_h": {},
    }
    for nm, lo, hi in HB:
        m = feeds & (h > lo) & (h <= hi)
        if m.sum() < 500:
            continue
        rr = {
            "feeds": int(m.sum()),
            "cover_trunc": round(float(hf_t[rows & np.repeat(m, va.n_cand)].mean()), 4)
            if (rows & np.repeat(m, va.n_cand)).any()
            else None,
            "base_trunc": round(float(base_tr[m].mean()), 6),
            "base_full": round(float(base_full[m].mean()), 6),
            "k": {},
        }
        for k in KS:
            d_tr = ndcg(s_sub + ext_tr + k * a_tr)[m] - base_tr[m]
            d_fu = ndcg(s_sub + ext_full + k * a_full)[m] - base_full[m]
            rr["k"][str(k)] = {
                "d_trunc": round(float(d_tr.mean()), 6),
                "se_trunc": round(float(d_tr.std() / np.sqrt(m.sum())), 6),
                "d_full": round(float(d_fu.mean()), 6),
                "se_full": round(float(d_fu.std() / np.sqrt(m.sum())), 6),
            }
        r["by_h"][nm] = rr
        log(f"cut {cd_}d h {nm}", json.dumps(rr))
    m = feeds
    rr = {"feeds": int(m.sum()), "k": {}}
    for k in KS:
        d_tr = ndcg(s_sub + ext_tr + k * a_tr)[m] - base_tr[m]
        d_fu = ndcg(s_sub + ext_full + k * a_full)[m] - base_full[m]
        rr["k"][str(k)] = {
            "d_trunc": round(float(d_tr.mean()), 6),
            "se_trunc": round(float(d_tr.std() / np.sqrt(m.sum())), 6),
            "d_full": round(float(d_fu.mean()), 6),
        }
    r["by_h"]["all<cut"] = rr
    log(f"cut {cd_}d all", json.dumps(r | {"by_h": rr}))
    res[str(cd_)] = r
out["res"] = res
out["vers"] = VERS
json.dump(
    out,
    open(f"research_fable/leak_horizon_{'_'.join(VERS)}.json", "w"),
    indent=1,
    ensure_ascii=False,
)
log("done")
