"""06.11 v2: future-dynamics model learned on TRAIN; A is boosted ON TOP of B (init_score), adj = A increment only (days 11-13, ~59M rows) instead of val lifts.
Per row: current f1-f5; next show of the same item >= 30 min later (gap, d f1-f5); last show within 1 d and within 4 d (d f1-f5);
counts of later shows (30 min - 1 d, 1 - 4 d) and earlier shows (1 d); time to end of the universe (clipped 4 d).
Model A (all features) and B (current f1-f5 + time to end only), LightGBM binary; adjustment = logit A - logit B.
On val (universe val + test): sub blend + k * adj, alone and with the 6-bucket f5 correction. Saves adj for val and test.
research_fable/leak_train3.{log,json}, leak3_adj_{val,test}.npy, models leak3_{A,B}.txt; negatives 20%; transforms of adj (clip, tanh) and combination with the extended f5 buckets. CPU 4 threads, read-only; PYTHONPATH=research_fable/pylib for lightgbm."""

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
DAY0 = 1788642048
T_LO = DAY0 + 11 * 86400  # train days 11-13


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


def load(split, lo=None):
    cols = (
        ["feed_id", "timestamp", "item_id"]
        + FS
        + (["target"] if split != "test" else [])
    )
    parts = []
    for i, f in enumerate(sorted(glob.glob(f"{DATA}/{split}/impressions/*.parquet"))):
        t = pq.read_table(f, columns=cols)
        if lo is not None:
            t = t.filter(pc.greater_equal(t["timestamp"], lo))
        if t.num_rows == 0:
            continue
        d = flat(t, cols)
        parts.append(
            {
                k: (
                    v.astype(np.float32)
                    if k in FS
                    else v.astype(np.int64)
                    if k in ("timestamp", "item_id", "feed_id")
                    else v.astype(np.int8)
                )
                for k, v in d.items()
            }
        )
        if i % 100 == 0:
            log(split, "file", i, "rows so far", sum(len(p["item_id"]) for p in parts))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def feats(item, ts, F, t_end):
    o = np.lexsort((ts, item))
    it_s, ts_s, F_s = item[o], ts[o], F[o]
    n = len(o)
    key = (it_s << 32) | ts_s

    def nxt(gap):
        j = np.searchsorted(key, (it_s << 32) | (ts_s + gap), side="left")
        ok = j < n
        j2 = np.minimum(j, n - 1)
        ok &= it_s[j2] == it_s
        return np.where(ok, j2, -1)

    def last_within(h):  # latest row of the same item with ts in (ts, ts + h]
        j = np.searchsorted(key, (it_s << 32) | (ts_s + h), side="right") - 1
        ok = (j >= 0) & (j > np.arange(n))
        j2 = np.maximum(j, 0)
        ok &= (it_s[j2] == it_s) & (ts_s[j2] > ts_s)
        return np.where(ok, j2, -1)

    def cnt(lo, hi):
        return np.searchsorted(
            key, (it_s << 32) | (ts_s + hi), side="right"
        ) - np.searchsorted(key, (it_s << 32) | (ts_s + lo), side="left")

    def dF(j):
        return np.where(
            j[:, None] >= 0, F_s[np.maximum(j, 0)] - F_s, np.float32(np.nan)
        ).astype(np.float32)

    nx = nxt(1800)
    gap = np.where(nx >= 0, ts_s[np.maximum(nx, 0)] - ts_s, np.nan).astype(np.float32)
    l1, l4 = last_within(86400), last_within(4 * 86400)
    n_earlier = np.searchsorted(
        key, (it_s << 32) | (ts_s - 1), side="right"
    ) - np.searchsorted(key, (it_s << 32) | (ts_s - 86400), side="left")
    X = np.column_stack(
        [
            F_s.astype(np.float32),
            np.log1p(gap),
            dF(nx),
            dF(l1),
            dF(l4),
            cnt(1800, 86400).astype(np.float32),
            cnt(86400, 4 * 86400).astype(np.float32),
            n_earlier.astype(np.float32),
            (np.minimum(t_end - ts_s, 4 * 86400) / 86400.0).astype(np.float32),
        ]
    )
    del nx, l1, l4, n_earlier, gap
    inv = np.empty(n, np.int64)
    inv[o] = np.arange(n)
    return X[inv]


NAMES = (
    FS
    + ["log_gap_next"]
    + [f"dn_{c}" for c in FS]
    + [f"dl1_{c}" for c in FS]
    + [f"dl4_{c}" for c in FS]
    + ["n_later_1d", "n_later_1_4d", "n_earlier_1d", "t_to_end_d"]
)
CUR = [0, 1, 2, 3, 4, len(NAMES) - 1]  # model B: current f1-f5 + time to end
tr = load("train", T_LO)
n_tr = len(tr["item_id"])
log("train window rows", n_tr, "pos rate", round(float(tr["target"].mean()), 5))
Ftr = np.stack([tr[c] for c in FS], 1)
Xtr = feats(tr["item_id"], tr["timestamp"], Ftr, int(tr["timestamp"].max()))
ytr = tr["target"].astype(np.float32)
del Ftr
log(
    "train feats", Xtr.shape, "has next", round(float(np.isfinite(Xtr[:, 5]).mean()), 4)
)
# subsample: all positives + 10% negatives (weight 10); holdout by feed hash 10%
rng = np.random.default_rng(0)
fe = tr["feed_id"]
keep = (ytr > 0) | (rng.random(n_tr) < 0.2)
w = np.where(ytr > 0, 1.0, 5.0)
hold = fe % 10 == 0
idx_tr = np.flatnonzero(keep & ~hold)
idx_ho = np.flatnonzero(keep & hold)
log("sample", len(idx_tr), len(idx_ho))
del tr
P = dict(
    objective="binary",
    learning_rate=0.05,
    num_leaves=63,
    min_data_in_leaf=500,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=10,
    num_threads=4,
    verbose=-1,
    max_bin=127,
)


def fit(cols, rounds, tag, init_tr=None, init_ho=None, leaves=63):
    p = {**P, "num_leaves": leaves}
    ds = lgb.Dataset(
        Xtr[idx_tr][:, cols],
        ytr[idx_tr],
        weight=w[idx_tr],
        feature_name=[NAMES[c] for c in cols],
        init_score=init_tr,
    )
    dh = lgb.Dataset(
        Xtr[idx_ho][:, cols],
        ytr[idx_ho],
        weight=w[idx_ho],
        reference=ds,
        init_score=init_ho,
    )
    ev = {}
    m = lgb.train(
        p,
        ds,
        rounds,
        valid_sets=[dh],
        valid_names=["ho"],
        callbacks=[lgb.record_evaluation(ev), lgb.log_evaluation(100)],
    )
    ll = ev["ho"]["binary_logloss"]
    log(
        tag,
        "holdout logloss",
        round(ll[-1], 5),
        "best",
        round(min(ll), 5),
        "at",
        int(np.argmin(ll)) + 1,
    )
    imp = sorted(
        zip([NAMES[c] for c in cols], m.feature_importance("gain").round(0)),
        key=lambda x: -x[1],
    )[:12]
    log(tag, "gain", imp)
    return m, ll


mB, llB = fit(CUR, 300, "B")
initB_tr = mB.predict(Xtr[idx_tr][:, CUR], raw_score=True)
initB_ho = mB.predict(Xtr[idx_ho][:, CUR], raw_score=True)
FUT = [
    c for c in range(len(NAMES)) if c not in CUR[:5]
]  # future features + t_to_end (no current f's, so A cannot re-fit them)
mA2, llA2 = fit(
    list(range(len(NAMES))), 600, "A_all_on_B", initB_tr, initB_ho, leaves=31
)
mB.save_model("research_fable/leak3_B.txt")
mA2.save_model("research_fable/leak3_A.txt")
out["holdout_logloss"] = {
    "B": round(float(llB[-1]), 5),
    "A_all_on_B": round(float(llA2[-1]), 5),
}
del Xtr, ytr
# val + test universe
v = load("val")
te_ = load("test")
n_v = len(v["item_id"])
item = np.concatenate([v["item_id"], te_["item_id"]])
tsr = np.concatenate([v["timestamp"], te_["timestamp"]])
F = np.stack([np.concatenate([v[c], te_[c]]) for c in FS], 1)
X = feats(item, tsr, F, int(tsr.max()))
log("val/test feats", X.shape)
adj2 = mA2.predict(X, raw_score=True)
adj = adj2
va, te = Split("val"), Split("test")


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
it__ = to_split(te, te_["feed_id"], te_["item_id"])
adj_v = adj[:n_v][iv_]
adj_t = adj[n_v:][it__]
adj2_v = adj2[:n_v][iv_]
X_v = X[:n_v][iv_]
np.save("research_fable/leak3_adj_val.npy", adj_v.astype(np.float32))
np.save("research_fable/leak3_adj_test.npy", adj_t.astype(np.float32))
np.save("research_fable/leak3_X_val.npy", X_v)
np.save(
    "research_fable/leak3_hasfut_test.npy",
    (
        np.isfinite(X[n_v:][it__][:, 5])
        | (X[n_v:][it__][:, 21] > 0)
        | (X[n_v:][it__][:, 22] > 0)
    ),
)
out["adj_stats"] = {
    "val_mean": round(float(adj_v.mean()), 4),
    "val_std": round(float(adj_v.std()), 4),
    "test_std": round(float(adj_t.std()), 4),
    "val_abs>0.1": round(float((np.abs(adj_v) > 0.1).mean()), 4),
    "test_abs>0.1": round(float((np.abs(adj_t) > 0.1).mean()), 4),
}
log("adj", out["adj_stats"])
# NDCG on val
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
early = ts < np.median(ts)
n_sub = ndcg(s_sub)
lift6 = np.r_[json.load(open("research_claude/f5_leak_g1800.json"))["lift"], 0.0]
bv6 = np.load("research_claude/f5_bucket_val_g1800.npy")
f5c = lift6[bv6]
bE = np.load("research_fable/f5_bucket_ext_val.npy")


def rep(s, tag):
    n = ndcg(s)
    d = n - n_sub
    r = {
        "all": round(float(n.mean()), 6),
        "early": round(float(n[early].mean()), 6),
        "late": round(float(n[~early].mean()), 6),
        "d": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(nf)), 6),
    }
    log(tag, json.dumps(r))
    return r


res = {"sub": rep(s_sub, "sub"), "sub+f5_0.07": rep(s_sub + 0.07 * f5c, "sub+f5 k0.07")}
has_next24 = bv6 >= 0
has_fut = np.isfinite(X_v[:, 5]) | (X_v[:, 21] > 0) | (X_v[:, 22] > 0)
out["cover"] = {
    "next24": round(float(has_next24.mean()), 4),
    "any_future": round(float(has_fut.mean()), 4),
}
a0 = np.where(has_fut, adj_v - adj_v[has_fut].mean(), 0.0)
TR = {
    "raw": a0,
    "clip0.5": np.clip(a0, -0.5, 0.5),
    "clip0.8": np.clip(a0, -0.8, 0.8),
    "tanh0.5": 0.5 * np.tanh(a0 / 0.5),
    "tanh0.3": 0.3 * np.tanh(a0 / 0.3),
}
# extended f5 buckets (candidate k07 config), lifts on all val
G = {
    "<30m": [0, 1, 2],
    "30m-24h": [3, 4, 5, 6, 7, 8],
    "1-2d": [9, 10, 11],
    "2-4d": [12, 13, 14],
}
KG = {"<30m": 0.1, "30m-24h": 0.07, "1-2d": 0.1, "2-4d": 0.1}
base_ctr = y.mean()
ext = np.zeros(len(y))
for g, ks in G.items():
    for b in ks:
        m = bE == b
        if m.sum() > 50:
            ext[m] = KG[g] * (y[m].mean() / base_ctr - 1)
res["sub+ext_k07"] = rep(s_sub + ext, "sub + ext buckets k07 (in-sample)")
for nm, a in TR.items():
    for k in [0.03, 0.05, 0.07, 0.1, 0.15]:
        res[f"{nm}_{k}"] = rep(s_sub + k * a, f"adj {nm} k {k}")
    for k in [0.03, 0.05, 0.07]:
        res[f"f5_0.07+{nm}_{k}"] = rep(
            s_sub + 0.07 * f5c + k * a, f"f5 0.07 + adj {nm} k {k}"
        )
        res[f"ext+{nm}_{k}"] = rep(s_sub + ext + k * a, f"ext k07 + adj {nm} k {k}")
out["adj_by_bucket"] = {
    str(b): [round(float(adj_v[bv6 == b].mean()), 3), round(float(lift6[b]), 3)]
    for b in range(6)
}
out["corr_adj_lift_next24"] = round(
    float(np.corrcoef(adj_v[has_next24], f5c[has_next24])[0, 1]), 3
)
log("by bucket", out["adj_by_bucket"], out["corr_adj_lift_next24"])
# segment view for the best k
kb = max([0.03, 0.05, 0.07, 0.1, 0.15], key=lambda k: res[f"clip0.5_{k}"]["all"])
d = ndcg(s_sub + kb * TR["clip0.5"]) - n_sub
cold = np.load(f"{RUNS}/_cold_val.npy").astype(bool)
cs = np.bincount(fidr, weights=cold, minlength=nf) / va.n_cand
segs = {
    "hist<=20": va.n_hist <= 20,
    "hist21-100": (va.n_hist > 20) & (va.n_hist <= 100),
    "hist>100": va.n_hist > 100,
    "cold<0.2": cs < 0.2,
    "cold0.2-0.5": (cs >= 0.2) & (cs < 0.5),
    "cold>=0.5": cs >= 0.5,
}
out["best_k"] = kb
out["seg_gain"] = {s: round(float(d[m].mean()), 5) for s, m in segs.items()}
log("seg", kb, out["seg_gain"])
out["res"] = res
json.dump(
    out, open("research_fable/leak_train3.json", "w"), indent=1, ensure_ascii=False
)
log("done")
