"""06.11: seed ensemble of the future model. Same construction as leak_train4/5.py (B = current f1-f5 + time to end; A boosted on B, adj = A increment),
argv: WIN (v4 = train windows days 4-8 and 11-13; v5 = days 0-3, 4-8, 11-13), SEED (negatives sample + LightGBM bagging/feature seeds).
The train feature matrix of a window set is built once and cached in research_fable/leak_feat_<WIN>.npz (float32), later seeds load it.
Writes research_fable/leak_seed_<WIN>_s<SEED>.{log,json}, leakS<WIN>s<SEED>_adj_{val,test}.npy, leakS<WIN>s<SEED>_X_val.npy, leakS<WIN>s<SEED>_hasfut_test.npy.
On val: adj alone and averaged with leak3/leak4(/leak5) on top of sub + extended buckets, k grid. CPU 4 threads, read-only outside research_fable."""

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

WIN, SEED = sys.argv[1], int(sys.argv[2])
TAG = f"leakS{WIN}s{SEED}"
AVG = sys.argv[3].split(",") if len(sys.argv) > 3 else ["leak3", "leak4"]
t0 = time.time()
out = {"win": WIN, "seed": SEED}


def log(*a):
    print(*a, round(time.time() - t0), flush=True)


DATA = "work/avito_jupyter_bundle/work/data/competition"
FS = ["f1", "f2", "f3", "f4", "f5"]
D = 86400
DAY0 = 1788642048
WINDOWS = {
    "v4": [(DAY0 + 4 * D, DAY0 + 9 * D), (DAY0 + 11 * D, DAY0 + 15 * D)],
    "v5": [
        (DAY0, DAY0 + 4 * D),
        (DAY0 + 4 * D, DAY0 + 9 * D),
        (DAY0 + 11 * D, DAY0 + 15 * D),
    ],
}[WIN]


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


def load(split, lo=None, hi=None):
    cols = (
        ["feed_id", "timestamp", "item_id"]
        + FS
        + (["target"] if split != "test" else [])
    )
    parts = []
    for f in sorted(glob.glob(f"{DATA}/{split}/impressions/*.parquet")):
        t = pq.read_table(f, columns=cols)
        if lo is not None:
            t = t.filter(
                pc.and_(
                    pc.greater_equal(t["timestamp"], lo), pc.less(t["timestamp"], hi)
                )
            )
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
CUR = [IX[c] for c in FS] + [IX["t_to_end_d"]]


def feats(item, ts, F, t_end):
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
    assert X.shape[1] == len(NAMES), (X.shape, len(NAMES))
    inv = np.empty(n, np.int64)
    inv[o] = ar
    return X[inv]


CACHE = f"research_fable/leak_feat_{WIN}.npz"
if os.path.exists(CACHE):
    z = np.load(CACHE)
    Xall, yall, hold_all, feed_all = z["X"], z["y"], z["hold"], z["feed"]
    log("cache", Xall.shape)
else:
    XS, YS, HS, FD = [], [], [], []
    for lo, hi in WINDOWS:
        tr = load("train", lo, hi)
        n_tr = len(tr["item_id"])
        log(
            "window",
            lo,
            hi,
            "rows",
            n_tr,
            "pos rate",
            round(float(tr["target"].mean()), 5),
        )
        Ftr = np.stack([tr[c] for c in FS], 1)
        X = feats(tr["item_id"], tr["timestamp"], Ftr, int(tr["timestamp"].max()))
        yt = tr["target"].astype(np.float32)
        del Ftr
        # cache positives and a fixed 30% of negatives (seed 1); each seed later draws its 20% out of these 30%
        keep = (yt > 0) | (np.random.default_rng(1).random(n_tr) < 0.3)
        XS.append(X[keep])
        YS.append(yt[keep])
        HS.append((tr["feed_id"] % 10 == 0)[keep])
        FD.append(tr["feed_id"][keep])
        del X, tr, yt, keep
        log("kept", len(XS[-1]))
    Xall, yall, hold_all, feed_all = (
        np.concatenate(XS),
        np.concatenate(YS),
        np.concatenate(HS),
        np.concatenate(FD),
    )
    del XS, YS, HS, FD
    np.savez(CACHE, X=Xall, y=yall, hold=hold_all, feed=feed_all)
    log("cached", Xall.shape)
rng = np.random.default_rng(SEED)
sel = (yall > 0) | (
    rng.random(len(yall)) < 2.0 / 3.0
)  # 20% of all negatives = 2/3 of the cached 30%
Xtr, ytr, hold = Xall[sel], yall[sel], hold_all[sel]
del Xall, yall, hold_all, feed_all
w = np.where(ytr > 0, 1.0, 5.0).astype(np.float32)
idx_tr, idx_ho = np.flatnonzero(~hold), np.flatnonzero(hold)
log("train sample", len(idx_tr), "holdout", len(idx_ho), "pos", int(ytr.sum()))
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
    seed=SEED,
    bagging_seed=SEED,
    feature_fraction_seed=SEED,
    data_random_seed=SEED,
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
    )[:8]
    log(tag, "gain", imp)
    return m, ll


mB, llB = fit(CUR, 300, "B")
initB_tr = mB.predict(Xtr[idx_tr][:, CUR], raw_score=True)
initB_ho = mB.predict(Xtr[idx_ho][:, CUR], raw_score=True)
mA, llA = fit(list(range(len(NAMES))), 800, "A_all_on_B", initB_tr, initB_ho, leaves=63)
mB.save_model(f"research_fable/{TAG}_B.txt")
mA.save_model(f"research_fable/{TAG}_A.txt")
out["holdout_logloss"] = {
    "B": round(float(llB[-1]), 5),
    "A_all_on_B": round(float(llA[-1]), 5),
}
del Xtr, ytr, w, hold
v = load("val")
te_ = load("test")
n_v = len(v["item_id"])
item = np.concatenate([v["item_id"], te_["item_id"]])
tsr = np.concatenate([v["timestamp"], te_["timestamp"]])
F = np.stack([np.concatenate([v[c], te_[c]]) for c in FS], 1)
X = feats(item, tsr, F, int(tsr.max()))
adj = mA.predict(X, raw_score=True)
log("val/test feats", X.shape)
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


iv_, it__ = (
    to_split(va, v["feed_id"], v["item_id"]),
    to_split(te, te_["feed_id"], te_["item_id"]),
)
adj_v, adj_t, X_v, X_t = adj[:n_v][iv_], adj[n_v:][it__], X[:n_v][iv_], X[n_v:][it__]


def hasfut(Xm):
    return (
        np.isfinite(Xm[:, IX["log_gap_next"]])
        | (Xm[:, IX["n_later_1d"]] > 0)
        | (Xm[:, IX["n_later_1_4d"]] > 0)
    )


hf_v, hf_t = hasfut(X_v), hasfut(X_t)
np.save(f"research_fable/{TAG}_adj_val.npy", adj_v.astype(np.float32))
np.save(f"research_fable/{TAG}_adj_test.npy", adj_t.astype(np.float32))
np.save(f"research_fable/{TAG}_X_val.npy", X_v)
np.save(f"research_fable/{TAG}_hasfut_test.npy", hf_t)
out["adj_stats"] = {
    "val_mean": round(float(adj_v.mean()), 4),
    "val_std": round(float(adj_v.std()), 4),
    "test_std": round(float(adj_t.std()), 4),
    "cover_val": round(float(hf_v.mean()), 4),
    "cover_test": round(float(hf_t.mean()), 4),
}
log("adj", out["adj_stats"])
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
bE = np.load("research_fable/f5_bucket_ext_val.npy")
base_ctr = y.mean()
ext = np.zeros(len(y))
G = {
    "<30m": [0, 1, 2],
    "30m-24h": [3, 4, 5, 6, 7, 8],
    "1-2d": [9, 10, 11],
    "2-4d": [12, 13, 14],
}
KG = {"<30m": 0.1, "30m-24h": 0.07, "1-2d": 0.1, "2-4d": 0.1}
for g, ks in G.items():
    for b in ks:
        m = bE == b
        if m.sum() > 50:
            ext[m] = KG[g] * (y[m].mean() / base_ctr - 1)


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


res = {"sub": rep(s_sub, "sub"), "sub+ext": rep(s_sub + ext, "sub + ext k07")}
a0 = np.where(hf_v, adj_v - adj_v[hf_v].mean(), 0.0)


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0)


others = {V: load_adj(V) for V in AVG}
out["corr"] = {
    f"{TAG}_{V}": round(float(np.corrcoef(a0[hf_v], others[V][hf_v])[0, 1]), 3)
    for V in AVG
}
log("corr", out["corr"])
avg_o = sum(others.values()) / len(others)
res["sent_ext_avg_others_0.04"] = rep(
    s_sub + ext + 0.04 * avg_o, f"sent: ext + 0.04 avg({','.join(AVG)})"
)
TR = {"seed": a0, "avg_with_others": (a0 + sum(others.values())) / (1 + len(others))}
for nm, a in TR.items():
    for k in [0.02, 0.03, 0.04, 0.05, 0.06, 0.08]:
        res[f"{nm}_{k}"] = rep(s_sub + k * a, f"adj {nm} k {k}")
        res[f"ext+{nm}_{k}"] = rep(s_sub + ext + k * a, f"ext + adj {nm} k {k}")
out["res"] = res
json.dump(
    out,
    open(f"research_fable/leak_seed_{WIN}_s{SEED}.json", "w"),
    indent=1,
    ensure_ascii=False,
)
log("done")
