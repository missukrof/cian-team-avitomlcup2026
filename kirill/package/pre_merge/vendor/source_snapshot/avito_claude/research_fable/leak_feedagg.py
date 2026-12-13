"""06.11 late: future model with feed-level context. As leak_seed.py (v4 windows, cache research_fable/leak_feat_v4.npz: positives + 30% negatives),
plus per-feed aggregates computed over the cached NEGATIVES of the feed (unbiased for the feed's candidate population): share of covered candidates,
mean and max of dn_f5 (first next show), mean n_later_1d, feed size in the cache; and the row's deviations from the feed means.
For val/test the aggregates are computed over all candidates of the feed (labels unknown; positives are 1.6% of rows).
Writes research_fable/leak_feedagg.{log,json}, leakFA_adj_{val,test}.npy, leakFA_X_val.npy (30 base columns only), leakFA_hasfut_test.npy. CPU 4 threads."""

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

TAG = "leakFA2"
SEED = 1
t0 = time.time()
out = {}


def log(*a):
    print(*a, round(time.time() - t0), flush=True)


DATA = "work/avito_jupyter_bundle/work/data/competition"
FS = ["f1", "f2", "f3", "f4", "f5"]
D = 86400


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
AGG = [
    "fa_cover",
    "fa_dn_f5_mean",
    "fa_dn_f5_max",
    "fa_n_later_1d_mean",
    "fa_dev_dn_f5",
    "fa_dev_n_later_1d",
    "fa_dev_f5",
]  # v2: without fa_size (train: 30% negatives of the feed, val/test: all rows - a 3x shift; v1 log leak_feedagg_v1.log)
ALL = NAMES + AGG
IX = {n: i for i, n in enumerate(ALL)}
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
    inv = np.empty(n, np.int64)
    inv[o] = ar
    return X[inv]


def feed_aggs(X, feed, mask):
    """Aggregates per feed over rows with mask (train: cached negatives; val/test: all rows), broadcast to all rows of the feed, plus deviations."""
    u, inv = np.unique(feed, return_inverse=True)
    nfe = len(u)
    m = mask.astype(np.float64)
    cnt = np.bincount(inv, weights=m, minlength=nfe)
    cnt1 = np.maximum(cnt, 1)
    hf = (
        np.isfinite(X[:, IX["log_gap_next"]])
        | (X[:, IX["n_later_1d"]] > 0)
        | (X[:, IX["n_later_1_4d"]] > 0)
    ).astype(np.float64)
    dn5 = X[:, IX["dn_f5"]].astype(np.float64)
    dn5f = np.where(np.isfinite(dn5), dn5, 0.0)
    dn5ok = np.isfinite(dn5).astype(np.float64) * m
    cover = np.bincount(inv, weights=hf * m, minlength=nfe) / cnt1
    dn5_mean = np.bincount(inv, weights=dn5f * m, minlength=nfe) / np.maximum(
        np.bincount(inv, weights=dn5ok, minlength=nfe), 1
    )
    dn5_max = np.full(nfe, -np.inf)
    np.maximum.at(dn5_max, inv[(dn5ok > 0)], dn5f[(dn5ok > 0)])
    dn5_max = np.where(np.isfinite(dn5_max), dn5_max, np.nan)
    nl = X[:, IX["n_later_1d"]].astype(np.float64)
    nl_mean = np.bincount(inv, weights=nl * m, minlength=nfe) / cnt1
    f5 = X[:, IX["f5"]].astype(np.float64)
    f5_mean = np.bincount(inv, weights=f5 * m, minlength=nfe) / cnt1
    A = np.column_stack(
        [
            cover[inv],
            dn5_mean[inv],
            dn5_max[inv],
            nl_mean[inv],
            cnt[inv],
            dn5 - dn5_mean[inv],
            nl - nl_mean[inv],
            f5 - f5_mean[inv],
        ]
    ).astype(np.float32)
    return np.delete(A, 4, axis=1)


z = np.load("research_fable/leak_feat_v4.npz")
Xall, yall, hold_all, feed_all = z["X"], z["y"], z["hold"], z["feed"]
log("cache", Xall.shape)
A_tr = feed_aggs(Xall, feed_all, yall <= 0)
log(
    "train aggs",
    A_tr.shape,
    "nan share dn5_max",
    round(float(np.isnan(A_tr[:, 2]).mean()), 3),
)
rng = np.random.default_rng(SEED)
sel = (yall > 0) | (rng.random(len(yall)) < 2.0 / 3.0)
Xtr, ytr, hold = np.concatenate([Xall, A_tr], 1)[sel], yall[sel], hold_all[sel]
del Xall, A_tr, yall, hold_all, feed_all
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


def fit(cols, rounds, tag, init_tr=None, init_ho=None):
    ds = lgb.Dataset(
        Xtr[idx_tr][:, cols],
        ytr[idx_tr],
        weight=w[idx_tr],
        feature_name=[ALL[c] for c in cols],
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
        P,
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
        zip([ALL[c] for c in cols], m.feature_importance("gain").round(0)),
        key=lambda x: -x[1],
    )[:12]
    log(tag, "gain", imp)
    return m, ll


mB, llB = fit(CUR, 300, "B")
initB_tr = mB.predict(Xtr[idx_tr][:, CUR], raw_score=True)
initB_ho = mB.predict(Xtr[idx_ho][:, CUR], raw_score=True)
mA, llA = fit(list(range(len(ALL))), 800, "A_feedagg_on_B", initB_tr, initB_ho)
mA.save_model(f"research_fable/{TAG}_A.txt")
mB.save_model(f"research_fable/{TAG}_B.txt")
out["holdout_logloss"] = {
    "B": round(float(llB[-1]), 5),
    "A_feedagg_on_B": round(float(llA[-1]), 5),
}
del Xtr, ytr, w, hold
v = load("val")
te_ = load("test")
n_v = len(v["item_id"])
item = np.concatenate([v["item_id"], te_["item_id"]])
tsr = np.concatenate([v["timestamp"], te_["timestamp"]])
F = np.stack([np.concatenate([v[c], te_[c]]) for c in FS], 1)
feed = np.concatenate([v["feed_id"], te_["feed_id"] + 10**9])
X = feats(item, tsr, F, int(tsr.max()))
A = feed_aggs(X, feed, np.ones(len(X), bool))
adj = mA.predict(np.concatenate([X, A], 1), raw_score=True)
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


denom = np.maximum(va.n_cand - 1, 1)[fidr].astype(np.float64)


def rank_z(s):
    o = np.lexsort((pos_in, s, fidr))
    r = np.empty(len(s))
    r[o] = np.arange(len(s)) - va.c_off[fidr[o]]
    r = r / denom
    mu = np.bincount(fidr, weights=s, minlength=nf) / va.n_cand
    sd = (
        np.sqrt(
            np.maximum(
                np.bincount(fidr, weights=s * s, minlength=nf) / va.n_cand - mu * mu, 0
            )
        )
        + 1e-9
    )
    return r, (s - mu[fidr]) / sd[fidr]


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
R, Z = 0.0, 0.0
for k, w_ in W.items():
    for i in (0, 1):
        r, zz = rank_z(
            np.load(f"{RUNS}/ftval_{k}_s{i}/val_scores.npy").astype(np.float64)
        )
        R = R + w_ * r
        Z = Z + w_ * zz
R, Z = R / (2 * sum(W.values())), Z / (2 * sum(W.values()))
early = ts < np.median(ts)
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


def rep(s, tag, base_n):
    n = ndcg(s)
    d = n - base_n
    r = {
        "all": round(float(n.mean()), 6),
        "early": round(float(n[early].mean()), 6),
        "late": round(float(n[~early].mean()), 6),
        "d": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(nf)), 6),
    }
    log(tag, json.dumps(r))
    return r


a0 = np.where(hf_v, adj_v - adj_v[hf_v].mean(), 0.0)


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0)


a3, a4 = load_adj("leak3"), load_adj("leak4")
a34 = 0.5 * (a3 + a4)
out["corr_v4"] = round(float(np.corrcoef(a0[hf_v], a4[hf_v])[0, 1]), 3)
log("corr with v4", out["corr_v4"])
res = {}
for eps_nm, base in [
    ("eps1e-7", R + 1e-7 * Z + corr),
    ("eps0.05", R + 0.05 * Z + corr),
]:
    n_ref = ndcg(base + ext + (0.04 if eps_nm == "eps1e-7" else 0.05) * a34)
    res[f"{eps_nm}_ref"] = rep(
        base + ext + (0.04 if eps_nm == "eps1e-7" else 0.05) * a34,
        f"{eps_nm} ref (avg34)",
        n_ref,
    )
    for k in [0.03, 0.04, 0.05, 0.06]:
        res[f"{eps_nm}_fa_k{k}"] = rep(
            base + ext + k * a0, f"{eps_nm} ext + feedagg k {k}", n_ref
        )
        res[f"{eps_nm}_avg34fa_k{k}"] = rep(
            base + ext + k * (a3 + a4 + a0) / 3,
            f"{eps_nm} ext + avg(v3,v4,FA) k {k}",
            n_ref,
        )
out["res"] = res
json.dump(
    out, open("research_fable/leak_feedagg2.json", "w"), indent=1, ensure_ascii=False
)
log("done")
