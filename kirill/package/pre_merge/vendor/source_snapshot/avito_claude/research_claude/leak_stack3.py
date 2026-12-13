"""Leak stacker: future-looking features over val+test (f1-f5 changes between shows of the same item, item exposure later,
item in other feeds' histories later by event type) + the best blend; LightGBM lambdarank, 2-fold by val time halves.
python leak_stack.py [--sub NAME]  -> research_claude/leak_stack.log, optional test submission."""

import argparse, glob, json, os, sys, time
import numpy as np

os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
sys.path.insert(0, "research_fable/pylib")
import lightgbm as lgb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import blend as B
from train_nn import Split

ap = argparse.ArgumentParser()
ap.add_argument("--sub", default="")
ap.add_argument("--rounds", type=int, default=0)
args = ap.parse_args()
DATA = "work/avito_jupyter_bundle/work/data/competition"
RUNS = (
    "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,ftval_n3ac2_lo_s0:1,ftval_n3ac2_lo_s1:1,"
    "ftval_sslc3_lo_s0:1,ftval_sslc3_lo_s1:1,ftval_s103c4_lo_s0:1,ftval_s103c4_lo_s1:1,ftval_m17c3_lo_s0:2,ftval_m17c3_lo_s1:2"
)
EXTRA = [("ext/codex_v11.parquet", 1.5556)]
runs = [(x.split(":")[0], float(x.split(":")[1])) for x in RUNS.split(",")]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


va, te = Split("val"), Split("test")
FS = ["f1", "f2", "f3", "f4", "f5"]


def raw_f(split, sp):
    t = pa.concat_tables(
        [
            pq.read_table(f, columns=["feed_id", "item_id"] + FS)
            for f in sorted(glob.glob(f"{DATA}/{split}/impressions/*.parquet"))
        ]
    )
    lens = pc.list_value_length(t["item_id"]).to_numpy(zero_copy_only=False)
    fid = np.repeat(t["feed_id"].to_numpy(), lens).astype(np.int64)
    it = t["item_id"].combine_chunks().flatten().to_numpy().astype(np.int64)
    k_raw = fid << 32 | it
    k_sp = np.repeat(np.asarray(sp.a["feed_id"]), sp.n_cand).astype(
        np.int64
    ) << 32 | np.asarray(sp.a["c_item"]).astype(np.int64)
    o = np.argsort(k_raw)
    idx = np.searchsorted(k_raw[o], k_sp)
    assert np.array_equal(k_raw[o][idx], k_sp)
    return np.stack(
        [
            t[c].combine_chunks().flatten().to_numpy().astype(np.float64)[o][idx]
            for c in FS
        ],
        1,
    )


F = np.concatenate([raw_f("val", va), raw_f("test", te)])
n_v = int(va.c_off[-1])
item = np.concatenate([np.asarray(va.a["c_item"]), np.asarray(te.a["c_item"])]).astype(
    np.int64
)
ts = np.concatenate(
    [
        np.repeat(np.asarray(va.a["timestamp"]), va.n_cand),
        np.repeat(np.asarray(te.a["timestamp"]), te.n_cand),
    ]
).astype(np.int64)
log("rows", len(item), "val", n_v)

# shows of the same item, sorted by (item, ts)
key = item << 31 | ts
o = np.argsort(key, kind="stable")
ks = key[o]
Fs = F[o]


def at(k, side):
    return np.searchsorted(ks, k, side)


D = 86400
G = 1800
feats, names = [], []


def add(n, x):
    names.append(n)
    feats.append(np.asarray(x, np.float32))


nxt = at(item << 31 | (ts + G), "left")
nxt_ok = (nxt < len(ks)) & (ks[np.minimum(nxt, len(ks) - 1)] <= (item << 31 | (ts + D)))
lst = at(item << 31 | (ts + D), "right") - 1
lst_ok = lst >= 0
lst_ok &= ks[np.maximum(lst, 0)] >= (item << 31 | (ts + G))
prv = at(item << 31 | (ts - G), "right") - 1
prv_ok = (prv >= 0) & (ks[np.maximum(prv, 0)] >= (item << 31 | np.maximum(ts - D, 0)))
add(
    "n_later_1d", at(item << 31 | (ts + D), "right") - at(item << 31 | (ts + 1), "left")
)
add(
    "n_later_30m_1d",
    at(item << 31 | (ts + D), "right") - at(item << 31 | (ts + G), "left"),
)
add(
    "n_earlier_1d",
    at(item << 31 | (ts - 1), "right") - at(item << 31 | np.maximum(ts - D, 0), "left"),
)
add(
    "n_later_all",
    at(item << 31 | (2**31 - 1), "right") - at(item << 31 | (ts + 1), "left"),
)
add(
    "gap_next_h",
    np.where(
        nxt_ok, ((ks[np.minimum(nxt, len(ks) - 1)] & (2**31 - 1)) - ts) / 3600, -1
    ),
)
for j, f in enumerate(FS):
    cur = F[:, j]
    add(f, cur)
    add(
        f"d_next_{f}",
        np.where(nxt_ok, Fs[np.minimum(nxt, len(ks) - 1), j] - cur, np.nan),
    )
    add(f"d_last_{f}", np.where(lst_ok, Fs[np.maximum(lst, 0), j] - cur, np.nan))
    add(f"d_prev_{f}", np.where(prv_ok, cur - Fs[np.maximum(prv, 0), j], np.nan))
log("show features", len(names))


# item in histories of later / earlier feeds (any user), by event type
def hist(sp):
    return (
        np.asarray(sp.a["h_item"]).astype(np.int64),
        np.repeat(np.asarray(sp.a["timestamp"]), sp.n_hist).astype(np.int64),
        np.asarray(sp.a["h_et"]),
    )


hv, ht = hist(va), hist(te)
h_item = np.concatenate([hv[0], ht[0]])
h_ts = np.concatenate([hv[1], ht[1]])
h_et = np.concatenate([hv[2], ht[2]])
for e in [None] + sorted(set(np.unique(h_et).tolist())):
    m = slice(None) if e is None else h_et == e
    hk = np.sort(h_item[m] << 31 | h_ts[m])
    tag = "all" if e is None else f"et{e}"
    add(
        f"h_later_1d_{tag}",
        np.searchsorted(hk, item << 31 | (ts + D), "right")
        - np.searchsorted(hk, item << 31 | (ts + 1), "left"),
    )
    add(
        f"h_earlier_1d_{tag}",
        np.searchsorted(hk, item << 31 | (ts - 1), "right")
        - np.searchsorted(hk, item << 31 | np.maximum(ts - D, 0), "left"),
    )
log("hist features", len(names))

# blend and own later-feed flags
vs0, _ = B.combine(va, "val", runs, False)
ts0, _ = B.combine(te, "test", runs, False, EXTRA)
fhv, fcv, _ = B.future_flags(va)
fht, fct, _ = B.future_flags(te)
add("blend", np.r_[vs0, ts0])
add("fh", np.r_[fhv, fht])
add("fc", np.r_[fcv, fct])
add("n_cand", np.r_[np.repeat(va.n_cand, va.n_cand), np.repeat(te.n_cand, te.n_cand)])
keep = [
    i
    for i, n in enumerate(names)
    if not (
        n in FS
        or n in ("n_cand", "blend", "fh", "fc")
        or n.startswith("d_prev")
        or "earlier" in n
    )
]
names = [names[i] for i in keep]
feats = [feats[i] for i in keep]
X = np.stack(feats, 1)
Xv, Xt = X[:n_v], X[n_v:]
log("X", X.shape)
cov = {
    n: (
        round(float(np.mean(~np.isnan(Xv[:, i]) & (Xv[:, i] != 0))), 3),
        round(float(np.mean(~np.isnan(Xt[:, i]) & (Xt[:, i] != 0))), 3),
    )
    for i, n in enumerate(names)
}
log("nonzero share val/test", json.dumps(cov))

y = np.asarray(va.a["c_y"]).astype(np.float64)
fts = np.asarray(va.a["timestamp"])
early = fts < np.median(fts)
row_early = np.repeat(early, va.n_cand)
base = vs0 + 10.0 * fhv - 0.5 * fcv
m0, _ = B.evaluate(va, base)
log("base blend", m0["val_all"], m0["val_early"], m0["val_late"])
params = dict(
    objective="lambdarank",
    metric="ndcg",
    eval_at=[10],
    learning_rate=0.02,
    num_leaves=7,
    min_data_in_leaf=2000,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=10.0,
    num_threads=6,
    verbose=-1,
    seed=0,
    lambdarank_truncation_level=30,
)
ROUNDS = [25, 50, 100, 200, 400]


def fit(tr_f, rows, init_k, r):
    ds = lgb.Dataset(
        Xv[rows],
        y[rows],
        group=va.n_cand[tr_f],
        init_score=base[rows] * init_k if init_k else None,
        feature_name=names,
    )
    return lgb.train(params, ds, num_boost_round=r)


res = {}
for init_k in [10.0, 20.0, 40.0]:
    pred = {r: np.zeros(n_v) for r in ROUNDS}
    for fold in [True, False]:
        tr_f = early == fold
        rows = row_early == fold
        mdl = fit(tr_f, rows, init_k, max(ROUNDS))
        for r in ROUNDS:
            pred[r][~rows] = mdl.predict(Xv[~rows], num_iteration=r) + (
                base[~rows] * init_k if init_k else 0
            )
        if fold:
            imp = sorted(zip(mdl.feature_importance("gain"), names), reverse=True)[:20]
            log("top gain", [(n, round(g)) for g, n in imp])
    for r in ROUNDS:
        s = pred[r] + 10.0 * fhv - 0.5 * fcv
        m, _ = B.evaluate(va, s)
        res[f"init{init_k}_r{r}"] = (m["val_all"], m["val_early"], m["val_late"])
        log(
            f"init {init_k} rounds {r}: oof {m['val_all']:.6f} early {m['val_early']:.6f} late {m['val_late']:.6f}"
        )
pb = dict(
    objective="binary",
    learning_rate=0.03,
    num_leaves=15,
    min_data_in_leaf=1000,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=10.0,
    num_threads=6,
    verbose=-1,
    seed=0,
)
for r in [100, 300, 600]:
    p = np.zeros(n_v)
    for fold in [True, False]:
        rows = row_early == fold
        mb = lgb.train(
            pb, lgb.Dataset(Xv[rows], y[rows], feature_name=names), num_boost_round=r
        )
        p[~rows] = mb.predict(Xv[~rows], raw_score=True)
    p = p - np.median(p)
    for k in [0.01, 0.02, 0.05, 0.1, 0.2]:
        m, _ = B.evaluate(va, base + k * p)
        res[f"bin_r{r}_k{k}"] = (m["val_all"], m["val_early"], m["val_late"])
        log(
            f"binary rounds {r} k {k}: oof {m['val_all']:.6f} early {m['val_early']:.6f} late {m['val_late']:.6f}"
        )
json.dump(
    {"names": names, "res": res},
    open("research_claude/leak_stack3.json", "w"),
    indent=1,
)
if False and args.sub:
    best = max(res, key=lambda k: res[k][0])
    init_k = float(best.split("_")[0][4:])
    r = args.rounds or int(best.split("_r")[1])
    mdl = fit(np.ones(len(va), bool), np.ones(n_v, bool), init_k, r)
    fht_, fct_ = fht.astype(float), fct.astype(float)
    tbase = ts0 + 10.0 * fht_ - 0.5 * fct_
    st = mdl.predict(Xt) + (tbase * init_k if init_k else 0) + 10.0 * fht_ - 0.5 * fct_
    st = B.int_ranks(te, st)
    fid = np.repeat(np.asarray(te.a["feed_id"]), te.n_cand)
    t = pa.table(
        {
            "feed_id": pa.array(fid, pa.int32()),
            "item_id": pa.array(np.asarray(te.a["c_item"]), pa.int32()),
            "score": pa.array(st.astype(np.float32), pa.float32()),
        }
    )
    sample = pq.read_table(
        f"{DATA}/sample_submission.parquet", columns=["feed_id", "item_id"]
    )
    k1 = np.sort(fid.astype(np.int64) << 32 | np.asarray(te.a["c_item"], np.int64))
    k2 = np.sort(
        sample["feed_id"].to_numpy().astype(np.int64) << 32
        | sample["item_id"].to_numpy().astype(np.int64)
    )
    assert np.array_equal(k1, k2) and np.isfinite(st).all()
    path = f"{B.SUB}/{args.sub}.parquet"
    assert not os.path.exists(path)
    pq.write_table(t, path, compression="zstd")
    json.dump(
        {
            "best": best,
            "rounds": r,
            "init_k": init_k,
            "val": res[best],
            "runs": runs,
            "extra": EXTRA,
        },
        open(f"{B.SUB}/{args.sub}.json", "w"),
        indent=1,
    )
    log("WROTE", path, best, r)
log("DONE")
