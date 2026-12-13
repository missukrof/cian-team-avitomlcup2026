# f5 "future" correction: learned on thinned TRAIN worlds (test-like feed density, consecutive days) as a boosted residual on top of the base score; applied to a submission.
# usage: python f5corr.py <base_sub_name> <out_name> [scale=1.0]
import sys, os, json, time

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, pandas as pd, polars as pl, lightgbm as lgb, warnings

warnings.filterwarnings("ignore")
W = "work/fresh_1113"
D = W + "/data"
base_sub = sys.argv[1]
out = sys.argv[2]
SC = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
t0 = time.time()
NWORLD = int(os.environ.get("NWORLD", "4"))


def ndcg(score, y, fidx, per_feed=False):
    order = np.lexsort((y, -score, fidx))
    ys = y[order]
    f = fidx[order]
    start = np.r_[0, np.flatnonzero(np.diff(f)) + 1]
    cnt = np.diff(np.r_[start, len(f)])
    rank = np.arange(len(f)) - np.repeat(start, cnt)
    disc = 1 / np.log2(rank + 2)
    uf, inv = np.unique(f, return_inverse=True)
    nf = len(uf)
    dcg = np.bincount(inv, weights=ys * disc, minlength=nf)
    npos = np.bincount(inv, weights=ys, minlength=nf).astype(int)
    cd = np.r_[0, np.cumsum(1 / np.log2(np.arange(1, 400) + 1))]
    nd = np.where(npos > 0, dcg / np.maximum(cd[npos], 1e-9), 1.0)
    return nd if per_feed else nd.mean()


def fz(x, f):
    s = pd.Series(np.asarray(x, dtype=np.float64))
    g = s.groupby(f)
    return ((s - g.transform("mean")) / (g.transform("std") + 1e-9)).to_numpy()


def world_feats(item, ts, f5):
    o = pl.DataFrame(
        {"item": item, "ts": ts, "f5": f5, "row": np.arange(len(item))}
    ).sort(["item", "ts"])
    g = o.group_by(["item", "ts"], maintain_order=True).agg(
        pl.col("f5").first(), pl.len().alias("k")
    )
    g = g.with_columns(
        [pl.col(c).shift(-1).over("item").alias("n_" + c) for c in ["ts", "f5"]]
        + [pl.col(c).shift(1).over("item").alias("p_" + c) for c in ["ts", "f5"]]
        + [pl.col(c).shift(-2).over("item").alias("n2_" + c) for c in ["ts", "f5"]]
        + [
            pl.col("k").cum_sum().over("item").alias("cum_k"),
            pl.col("k").sum().over("item").alias("tot_k"),
            pl.col("f5").reverse().cum_max().reverse().over("item").alias("fmax_from"),
            pl.col("f5").reverse().cum_min().reverse().over("item").alias("fmin_from"),
            pl.col("ts").max().over("item").alias("ts_last"),
        ]
    )
    g = g.with_columns(
        (pl.col("f5") != pl.col("p_f5"))
        .fill_null(True)
        .cum_sum()
        .over("item")
        .alias("run")
    )
    runs = g.group_by(["item", "run"], maintain_order=True).agg(
        pl.col("ts").min().alias("r_ts0"),
        pl.col("ts").max().alias("r_ts1"),
        pl.col("f5").first().alias("r_f5"),
    )
    runs = runs.with_columns(
        pl.col("r_f5").shift(-1).over("item").alias("nr_f5"),
        pl.col("r_ts0").shift(-1).over("item").alias("nr_ts0"),
        pl.col("r_f5").shift(-2).over("item").alias("nr2_f5"),
        pl.col("r_ts0").shift(-2).over("item").alias("nr2_ts0"),
        pl.col("r_f5").shift(1).over("item").alias("pr_f5"),
    )
    g = g.join(runs, on=["item", "run"], how="left")
    feat = g.select(
        [
            "item",
            "ts",
            (pl.col("n_f5") - pl.col("f5")).alias("d_next"),
            (pl.col("n_ts") - pl.col("ts")).alias("dt_next"),
            (pl.col("f5") - pl.col("p_f5")).alias("d_prev"),
            (pl.col("ts") - pl.col("p_ts")).alias("dt_prev"),
            (pl.col("n2_f5") - pl.col("f5")).alias("d_next2"),
            (pl.col("fmax_from") - pl.col("f5")).alias("d_fmax"),
            (pl.col("fmin_from") - pl.col("f5")).alias("d_fmin"),
            (pl.col("tot_k") - pl.col("cum_k")).alias("n_after"),
            (pl.col("cum_k") - pl.col("k")).alias("n_before"),
            pl.col("k").alias("n_same_ts"),
            (pl.col("ts_last") - pl.col("ts")).alias("span_after"),
            (pl.col("nr_f5") - pl.col("f5")).alias("d_nextrun"),
            (pl.col("nr_ts0") - pl.col("ts")).alias("dt_nextrun"),
            (pl.col("nr2_f5") - pl.col("f5")).alias("d_nextrun2"),
            (pl.col("nr2_ts0") - pl.col("ts")).alias("dt_nextrun2"),
            (pl.col("f5") - pl.col("pr_f5")).alias("d_prevrun"),
            (pl.col("ts") - pl.col("r_ts0")).alias("run_age"),
            (pl.col("r_ts1") - pl.col("ts")).alias("run_left"),
            ((pl.col("nr_f5") - pl.col("f5")) / (pl.col("f5") + 0.02)).alias(
                "rel_nextrun"
            ),
        ]
    )
    nm = [c for c in feat.columns if c not in ("item", "ts")]
    return (
        o.select(["item", "ts", "row"])
        .join(feat, on=["item", "ts"], how="left")
        .sort("row")
        .select(nm)
        .to_numpy()
        .astype(np.float32)
    )


names = json.load(open(f"{D}/feat/val_v1_names.json"))
cf5, cf4, cM = names.index("f5"), names.index("f4"), names.index("M")


def ctx(f5, f4, M, z, ts):
    return np.column_stack(
        [f5, f4, np.log(M), z, ((ts + 10800) % 86400) / 3600.0]
    ).astype(np.float32)


# ---- train worlds
Ktr = np.load(f"{D}/feat/tr400_v1_K.npy")
Xtr = np.load(f"{D}/feat/tr400_v1_X.npy", mmap_mode="r")
tsT = np.load(f"{D}/train/ts.npy")
Pn = np.load(f"{D}/feat/tr400_nn_full_c.npy").astype(np.float64)
zb_all = fz(Pn[:, 0] + 0.25 * Pn[:, 1], Ktr[:, 0])
uf = np.unique(Ktr[:, 0])
perm = np.random.default_rng(7).permutation(uf)
XS = []
YS = []
FS = []
ZS = []
WS = []
for wi in range(NWORLD):
    rows = np.flatnonzero(np.isin(Ktr[:, 0], perm[wi * 100000 : (wi + 1) * 100000]))
    f5 = np.asarray(Xtr[rows, cf5])
    ts = tsT[Ktr[rows, 0]]
    F = world_feats(Ktr[rows, 1], ts, f5)
    XS.append(
        np.concatenate(
            [
                F,
                ctx(
                    f5,
                    np.asarray(Xtr[rows, cf4]),
                    np.asarray(Xtr[rows, cM]),
                    zb_all[rows],
                    ts,
                ),
            ],
            1,
        )
    )
    YS.append(Ktr[rows, 2].astype(np.float32))
    FS.append(Ktr[rows, 0])
    ZS.append(zb_all[rows])
    WS.append(np.full(len(rows), wi))
    print("world", wi, len(rows), round(time.time() - t0), flush=True)
X = np.concatenate(XS)
y = np.concatenate(YS)
f = np.concatenate(FS)
z = np.concatenate(ZS)
w = np.concatenate(WS)
del XS
P = dict(
    objective="lambdarank",
    learning_rate=0.05,
    num_leaves=31,
    min_data_in_leaf=300,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=10,
    num_threads=int(os.environ.get("THREADS", "10")),
    verbose=-1,
    lambdarank_truncation_level=300,
    max_bin=127,
)
R = int(os.environ.get("ROUNDS", "300"))


def fit(mask):
    return lgb.train(
        P,
        lgb.Dataset(
            X[mask],
            y[mask],
            group=np.unique(f[mask], return_counts=True)[1],
            init_score=SC * z[mask],
        ),
        R,
    )


ho = w == NWORLD - 1
m0 = fit(~ho)
corr = m0.predict(X[ho])
nb = ndcg(z[ho], y[ho].astype(np.float64), f[ho], per_feed=True)
for lam in [0.5, 1.0, 1.5]:
    na = ndcg(SC * z[ho] + lam * corr, y[ho].astype(np.float64), f[ho], per_feed=True)
    print(
        f"train-world holdout: base NN {nb.mean():.4f} -> +{lam}*corr {na.mean():.4f}  delta {(na - nb).mean():+.4f} ± {(na - nb).std() / np.sqrt(len(nb)):.4f}",
        flush=True,
    )
imp = m0.feature_importance("gain")
print(
    "top gain feats idx:",
    np.argsort(-imp)[:8].tolist(),
    round(time.time() - t0),
    flush=True,
)
mf = fit(np.ones(len(y), bool))
mf.save_model(f"{D}/f5corr_model.txt")


# ---- apply to val (val-only world) and test (test-only world)
def apply(split, basez):
    K = np.load(f"{D}/feat/{split}_v1_K.npy")
    Xs = np.load(f"{D}/feat/{split}_v1_X.npy", mmap_mode="r")
    ts = np.load(f"{D}/{split}/ts.npy")[K[:, 0]]
    f5 = np.asarray(Xs[:, cf5])
    F = world_feats(K[:, 1], ts, f5)
    Xa = np.concatenate(
        [F, ctx(f5, np.asarray(Xs[:, cf4]), np.asarray(Xs[:, cM]), basez, ts)], 1
    )
    return mf.predict(Xa), K, (~np.isnan(F[:, 0])).mean()


sv = np.load(f"work/fresh2_1117/subs/{base_sub}_val.npy")
Kv = np.load(f"{D}/feat/val_v1_K.npy")
zv = fz(sv, Kv[:, 0])
cv, _, cov = apply("val", zv)
yv = Kv[:, 2].astype(np.float64)
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")
nbv = ndcg(zv, yv, Kv[:, 0], per_feed=True)
for lam in [0.5, 1.0]:
    nav = ndcg(SC * zv + lam * cv, yv, Kv[:, 0], per_feed=True)
    print(
        f"val (2 gapped days, coverage {cov:.3f}): base {nbv.mean():.4f} clean {nbv[clean].mean():.4f} -> +{lam}*corr all {nav.mean():.4f} clean {nav[clean].mean():.4f}",
        flush=True,
    )
st = np.load(f"work/fresh2_1117/subs/{base_sub}_test.npy")
Kt = np.load(f"{D}/feat/test_v1_K.npy")
zt = fz(st, Kt[:, 0])
ct, _, covt = apply("test", zt)
print(
    "test next-obs coverage",
    round(float(covt), 3),
    "corr std",
    float(ct.std()),
    flush=True,
)
LAM = float(os.environ.get("LAM", "1.0"))
fin = SC * zt + LAM * ct
fid = np.load(f"{D}/test/feed_id.npy")
sub = pl.DataFrame(
    {
        "feed_id": fid[Kt[:, 0]].astype(np.int32),
        "item_id": Kt[:, 1].astype(np.int32),
        "score": fin.astype(np.float32),
    }
)
ss = pl.read_parquet(
    "work/avito_jupyter_bundle/work/data/competition/sample_submission.parquet"
)
chk = ss.select(["feed_id", "item_id"]).join(sub, on=["feed_id", "item_id"], how="left")
assert chk["score"].null_count() == 0 and np.isfinite(fin).all()
chk.write_parquet(f"work/fresh2_1117/subs/{out}.parquet", compression="zstd")
np.save(f"work/fresh2_1117/subs/{out}_test.npy", fin)
np.save(f"work/fresh2_1117/subs/{out}_val.npy", SC * zv + LAM * cv)
print("written", out, round(time.time() - t0), flush=True)
