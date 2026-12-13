# Build a submission candidate: GBDT(val-trained, all table features) + NN(train) blend + future-feed override.
# usage: python assemble.py <nn_run_dir_name> <out_name> [w_nn=0.5] [lam=0.25]
import sys, os, json, time

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, pandas as pd, polars as pl, lightgbm as lgb, warnings

warnings.filterwarnings("ignore")
W = "work/fresh_1113"
D = W + "/data"
run = sys.argv[1]
out = sys.argv[2]
WNN = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
LAM = float(sys.argv[4]) if len(sys.argv) > 4 else 0.25
t0 = time.time()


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


def feats(split):
    parts = [
        np.load(f"{D}/feat/{split}_v1_X.npy"),
        np.load(f"{D}/feat/{split}_covis.npy"),
        np.load(f"{D}/feat/{split}_prev.npy"),
        np.load(f"{D}/feat/{split}_istat.npy"),
        np.load(f"{D}/feat/{split}_cf.npy")[:, :16],
        np.load(f"{D}/feat/{split}_svd64.npy"),
    ]
    if (
        os.path.exists(f"{D}/feat/{split}_f5dyn.npy")
        and os.environ.get("F5DYN", "1") == "1"
    ):
        parts.append(np.load(f"{D}/feat/{split}_f5dyn.npy"))
    return np.concatenate(parts, 1)


Xv = feats("val")
Xt = feats("test")
Kv = np.load(f"{D}/feat/val_v1_K.npy")
Kt = np.load(f"{D}/feat/test_v1_K.npy")
yv = Kv[:, 2].astype(np.float64)
fv = Kv[:, 0]
ft = Kt[:, 0]
print("features", Xv.shape, Xt.shape, flush=True)
P = dict(
    objective="lambdarank",
    learning_rate=0.05,
    num_leaves=63,
    min_data_in_leaf=100,
    feature_fraction=0.7,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=10,
    num_threads=10,
    verbose=-1,
    lambdarank_truncation_level=300,
    max_bin=127,
)
uf = np.unique(fv)
r = np.random.default_rng(0)
fo_ = dict(zip(uf, r.integers(0, 5, len(uf))))
fo = np.array([fo_[f] for f in fv])
oof = np.zeros(len(yv))
for k in range(5):
    tr_ = fo != k
    m = lgb.train(
        P,
        lgb.Dataset(Xv[tr_], yv[tr_], group=np.unique(fv[tr_], return_counts=True)[1]),
        300,
    )
    oof[fo == k] = m.predict(Xv[fo == k])
print("GBDT OOF val", round(ndcg(oof, yv, fv), 4), round(time.time() - t0), flush=True)
gt = np.zeros(len(ft))
for sd in range(3):
    gt += (
        lgb.train(
            dict(P, seed=sd),
            lgb.Dataset(Xv, yv, group=np.unique(fv, return_counts=True)[1]),
            300,
        ).predict(Xt)
        / 3
    )
# NN
tag = "last" if os.path.exists(f"{W}/runs/{run}/val_pred_last.npy") else "best"
Pv = np.load(f"{W}/runs/{run}/val_pred_{tag}.npy").astype(np.float64)
Pt = np.load(f"{W}/runs/{run}/test_pred_{tag}.npy").astype(np.float64)
nv = Pv[:, 0] + LAM * Pv[:, 1]
nt = Pt[:, 0] + LAM * Pt[:, 1]
print("NN val", tag, round(ndcg(nv, yv, fv), 4), flush=True)
bv = WNN * fz(nv, fv) + (1 - WNN) * fz(oof, fv)
bt = WNN * fz(nt, ft) + (1 - WNN) * fz(gt, ft)
for w in [0.3, 0.4, 0.5, 0.6, 0.7]:
    print(
        "  blend w_nn",
        w,
        round(ndcg(w * fz(nv, fv) + (1 - w) * fz(oof, fv), yv, fv), 4),
        flush=True,
    )
print("blend val", round(ndcg(bv, yv, fv), 4), flush=True)
# future-feed override: model trained on train pairs (v1 + leak features)
Ktr = np.load(f"{D}/feat/tr400_v1_K.npy")
Ltr = np.load(f"{D}/leak/train_X.npy")
rows = np.flatnonzero(Ltr[:, 0] > 0)
XA = np.concatenate(
    [np.load(f"{D}/feat/tr400_v1_X.npy", mmap_mode="r")[rows], Ltr[rows]], 1
)
yA = Ktr[rows, 2].astype(np.float32)
fA = Ktr[rows, 0]
ml = lgb.train(
    dict(P, min_data_in_leaf=50, lambda_l2=5),
    lgb.Dataset(XA, yA, group=np.unique(fA, return_counts=True)[1]),
    300,
)


def override(base, split, K):
    L = np.load(f"{D}/leak/{split}_X.npy")
    m = L[:, 0] > 0
    s = base.copy()
    if m.any():
        pr = ml.predict(
            np.concatenate([np.load(f"{D}/feat/{split}_v1_X.npy")[m], L[m]], 1)
        )
        s[m] = fz(pr, K[m, 0]) * 1.0 + 0.1 * base[m]
    return s, m


sv, mv = override(bv, "val", Kv)
st, mt = override(bt, "test", Kt)
print(
    "val with future override",
    round(ndcg(sv, yv, fv), 4),
    "| feeds overridden val",
    len(np.unique(fv[mv])),
    "test",
    len(np.unique(ft[mt])),
    flush=True,
)
fid = np.load(f"{D}/test/feed_id.npy")
os.makedirs(f"{W}/subs", exist_ok=True)
sub = pl.DataFrame(
    {
        "feed_id": fid[Kt[:, 0]].astype(np.int32),
        "item_id": Kt[:, 1].astype(np.int32),
        "score": st.astype(np.float32),
    }
)
ss = pl.read_parquet(
    "work/avito_jupyter_bundle/work/data/competition/sample_submission.parquet"
)
chk = ss.select(["feed_id", "item_id"]).join(sub, on=["feed_id", "item_id"], how="left")
assert (
    len(sub) == len(ss)
    and chk["score"].null_count() == 0
    and sub.select(pl.struct(["feed_id", "item_id"]).n_unique()).item() == len(sub)
    and np.isfinite(st).all()
)
chk.write_parquet(f"{W}/subs/{out}.parquet", compression="zstd")
np.save(f"{W}/subs/{out}_val.npy", sv)
print(
    json.dumps(
        {
            "out": out,
            "val_gbdt": round(ndcg(oof, yv, fv), 4),
            "val_nn": round(ndcg(nv, yv, fv), 4),
            "val_blend": round(ndcg(bv, yv, fv), 4),
            "val_final": round(ndcg(sv, yv, fv), 4),
            "rows": len(sub),
        }
    ),
    flush=True,
)
