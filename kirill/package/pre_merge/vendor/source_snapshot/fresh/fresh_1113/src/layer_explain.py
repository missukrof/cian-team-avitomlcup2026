# What explains Kirill's pure layers (external = s42 - s42_nocorr, future = rh - noleak) in terms of my features?
import sys, os, json

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, pandas as pd, polars as pl, lightgbm as lgb

W = "work/fresh_1113"
D = W + "/data"
R = W + "/subs_ref/"
T = int(os.environ.get("THREADS", "5"))
K = np.load(f"{D}/feat/test_v1_K.npy")
ft = K[:, 0]
fid = np.load(f"{D}/test/feed_id.npy")
me = pl.DataFrame(
    {"feed_id": fid[ft].astype(np.int32), "item_id": K[:, 1].astype(np.int32)}
)


def load(p):
    return me.join(
        pl.read_parquet(p).select(
            pl.col("feed_id").cast(pl.Int32),
            pl.col("item_id").cast(pl.Int32),
            pl.col("score").cast(pl.Float64),
        ),
        on=["feed_id", "item_id"],
        how="left",
    )["score"].to_numpy()


start = np.r_[0, np.flatnonzero(np.diff(ft)) + 1]
cnt = np.diff(np.r_[start, len(ft)])
inv = np.repeat(np.arange(len(start)), cnt)


def z(x):
    mu = np.add.reduceat(x, start) / cnt
    d = x - mu[inv]
    sd = np.sqrt(np.add.reduceat(d * d, start) / cnt)
    return d / (sd[inv] + 1e-12)


znl = z(load(R + "noleak_3877.parquet"))
dfu = z(load(R + "rh_3900.parquet")) - znl
zsn = z(load(R + "s42nocorr_3911.parquet"))
dex = z(load(R + "s42_3935.parquet")) - zsn
np.save(f"{D}/feat/test_layer_ext.npy", dex.astype(np.float32))
np.save(f"{D}/feat/test_layer_fut.npy", dfu.astype(np.float32))
fn = json.load(open(f"{D}/feat/f5dyn_names.json"))
F = np.load(f"{D}/feat/test_f5dyn.npy").astype(np.float32)
Fw = np.load(f"{D}/feat/test_f5w.npy").astype(np.float32)
V = np.load(f"{D}/feat/test_v1_X.npy", mmap_mode="r")
vn = json.load(open(f"{D}/feat/test_v1_names.json"))
L = np.load(f"{D}/leak/test_X.npy").astype(np.float32)
hasf = np.load(f"{D}/leak/test_hasf.npy")[ft]
print(
    "shapes",
    F.shape,
    Fw.shape,
    L.shape,
    "future feeds rows",
    hasf.mean().round(4),
    flush=True,
)
i = fn.index("d_nextrun")
x = F[:, i]
fin = np.isfinite(x)
for nm, d in [("external", dex), ("future", dfu)]:
    print(
        f"{nm}: std {d.std():.4f} | rows with next-run obs {fin.mean():.3f}: std there {d[fin].std():.4f}, elsewhere {d[~fin].std():.4f} | mean shift where f5 goes up {d[fin & (x > 0)].mean():+.4f} down {d[fin & (x < 0)].mean():+.4f} same {d[fin & (x == 0)].mean():+.4f} | on future-feed rows std {d[hasf].std():.4f}",
        flush=True,
    )
fold = (np.arange(len(start)) % 5)[inv]
P = dict(
    objective="regression",
    learning_rate=0.08,
    num_leaves=63,
    min_data_in_leaf=200,
    feature_fraction=0.8,
    bagging_fraction=0.5,
    bagging_freq=1,
    lambda_l2=5,
    num_threads=T,
    verbose=-1,
    max_bin=127,
)


def r2(X, y, names, tag, rounds=250):
    oof = np.zeros(len(y))
    imp = np.zeros(X.shape[1])
    for k in range(2):  # 2 of 5 folds are enough for an R2 estimate
        m = lgb.train(P, lgb.Dataset(X[fold != k], y[fold != k]), rounds)
        oof[fold == k] = m.predict(X[fold == k])
        imp += m.feature_importance("gain")
    mk = fold < 2
    r = 1 - ((y[mk] - oof[mk]) ** 2).sum() / ((y[mk] - y[mk].mean()) ** 2).sum()
    top = np.argsort(-imp)[:8]
    print(
        f"  [{tag}] R2 {r:.3f} | top gain: {[(names[j], round(float(imp[j] / imp.sum()), 2)) for j in top]}",
        flush=True,
    )
    return oof


base = np.stack([zsn, cnt[inv].astype(np.float32)], 1)
bn = ["z_base", "M"]
for nm, d, zb in [("external", dex, zsn), ("future", dfu, znl)]:
    print(nm, flush=True)
    b = np.stack([zb, cnt[inv].astype(np.float32)], 1)
    r2(b, d, bn, "base score + M")
    r2(np.concatenate([b, F], 1), d, bn + fn, "+ f5dyn")
    r2(
        np.concatenate([b, F, Fw], 1),
        d,
        bn + fn + [f"f5w{j}" for j in range(Fw.shape[1])],
        "+ f5dyn + f5w",
    )
    r2(
        np.concatenate([b, F, Fw, L], 1),
        d,
        bn
        + fn
        + [f"f5w{j}" for j in range(Fw.shape[1])]
        + [f"leak{j}" for j in range(L.shape[1])],
        "+ f5dyn + f5w + future-feed feats",
    )
    r2(
        np.concatenate([b, np.asarray(V)], 1),
        d,
        bn + vn,
        "base + my 98 content features (no f5 dynamics)",
    )
print("done", flush=True)
