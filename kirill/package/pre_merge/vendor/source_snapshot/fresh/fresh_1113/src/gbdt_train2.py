# GBDT trained on TRAIN feeds (tr400 sample) with the leak-safe feature families; evaluated on val, predictions for val/test saved.
import sys, os, json, time

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, pandas as pd, lightgbm as lgb, warnings

warnings.filterwarnings("ignore")
W = "work/fresh_1113"
D = W + "/data"
t0 = time.time()
NF = int(sys.argv[1]) if len(sys.argv) > 1 else 300000
TH = int(os.environ.get("THREADS", "11"))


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


FAM = ["cf", "covis2", "ist2", "prev2"]
Ktr = np.load(f"{D}/feat/tr400_v1_K.npy")
sel = np.load(f"{D}/feat/tr400_sel.npy")
M = np.load(f"{D}/train/M.npy").astype(np.int64)
off = np.r_[0, np.cumsum(M)]
use = sel[:NF]
m = np.isin(Ktr[:, 0], use)
rows_local = np.flatnonzero(m)
rows_glob = np.concatenate([np.arange(off[i], off[i + 1]) for i in use])
parts = [np.load(f"{D}/feat/tr400_v1_X.npy", mmap_mode="r")[rows_local]]
for n in FAM:
    a = np.load(f"{D}/feat/train_{n}.npy", mmap_mode="r")
    parts.append(
        np.asarray(a[rows_glob[0] : rows_glob[-1] + 1])[rows_glob - rows_glob[0]][
            :, :16
        ].astype(np.float32)
        if False
        else np.concatenate([np.asarray(a[off[i] : off[i + 1]]) for i in use]).astype(
            np.float32
        )[:, :16]
    )
X = np.concatenate(parts, 1)
y = Ktr[rows_local, 2].astype(np.float32)
f = Ktr[rows_local, 0]
print("train", X.shape, round(time.time() - t0), flush=True)


def feats(split):
    return np.concatenate(
        [np.load(f"{D}/feat/{split}_v1_X.npy")]
        + [
            np.load(f"{D}/feat/{split}_{n}.npy").astype(np.float32)[:, :16] for n in FAM
        ],
        1,
    )


Xv = feats("val")
Kv = np.load(f"{D}/feat/val_v1_K.npy")
yv = Kv[:, 2].astype(np.float64)
fv = Kv[:, 0]
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")
P = dict(
    objective="lambdarank",
    learning_rate=0.06,
    num_leaves=127,
    min_data_in_leaf=300,
    feature_fraction=0.6,
    bagging_fraction=0.7,
    bagging_freq=1,
    lambda_l2=10,
    num_threads=TH,
    verbose=-1,
    lambdarank_truncation_level=300,
    max_bin=127,
)
ds = lgb.Dataset(X, y, group=np.unique(f, return_counts=True)[1])
bst = lgb.Booster(P, ds)
best = (0, 0)
Pn = np.load(f"{W}/runs/full_c/val_pred_best.npy").astype(np.float64)
zn = fz(Pn[:, 0] + 0.25 * Pn[:, 1], fv)
zg = fz(
    np.load(
        f"{D}/feat/oof_as2_v1_X_covis2_ist2_prev_cf_svd64_f5dyn_pte_cfrec_prev2.npy"
    ),
    fv,
)
for it in range(1, int(os.environ.get("ROUNDS", "600")) + 1):
    bst.update()
    if it % 100 == 0:
        p = bst.predict(Xv, num_iteration=it)
        n = ndcg(p, yv, fv, per_feed=True)
        zt = fz(p, fv)
        b1 = ndcg(0.7 * zn + 0.3 * zt, yv, fv, per_feed=True)
        b2 = ndcg(0.55 * zn + 0.2 * zg + 0.25 * zt, yv, fv, per_feed=True)
        b0 = ndcg(0.6 * zn + 0.4 * zg, yv, fv, per_feed=True)
        print(
            f"iter {it}: train-GBDT val all {n.mean():.4f} clean {n[clean].mean():.4f} | NN+trainGBDT clean {b1[clean].mean():.4f} | NN+valGBDT+trainGBDT clean {b2[clean].mean():.4f} (NN+valGBDT clean {b0[clean].mean():.4f})  {round(time.time() - t0)}s",
            flush=True,
        )
        if n[clean].mean() > best[0]:
            best = (n[clean].mean(), it)
print("best iter", best, flush=True)
bi = best[1]
np.save(f"{D}/feat/val_pred_gbdt_train2.npy", bst.predict(Xv, num_iteration=bi))
np.save(
    f"{D}/feat/test_pred_gbdt_train2.npy", bst.predict(feats("test"), num_iteration=bi)
)
bst.save_model(f"{D}/gbdt_train2.txt")
print("done", round(time.time() - t0), flush=True)
