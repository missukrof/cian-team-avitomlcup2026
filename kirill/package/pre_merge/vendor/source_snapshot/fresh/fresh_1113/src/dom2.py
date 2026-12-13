# Domain classifier "train candidate (top of prod ranking) vs test candidate (shuffled pool)" as a feature.
import numpy as np, json, os, sys, time

sys.path.insert(0, "work/fresh_1113/pylib")
import lightgbm as lgb

D = "work/fresh_1113/data"
T = int(os.environ.get("THREADS", "4"))


def ndcg(score, y, fidx):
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
    return np.where(npos > 0, dcg / np.maximum(cd[npos], 1e-9), 1.0)


names = json.load(open(f"{D}/feat/val_v1_names.json"))
ni = {n: i for i, n in enumerate(names)}
Kt = np.load(f"{D}/feat/tr400_v1_K.npy", mmap_mode="r")
Xt = np.load(f"{D}/feat/tr400_v1_X.npy", mmap_mode="r")
Kv = np.load(f"{D}/feat/val_v1_K.npy")
Xv = np.load(f"{D}/feat/val_v1_X.npy")
Ks = np.load(f"{D}/feat/test_v1_K.npy")
Xs = np.load(f"{D}/feat/test_v1_X.npy")
n = int(os.environ.get("NTR", "8000000"))
Xtr = np.asarray(Xt[:n])
Ktr = np.asarray(Kt[:n])
yv = Kv[:, 2].astype(np.float64)
fv = Kv[:, 0]
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")
print("clean", clean.shape, clean.dtype, clean.mean(), flush=True)
# ---- 1. same-user paired comparison of candidate features: train feeds vs test feeds
utr = np.load(f"{D}/train/user_id.npy")
ute = np.load(f"{D}/test/user_id.npy")
uva = np.load(f"{D}/val/user_id.npy")
import pandas as pd

feats = [
    "ucos",
    "smax",
    "cos_mean10",
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "catcnt",
    "cand_meansim",
    "H",
    "M",
]
dtr = pd.DataFrame({f: Xtr[:, ni[f]] for f in feats})
dtr["u"] = utr[Ktr[:, 0]]
dtr["pos"] = Ktr[:, 3]
dte = pd.DataFrame({f: Xs[:, ni[f]] for f in feats})
dte["u"] = ute[Ks[:, 0]]
dtr = dtr[dtr.u != 0]
dte = dte[dte.u != 0]
a = dtr.groupby("u")[feats].mean()
b = dte.groupby("u")[feats].mean()
j = a.join(b, how="inner", lsuffix="_tr", rsuffix="_te")
print("users in both", len(j), flush=True)
for f in feats:
    print(
        f"  {f}: train {j[f + '_tr'].mean():.4f} test {j[f + '_te'].mean():.4f} diff {(j[f + '_te'] - j[f + '_tr']).mean():+.4f} ± {(j[f + '_te'] - j[f + '_tr']).std() / np.sqrt(len(j)):.4f}"
    )
a2 = dtr[dtr.pos >= 100].groupby("u")[feats].mean()
j2 = a2.join(b, how="inner", lsuffix="_tr", rsuffix="_te")
print("users in both (train pos>=100)", len(j2))
for f in feats:
    print(
        f"  {f}: train {j2[f + '_tr'].mean():.4f} test {j2[f + '_te'].mean():.4f} diff {(j2[f + '_te'] - j2[f + '_tr']).mean():+.4f}"
    )
del dtr, dte


# ---- 2. domain classifier train(1) vs test(0); evaluate its score as ranker on val
def run(tag, cols, rounds=300):
    ci = [ni[c] for c in cols]
    X = np.concatenate([Xtr[:, ci], Xs[:, ci]])
    y = np.r_[np.ones(len(Xtr)), np.zeros(len(Xs))]
    # holdout by feed
    ftr = Ktr[:, 0] % 10 == 0
    fte = Ks[:, 0] % 10 == 0
    ho = np.r_[ftr, fte]
    p = dict(
        objective="binary",
        learning_rate=0.1,
        num_leaves=127,
        min_data_in_leaf=200,
        feature_fraction=0.7,
        bagging_fraction=0.5,
        bagging_freq=1,
        lambda_l2=10,
        num_threads=T,
        verbose=-1,
        max_bin=127,
    )
    t = time.time()
    m = lgb.train(p, lgb.Dataset(X[~ho], y[~ho]), rounds)
    from sklearn.metrics import roc_auc_score

    ph = m.predict(X[ho], raw_score=True)
    auc = roc_auc_score(y[ho], ph)
    sv = m.predict(Xv[:, ci], raw_score=True)
    nd = ndcg(sv, yv, fv)
    # train-holdout: does the score rank clicks in train feeds? and relation to pos
    sth = ph[: ftr.sum()]
    yth = Ktr[ftr, 2].astype(np.float64)
    fth = Ktr[ftr, 0]
    ndt = ndcg(sth, yth, fth).mean()
    imp = m.feature_importance("gain")
    top = np.argsort(-imp)[:12]
    print(
        f"[{tag}] {len(cols)} feats, {time.time() - t:.0f}s  AUC {auc:.4f} | val NDCG of domain score: all {nd.mean():.4f} clean {nd[clean].mean():.4f} | train-holdout NDCG {ndt:.4f}",
        flush=True,
    )
    print(
        "   top gain:",
        [(cols[i], round(imp[i] / imp.sum(), 3)) for i in top],
        flush=True,
    )
    # CTR in val by decile of the score within feed
    import pandas as pd

    r = pd.Series(sv).groupby(fv).rank(pct=True).to_numpy()
    q = np.minimum((r * 10).astype(int), 9)
    print(
        "   val CTR by within-feed decile of score:",
        [round(float(yv[q == k].mean()), 4) for k in range(10)],
        flush=True,
    )
    return m, sv


allc = list(names)
m1, s1 = run("all98", allc)
np.save(f"{D}/feat/val_dom_all98.npy", s1.astype(np.float32))
rel = [
    c
    for c in allc
    if c
    not in (
        "M",
        "H",
        "unorm",
        "f4",
        "r_f4",
        "z_f4",
        "f5",
        "r_f5",
        "z_f5",
        "feed_catshare",
        "feed_f1share",
        "feed_f2share",
    )
]
m2, s2 = run("no_time_no_feedlevel", rel)
np.save(f"{D}/feat/val_dom_rel.npy", s2.astype(np.float32))
within = [c for c in allc if c.startswith("r_") or c.startswith("z_")]
m3, s3 = run("only_within_feed_rz", within)
print("done", flush=True)
