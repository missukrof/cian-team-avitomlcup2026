# kernel helpers for val-CV experiments
import sys, os, json, time, subprocess

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, lightgbm as lgb, warnings

warnings.filterwarnings("ignore")
W = "work/fresh_1113"
D = W + "/data"


def sh(c, n=3000):
    r = subprocess.run(["bash", "-c", c], capture_output=True, text=True)
    print(r.stdout[-n:], r.stderr[-600:])


def bg(cmd, log):
    p = subprocess.Popen(
        ["bash", "-c", cmd],
        stdin=subprocess.DEVNULL,
        stdout=open(log, "ab"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    print("pid", p.pid)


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


names = json.load(open(f"{D}/feat/val_v1_names.json"))
Xv = np.load(f"{D}/feat/val_v1_X.npy")
Kv = np.load(f"{D}/feat/val_v1_K.npy")
yv = Kv[:, 2].astype(np.float64)
fv = Kv[:, 0]
uf = np.unique(fv)
_r = np.random.default_rng(0)
_fo = dict(zip(uf, _r.integers(0, 5, len(uf))))
fo = np.array([_fo[f] for f in fv])
P_RANK = dict(
    objective="lambdarank",
    learning_rate=0.05,
    num_leaves=63,
    min_data_in_leaf=100,
    feature_fraction=0.7,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=10,
    num_threads=7,
    verbose=-1,
    lambdarank_truncation_level=300,
    max_bin=127,
)


def cvX(X, rounds=300, params=None, ret_models=False):
    oof = np.zeros(len(yv))
    ms = []
    for k in range(5):
        tr_ = fo != k
        te_ = fo == k
        grp = np.unique(fv[tr_], return_counts=True)[1]
        m = lgb.train(params or P_RANK, lgb.Dataset(X[tr_], yv[tr_], group=grp), rounds)
        oof[te_] = m.predict(X[te_])
        ms.append(m)
    return (oof, ms) if ret_models else oof


BASE = np.load(f"{D}/feat/oof_val_cv_rank_v1.npy")
NB = ndcg(BASE, yv, fv, per_feed=True)


def rep(name, oof, ref=None):
    n = ndcg(oof, yv, fv, per_feed=True)
    d = n - (NB if ref is None else ref)
    print(
        f"{name}: {n.mean():.4f}  delta {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}",
        flush=True,
    )
    return n


def fz(x, f=None):
    import pandas as pd

    f = fv if f is None else f
    s = pd.Series(np.asarray(x, dtype=np.float64))
    g = s.groupby(f)
    return ((s - g.transform("mean")) / (g.transform("std") + 1e-9)).to_numpy()


def frank(x, f=None):
    import pandas as pd

    f = fv if f is None else f
    return (
        pd.Series(np.asarray(x, dtype=np.float64)).groupby(f).rank(pct=True).to_numpy()
    )


print("cvlib ready", Xv.shape)
