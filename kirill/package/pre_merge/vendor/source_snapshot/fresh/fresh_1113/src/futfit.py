# How to combine the future-feed leak model with the ordinary score on feeds that have a later feed of the same user.
import sys, os

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, pandas as pd, lightgbm as lgb, warnings

warnings.filterwarnings("ignore")
W = "work/fresh_1113"
D = W + "/data"
T = int(os.environ.get("THREADS", "6"))


def ndcg(score, y, f):
    order = np.lexsort((y, -score, f))
    ys = y[order]
    ff = f[order]
    start = np.r_[0, np.flatnonzero(np.diff(ff)) + 1]
    cnt = np.diff(np.r_[start, len(ff)])
    rank = np.arange(len(ff)) - np.repeat(start, cnt)
    disc = 1 / np.log2(rank + 2)
    uf, inv = np.unique(ff, return_inverse=True)
    dcg = np.bincount(inv, weights=ys * disc)
    npos = np.bincount(inv, weights=ys).astype(int)
    cd = np.r_[0, np.cumsum(1 / np.log2(np.arange(1, 400) + 1))]
    return np.where(npos > 0, dcg / np.maximum(cd[npos], 1e-9), 1.0)


def zf(x, f):
    s = pd.Series(np.asarray(x, dtype=np.float64))
    g = s.groupby(f)
    return ((s - g.transform("mean")) / (g.transform("std") + 1e-9)).to_numpy()


Ktr = np.load(f"{D}/feat/tr400_v1_K.npy")
Ltr = np.load(f"{D}/leak/train_X.npy")
rows = np.flatnonzero(Ltr[:, 0] > 0)
fA = Ktr[rows, 0]
yA = Ktr[rows, 2].astype(np.float64)
XA = np.concatenate(
    [np.load(f"{D}/feat/tr400_v1_X.npy", mmap_mode="r")[rows], Ltr[rows]], 1
)
nn = np.load(f"{D}/feat/tr400_nn_full_c.npy", mmap_mode="r")
print(
    "train leak rows",
    len(rows),
    "feeds",
    len(np.unique(fA)),
    "nn shape",
    nn.shape,
    flush=True,
)
baseA = zf(np.asarray(nn[rows]).reshape(len(rows), -1)[:, 0], fA)
P = dict(
    objective="lambdarank",
    learning_rate=0.05,
    num_leaves=63,
    min_data_in_leaf=50,
    feature_fraction=0.7,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=5,
    num_threads=T,
    verbose=-1,
    lambdarank_truncation_level=300,
    max_bin=127,
)
uf = np.unique(fA)
fo = dict(zip(uf, np.random.default_rng(1).integers(0, 3, len(uf))))
fold = np.array([fo[x] for x in fA])
pr = np.zeros(len(rows))
for k in range(3):
    tr = fold != k
    m = lgb.train(
        P,
        lgb.Dataset(
            XA[tr],
            yA[tr].astype(np.float32),
            group=np.unique(fA[tr], return_counts=True)[1],
        ),
        300,
    )
    pr[~tr] = m.predict(XA[~tr])
zp = zf(pr, fA)
hit = Ltr[rows, 0] > 0


def rep(tag, y, f, base, zp):
    out = [
        f"base {ndcg(base, y, f).mean():.4f}",
        f"leak only {ndcg(zp, y, f).mean():.4f}",
        f"current (leak+0.1 base) {ndcg(zp + 0.1 * base, y, f).mean():.4f}",
    ]
    for b in (0.3, 0.5, 1.0, 2.0, 4.0):
        out.append(f"leak+{b} base {ndcg(zp + b * base, y, f).mean():.4f}")
    print(
        tag,
        "feeds",
        len(np.unique(f)),
        "clicks/feed %.2f" % (y.sum() / len(np.unique(f))),
        "|",
        " | ".join(out),
        flush=True,
    )


rep("train (NN base is in-sample)", yA, fA, baseA, zp)
ml = lgb.train(
    P,
    lgb.Dataset(XA, yA.astype(np.float32), group=np.unique(fA, return_counts=True)[1]),
    300,
)
Kv = np.load(f"{D}/feat/val_v1_K.npy")
Lv = np.load(f"{D}/leak/val_X.npy")
mv = Lv[:, 0] > 0
fv = Kv[:, 0]
yv = Kv[:, 2].astype(np.float64)
s = 0
for rn in [
    "full_s:best",
    "full_p:ema",
    "full_l:best",
    "full_q:ema",
    "full_o:ema",
    "full_r:best",
    "full_x:ema",
]:
    n, t = rn.split(":")
    Pv = np.load(f"{W}/runs/{n}/val_pred_{t}.npy").astype(np.float64)
    s = s + zf(Pv[:, 0] + 0.25 * Pv[:, 1], fv)
basev = zf(s, fv)
prv = ml.predict(np.concatenate([np.load(f"{D}/feat/val_v1_X.npy")[mv], Lv[mv]], 1))
zpv = zf(prv, fv[mv])
rep("val (honest NN base)", yv[mv], fv[mv], basev[mv], zpv)
# how many clicks are NOT flagged by the leak features
print(
    "val: share of clicks on rows with top leak-score decile",
    float(
        yv[mv][pd.Series(zpv).groupby(fv[mv]).rank(pct=True).to_numpy() > 0.9].sum()
        / yv[mv].sum()
    ),
    flush=True,
)
print("done", flush=True)
