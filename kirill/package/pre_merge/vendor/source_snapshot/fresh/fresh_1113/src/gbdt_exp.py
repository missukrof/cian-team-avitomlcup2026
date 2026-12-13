# GBDT debias experiments: train on train-sample features, eval on val
import sys, os, json, time

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, lightgbm as lgb, warnings

warnings.filterwarnings("ignore")
D = "work/fresh_1113/data"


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
    return np.where(npos > 0, dcg / np.maximum(cd[npos], 1e-9), 1.0).mean()


tag = sys.argv[1]
nfeeds = int(sys.argv[2])
variants = sys.argv[3:]
X = np.load(f"{D}/feat/{tag}_X.npy", mmap_mode="r")
K = np.load(f"{D}/feat/{tag}_K.npy")
uf = np.unique(K[:, 0])
keep = (
    np.isin(K[:, 0], uf[:: max(1, len(uf) // nfeeds)][:nfeeds])
    if nfeeds < len(uf)
    else np.ones(len(K), bool)
)
X = np.ascontiguousarray(X[keep])
K = K[keep]
y = K[:, 2].astype(np.float32)
pos = K[:, 3].astype(np.float32)
f = K[:, 0]
Xv = np.load(f"{D}/feat/val_v1_X.npy")
Kv = np.load(f"{D}/feat/val_v1_K.npy")
yv = Kv[:, 2].astype(np.float64)
fv = Kv[:, 0]
names = json.load(open(f"{D}/feat/val_v1_names.json"))
grp = np.unique(f, return_counts=True)[1]
print("train rows", X.shape, "feeds", len(grp), flush=True)
base = dict(
    learning_rate=0.08,
    num_leaves=127,
    min_data_in_leaf=200,
    feature_fraction=0.7,
    bagging_fraction=0.7,
    bagging_freq=1,
    lambda_l2=10,
    num_threads=14,
    verbose=-1,
    max_bin=127,
)
R = int(os.environ.get("ROUNDS", "300"))


def run(name, params, ds, evals=(100, 200, 300)):
    t0 = time.time()
    res = {}
    m = lgb.Booster(params, ds)
    for it in range(1, R + 1):
        m.update()
        if it in evals or it == R:
            res[it] = round(ndcg(m.predict(Xv, num_iteration=it), yv, fv), 5)
    print(
        json.dumps(
            {"exp": name, "n": len(grp), "ndcg": res, "sec": round(time.time() - t0)}
        ),
        flush=True,
    )
    return m


ev = tuple(range(100, R + 1, 100))
for v in variants:
    if v == "rank":
        run(
            v,
            dict(base, objective="lambdarank", lambdarank_truncation_level=300),
            lgb.Dataset(X, y, group=grp),
            ev,
        )
    elif v == "bin":
        run(v, dict(base, objective="binary"), lgb.Dataset(X, y), ev)
    elif v.startswith("binoff"):  # binoff0.5 : init_score = -eta*log1p(pos)
        eta = float(v[6:])
        run(
            v,
            dict(base, objective="binary", boost_from_average=False),
            lgb.Dataset(
                X, y, init_score=(-eta * np.log1p(pos) - 2.5).astype(np.float64)
            ),
            ev,
        )
    elif v.startswith("rankpos"):  # built-in unbiased lambdarank with positions
        reg = float(v[7:] or 0)
        pb = np.minimum(pos, 300).astype(np.int32)
        run(
            v,
            dict(
                base,
                objective="lambdarank",
                lambdarank_truncation_level=300,
                lambdarank_position_bias_regularization=reg,
            ),
            lgb.Dataset(X, y, group=grp, position=pb),
            ev,
        )
    elif v.startswith("rankw"):  # IPW: weight positives by (1+pos)^eta
        eta = float(v[5:])
        w = np.where(y > 0, (1 + pos) ** eta, 1.0)
        w = w / w.mean()
        run(
            v,
            dict(base, objective="lambdarank", lambdarank_truncation_level=300),
            lgb.Dataset(X, y, group=grp, weight=w),
            ev,
        )
    elif v.startswith("binw"):
        eta = float(v[4:])
        w = np.where(y > 0, (1 + pos) ** eta, 1.0)
        w = w / w.mean()
        run(v, dict(base, objective="binary"), lgb.Dataset(X, y, weight=w), ev)
    elif v.startswith(
        "xent"
    ):  # listwise-ish: cross-entropy with per-feed normalized weights
        run(v, dict(base, objective="cross_entropy"), lgb.Dataset(X, y), ev)
