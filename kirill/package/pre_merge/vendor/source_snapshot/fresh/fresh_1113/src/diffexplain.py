# Where does Kirill's part A (public 0.39438) systematically rank candidates differently from my stack (public 0.3913)?
# The blend of the two gains +0.005 over mine, so the explainable part of the difference points at signal my model lacks.
import sys, os, json

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, pandas as pd, lightgbm as lgb, warnings

warnings.filterwarnings("ignore")
W = "work/fresh_1113"
D = W + "/data"
T = int(os.environ.get("THREADS", "8"))
K = np.load(f"{D}/feat/test_v1_K.npy")
ft = K[:, 0]
start = np.r_[0, np.flatnonzero(np.diff(ft)) + 1]
cnt = np.diff(np.r_[start, len(ft)])
inv = np.repeat(np.arange(len(start)), cnt)


def z(x):
    x = np.asarray(x, dtype=np.float64)
    mu = np.add.reduceat(x, start) / cnt
    d = x - mu[inv]
    sd = np.sqrt(np.add.reduceat(d * d, start) / cnt)
    return d / (sd[inv] + 1e-12)


zA = z(np.load(f"{D}/feat/test_score_anchorA.npy"))
zm = z(np.load(f"{W}/subs/sub_v18b_test.npy"))
hasf = np.load(f"{D}/leak/test_hasf.npy")[ft]
d = zA - zm
ok = ~hasf
print(
    "rows",
    len(d),
    "corr(zA,zmine)",
    round(float(np.corrcoef(zA[ok], zm[ok])[0, 1]), 4),
    "std of difference",
    round(float(d[ok].std()), 4),
    flush=True,
)
FE = "v1_X,covis2,ist2,prev,cf,svd64,f5dyn,pte,cfrec,prev2,f5w".split(",")
names = []
Xs = []
for n in FE:
    a = np.load(f"{D}/feat/test_{n}.npy").astype(np.float32)
    a = a[:, :16] if n == "cf" else a
    Xs.append(np.nan_to_num(a, nan=-1.0, posinf=0, neginf=0))
    nm = f"{D}/feat/{'test_v1' if n == 'v1_X' else n}_names.json"
    nn_ = (
        json.load(open(nm))
        if os.path.exists(nm)
        else [f"{n}{j}" for j in range(a.shape[1])]
    )
    names += [f"{n}:{x}" if n != "v1_X" else x for x in nn_[: a.shape[1]]] + [
        f"{n}{j}" for j in range(len(nn_), a.shape[1])
    ]
ct = np.load(f"{D}/i2v/test_ctok.npy")
cat = np.load(f"{D}/test/c_cat.npy").astype(np.float32)
ts = np.load(f"{D}/test/ts.npy")[ft].astype(np.float64)
hour = ((ts + 3 * 3600) % 86400 / 3600).astype(np.float32)
X = np.concatenate(
    Xs + [np.stack([(ct >= 0).astype(np.float32), hour, zm.astype(np.float32)], 1)], 1
)
names += ["warm_item", "hour", "my_z"]
print("features", X.shape, flush=True)
fold = (np.arange(len(start)) % 4)[inv]
P = dict(
    objective="regression",
    learning_rate=0.08,
    num_leaves=127,
    min_data_in_leaf=300,
    feature_fraction=0.7,
    bagging_fraction=0.5,
    bagging_freq=1,
    lambda_l2=5,
    num_threads=T,
    verbose=-1,
    max_bin=127,
)


def fit(cols, tag, rounds=300):
    ci = [names.index(c) for c in cols]
    tr = (fold >= 2) & ok
    te = (fold == 0) & ok
    m = lgb.train(P, lgb.Dataset(X[tr][:, ci], d[tr]), rounds)
    p = m.predict(X[te][:, ci])
    r2 = 1 - ((d[te] - p) ** 2).sum() / ((d[te] - d[te].mean()) ** 2).sum()
    imp = m.feature_importance("gain")
    top = np.argsort(-imp)[:14]
    print(
        f"[{tag}] R2 {r2:.3f} | top gain: {[(cols[j], round(float(imp[j] / imp.sum()), 3)) for j in top]}",
        flush=True,
    )
    return m


fit(names, "all features + my score")
fit([n for n in names if n != "my_z"], "all features, without my score")
fit(
    [
        n
        for n in names
        if not (n.startswith("f5dyn") or n.startswith("f5w") or n == "my_z")
    ],
    "no f5 dynamics, no my score",
)


# simple directional tables: mean (his - mine) by within-feed tercile of a few raw signals
def tab(nm, x):
    r = pd.Series(x[ok]).groupby(ft[ok]).rank(pct=True).to_numpy()
    q = np.minimum((r * 5).astype(int), 4)
    print(
        f"  mean(his - mine) by within-feed quintile of {nm}:",
        [round(float(d[ok][q == k].mean()), 3) for k in range(5)],
        flush=True,
    )


for nm in [
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "ucos",
    "smax",
    "cos_mean10",
    "catcnt",
    "cand_meansim",
    "sdecay",
    "smax_l1",
]:
    tab(nm, X[:, names.index(nm)])
for nm in names:
    if (
        nm.startswith("ist2")
        or nm.startswith("cf:")
        and nm.endswith(("0", "3"))
        or nm.startswith("covis2")
        and nm.endswith(("2",))
    ):
        tab(nm, X[:, names.index(nm)])
w = X[:, names.index("warm_item")] > 0
print(
    "  mean(his - mine): warm items %.3f cold items %.3f"
    % (d[ok & w].mean(), d[ok & ~w].mean())
)
print("done", flush=True)
