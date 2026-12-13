# fresh4 H12c: retrain the f5corr booster on TRAIN worlds with a test-like horizon (4-day blocks, test feed density) instead of 100k feeds spread over all days.
# Everything else as fresh_1113/src/f5corr.py (same tr400 data, same in-sample base full_c, same params, 300 rounds). Saves model to fresh4/data; evaluates both models on val-f5x.
import sys, os, json, time

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, pandas as pd, polars as pl, lightgbm as lgb, warnings

warnings.filterwarnings("ignore")
W = "work/fresh_1113"
D = W + "/data"
O = "work/fresh4_1118"
t0 = time.time()
BL = int(os.environ.get("BL", "4"))
TAG = os.environ.get("TAG", "t4")
s = open(W + "/src/f5corr.py").read()
a = s.index("def fz")
b = s.index("names=json.load", a)
ns = {"np": np, "pl": pl, "pd": pd}
exec(s[a:b], ns)
fz = ns["fz"]
world_feats = ns["world_feats"]
names = json.load(open(f"{D}/feat/val_v1_names.json"))
cf5, cf4, cM = names.index("f5"), names.index("f4"), names.index("M")


def ctx(f5, f4, M, z, ts):
    return np.column_stack(
        [f5, f4, np.log(M), z, ((ts + 10800) % 86400) / 3600.0]
    ).astype(np.float32)


Ktr = np.load(f"{D}/feat/tr400_v1_K.npy")
Xtr = np.load(f"{D}/feat/tr400_v1_X.npy", mmap_mode="r")
tsT = np.load(f"{D}/train/ts.npy")
Pn = np.load(f"{D}/feat/tr400_nn_full_c.npy").astype(np.float64)
zb_all = fz(Pn[:, 0] + 0.25 * Pn[:, 1], Ktr[:, 0])
dens = len(np.load(f"{D}/test/ts.npy")) / 4.0
uf = np.unique(Ktr[:, 0])
dd = (tsT[uf].astype(np.int64) + 3 * 3600) // 86400
blk = (dd - dd.min()) // BL
rg = np.random.default_rng(7)
wid = np.full(len(uf), -1)
nx = 0
if (
    os.environ.get("WORLDS") == "old"
):  # original worlds: 4 x 100k feeds over all days (perm seed 7), only the group bug fixed
    perm = np.random.default_rng(7).permutation(uf)
    pos = np.empty(len(uf), np.int64)
    pos[np.searchsorted(uf, perm)] = np.arange(len(uf))
    wid = pos // 100000
    nx = 4
    blk = np.array([], int)
for bb in np.unique(blk):
    i = np.flatnonzero(blk == bb)
    nd = len(np.unique(dd[i]))
    k = max(1, int(round(len(i) / (dens * nd))))
    wid[i] = nx + rg.permutation(len(i)) % k
    nx += k
    print("block", bb, "days", nd, "feeds", len(i), "worlds", k, flush=True)
wmap = dict(zip(uf, wid))
rw = (
    np.array([wmap[f] for f in Ktr[:, 0]])
    if False
    else wid[np.searchsorted(uf, Ktr[:, 0])]
)
XS = []
YS = []
FS = []
ZS = []
NX = []
for wi in range(nx):
    rows = np.flatnonzero(rw == wi)
    f5 = np.asarray(Xtr[rows, cf5])
    ts = tsT[Ktr[rows, 0]]
    F = world_feats(Ktr[rows, 1], ts, f5)
    NX.append((~np.isnan(F[:, 0])).mean())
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
print(
    "worlds",
    nx,
    "train next-obs coverage",
    round(float(np.mean(NX)), 3),
    round(time.time() - t0),
    flush=True,
)
X = np.concatenate(XS)
y = np.concatenate(YS)
f = np.concatenate(FS)
z = np.concatenate(ZS)
del XS
o = np.argsort(f, kind="stable")
X = X[o]
y = y[o]
f = f[o]
z = z[o]
P = dict(
    objective="lambdarank",
    learning_rate=0.05,
    num_leaves=31,
    min_data_in_leaf=300,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=10,
    num_threads=int(os.environ.get("THREADS", "6")),
    verbose=-1,
    lambdarank_truncation_level=300,
    max_bin=127,
)
mf = lgb.train(
    P, lgb.Dataset(X, y, group=np.unique(f, return_counts=True)[1], init_score=z), 300
)
mf.save_model(f"{O}/data/f5corr_{TAG}_model.txt")
print("trained", round(time.time() - t0), flush=True)
# evaluate on val-f5x (world val ∪ test) with two bases: saved eq46 stack and eq46 predicted on val-f5x
sys.path.insert(0, W + "/src")
from nn import ndcg_np

K = np.load(f"{D}/feat/val_v1_K.npy")
Xs = np.load(f"{D}/feat/val_v1_X.npy", mmap_mode="r")
ts = np.load(f"{D}/val/ts.npy")[K[:, 0]]
f5 = np.asarray(Xs[:, cf5]).astype(np.float32)
yv = K[:, 2].astype(np.float64)
fx = K[:, 0]
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")
vts = np.load(f"{D}/val/ts.npy").astype(np.int64)
vd = (vts + 3 * 3600) // 86400
d2 = vd > vd.min() + 1
M = np.bincount(fx)
st = np.r_[0, np.cumsum(M)[:-1]]


def fzv(x):
    mu = np.add.reduceat(x, st) / M
    d = x - mu[fx]
    sd = np.sqrt(np.add.reduceat(d * d, st) / M)
    return d / (sd[fx] + 1e-9)


def line(sc):
    n = ndcg_np(sc, yv, fx)
    return f"{n[clean].mean():.5f} ({n[clean & ~d2].mean():.5f}/{n[clean & d2].mean():.5f})"


Fx = np.load(f"{O}/data/feat/val_f5corrx_raw.npy")
m_old = lgb.Booster(model_file=f"{D}/f5corr_model.txt")
for bn, bp in [
    ("eq46 saved", "work/fresh2_1117/subs/f2_eq46_stack_val.npy"),
    ("eq46 on val-f5x", f"{O}/preds/eq46_f5x_val.npy"),
]:
    zv = fzv(np.load(bp).astype(np.float64))
    Xa = np.concatenate(
        [Fx, ctx(f5, np.asarray(Xs[:, cf4]), np.asarray(Xs[:, cM]), zv, ts)], 1
    )
    for mn, mm in [("old", m_old), (TAG, mf)]:
        c = mm.predict(Xa)
        print(
            f"{bn:16s} {mn:4s} std {c.std():.3f} | "
            + " | ".join(f"lam {l}: {line(zv + l * c)}" for l in [0, 0.5, 1.0, 1.5]),
            flush=True,
        )
print("done", round(time.time() - t0), flush=True)
