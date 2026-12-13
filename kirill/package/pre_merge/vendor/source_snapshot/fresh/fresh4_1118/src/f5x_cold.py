# fresh4 H6 on val-f5x: separate f5corr strength for cold (no ist2 stats) vs warm candidates. usage: python f5x_cold.py BASE_VAL_NPY TAG
import sys, os, json, numpy as np, lightgbm as lgb

sys.path.insert(0, "work/fresh_1113/pylib")
sys.path.insert(0, "work/fresh_1113/src")
from nn import ndcg_np

D = "work/fresh_1113/data"
O = "work/fresh4_1118/data/feat"
P = "work/fresh4_1118/preds"
names = json.load(open(f"{D}/feat/val_v1_names.json"))
cf5, cf4, cM = names.index("f5"), names.index("f4"), names.index("M")
K = np.load(f"{D}/feat/val_v1_K.npy")
Xs = np.load(f"{D}/feat/val_v1_X.npy", mmap_mode="r")
ts = np.load(f"{D}/val/ts.npy")[K[:, 0]]
f5 = np.asarray(Xs[:, cf5]).astype(np.float32)
y = K[:, 2].astype(np.float64)
fx = K[:, 0]
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")
vts = np.load(f"{D}/val/ts.npy").astype(np.int64)
vd = (vts + 3 * 3600) // 86400
d2 = vd > vd.min() + 1
M = np.bincount(fx)
st = np.r_[0, np.cumsum(M)[:-1]]


def fz(x):
    mu = np.add.reduceat(x, st) / M
    d = x - mu[fx]
    sd = np.sqrt(np.add.reduceat(d * d, st) / M)
    return d / (sd[fx] + 1e-9)


def line(sc):
    n = ndcg_np(sc, y, fx)
    return f"clean {n[clean].mean():.5f} d1 {n[clean & ~d2].mean():.5f} d2 {n[clean & d2].mean():.5f}"


bp, tag = sys.argv[1], sys.argv[2]
z = fz(np.load(bp).astype(np.float64))
cfile = f"{P}/f5c_{tag}_val.npy"
if not os.path.exists(cfile):
    ctx = np.column_stack(
        [
            f5,
            np.asarray(Xs[:, cf4]),
            np.log(np.asarray(Xs[:, cM])),
            z,
            ((ts + 10800) % 86400) / 3600.0,
        ]
    ).astype(np.float32)
    c = lgb.Booster(model_file=f"{D}/f5corr_model.txt").predict(
        np.concatenate([np.load(f"{O}/val_f5corrx_raw.npy"), ctx], 1)
    )
    np.save(cfile, c.astype(np.float32))
c = np.load(cfile).astype(np.float64)
cold = np.load(f"{D}/feat/val_ist2.npy", mmap_mode="r")[:, 0] == 0
cold = np.asarray(cold)
print(
    "base",
    line(z),
    "cold share",
    round(float(cold.mean()), 3),
    "corr std cold/warm",
    round(float(c[cold].std()), 3),
    round(float(c[~cold].std()), 3),
    flush=True,
)
for lw in [0.25, 0.5, 0.75, 1.0]:
    for lc in [0.0, 0.5, 1.0, 1.5]:
        print(f"lw {lw} lc {lc}: {line(z + np.where(cold, lc, lw) * c)}", flush=True)
