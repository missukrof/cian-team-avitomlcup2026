# fresh4 H12: f5corr strength on val with the public-like future horizon (world val ∪ test) vs the val-only world.
# usage: python f5x_eval.py BASE_VAL_NPY [more...]
import sys, os, json, numpy as np, lightgbm as lgb

sys.path.insert(0, "work/fresh_1113/pylib")
import polars as pl

sys.path.insert(0, "work/fresh_1113/src")
from nn import ndcg_np

D = "work/fresh_1113/data"
O = "work/fresh4_1118/data/feat"
ns = {"np": np, "pl": pl}
s = open("work/fresh_1113/src/f5corr.py").read()
a = s.index("def world_feats")
b = s.index("names=json.load", a)
exec(s[a:b], ns)
wf = ns["world_feats"]
names = json.load(open(f"{D}/feat/val_v1_names.json"))
cf5, cf4, cM = names.index("f5"), names.index("f4"), names.index("M")
K = np.load(f"{D}/feat/val_v1_K.npy")
Xs = np.load(f"{D}/feat/val_v1_X.npy", mmap_mode="r")
ts = np.load(f"{D}/val/ts.npy")[K[:, 0]]
f5 = np.asarray(Xs[:, cf5]).astype(np.float32)
assert (K[:, 1] == np.load(f"{D}/val/c_item_id.npy")).all()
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


def ctx(z):
    return np.column_stack(
        [
            f5,
            np.asarray(Xs[:, cf4]),
            np.log(np.asarray(Xs[:, cM])),
            z,
            ((ts + 10800) % 86400) / 3600.0,
        ]
    ).astype(np.float32)


mf = lgb.Booster(model_file=f"{D}/f5corr_model.txt")
Fw = wf(K[:, 1], ts, f5)
Fx = np.load(f"{O}/val_f5corrx_raw.npy")
print(
    "next-obs coverage: val world",
    round(float((~np.isnan(Fw[:, 0])).mean()), 3),
    "val∪test world",
    round(float((~np.isnan(Fx[:, 0])).mean()), 3),
    flush=True,
)


def line(sc):
    n = ndcg_np(sc, y, fx)
    return f"clean {n[clean].mean():.5f} d1 {n[clean & ~d2].mean():.5f} d2 {n[clean & d2].mean():.5f}"


for bp in sys.argv[1:]:
    z = fz(np.load(bp).astype(np.float64))
    print(os.path.basename(bp), "base", line(z), flush=True)
    for tag, F in [("valworld", Fw), ("val+test", Fx)]:
        c = mf.predict(np.concatenate([F, ctx(z)], 1))
        print(
            f"  {tag:8s} corr std {c.std():.3f} | "
            + " | ".join(f"lam {l}: {line(z + l * c)}" for l in [0.5, 1.0, 1.5, 2.0]),
            flush=True,
        )
