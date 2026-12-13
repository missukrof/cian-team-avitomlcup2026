# §8.6: f5corr strength on val with a PRIVATE-like future horizon: world = val ∪ random share q of test feeds (next-obs coverage ~0.146 as for private rows),
# compared with the val-only world (0.107) and val ∪ test (0.266, public-like). Old f5corr model (group bug, used in submissions) vs fixed model.
import sys, os, json, time, numpy as np

sys.path.insert(0, "work/fresh_1113/pylib")
os.environ.setdefault("POLARS_MAX_THREADS", "6")
import polars as pl, lightgbm as lgb

sys.path.insert(0, "work/fresh_1113/src")
from nn import ndcg_np

D = "work/fresh_1113/data"
t0 = time.time()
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


def line(sc):
    n = ndcg_np(sc, y, fx)
    return f"{n[clean].mean():.5f} ({n[clean & ~d2].mean():.5f}/{n[clean & d2].mean():.5f})"


Mt = np.load(f"{D}/test/M.npy").astype(np.int64)
tst = np.load(f"{D}/test/ts.npy")
it = np.load(f"{D}/test/c_item_id.npy")
ft5 = np.load(f"{D}/test/c_f5.npy")
tfx = np.repeat(np.arange(len(Mt)), Mt)
iv = K[:, 1]
nv = len(iv)
rng = np.random.default_rng(5)
W = {}
for q in [0.0, 0.15, 0.25, 0.4, 1.0]:
    keep = (rng.random(len(Mt)) < q)[tfx] if 0 < q < 1 else np.full(len(tfx), q >= 1)
    F = wf(
        np.concatenate([iv, it[keep]]),
        np.concatenate([ts, np.repeat(tst, Mt)[keep]]),
        np.concatenate([f5, ft5[keep].astype(np.float32)]),
    )[:nv]
    W[q] = F
    print(
        f"q={q}: next-obs coverage {float((~np.isnan(F[:, 0])).mean()):.3f}",
        round(time.time() - t0),
        flush=True,
    )
z = fz(np.load("work/fresh2_1117/subs/f2_eq46_stack_val.npy").astype(np.float64))
print("base eq46", line(z))
for mn, mfp in [
    ("old", f"{D}/f5corr_model.txt"),
    ("fix", "work/fresh4_1118/data/f5corr_fix_model.txt"),
]:
    mf = lgb.Booster(model_file=mfp)
    for q, F in W.items():
        c = mf.predict(np.concatenate([F, ctx(z)], 1))
        print(
            f"  {mn} q={q:4.2f} | "
            + " | ".join(f"lam {l}: {line(z + l * c)}" for l in [0.25, 0.5, 0.75, 1.0]),
            flush=True,
        )
print("f5q done")
