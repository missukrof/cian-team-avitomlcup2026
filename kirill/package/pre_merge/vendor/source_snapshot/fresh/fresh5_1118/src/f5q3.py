# §8.6: full blend recipe on val in a private-like f5 world (q=0.15) and in the val-only world: score = zA + w/(1-w) * (z_t46 + lam * f5corr)
import sys, os, json, numpy as np

sys.path.insert(0, "work/fresh_1113/pylib")
os.environ.setdefault("POLARS_MAX_THREADS", "6")
import polars as pl, lightgbm as lgb

sys.path.insert(0, "work/fresh5_1118/src")
from ev5 import *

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
tsr = np.load(f"{D}/val/ts.npy")[K[:, 0]]
f5 = np.asarray(Xs[:, cf5]).astype(np.float32)


def ctx(z):
    return np.column_stack(
        [
            f5,
            np.asarray(Xs[:, cf4]),
            np.log(np.asarray(Xs[:, cM])),
            z,
            ((tsr + 10800) % 86400) / 3600.0,
        ]
    ).astype(np.float32)


Mt = np.load(f"{D}/test/M.npy").astype(np.int64)
tst = np.load(f"{D}/test/ts.npy")
it = np.load(f"{D}/test/c_item_id.npy")
ft5 = np.load(f"{D}/test/c_f5.npy")
tfx = np.repeat(np.arange(len(Mt)), Mt)
keep = (np.random.default_rng(5).random(len(Mt)) < 0.15)[tfx]
iv = K[:, 1]
nv = len(iv)
Fq = wf(
    np.concatenate([iv, it[keep]]),
    np.concatenate([tsr, np.repeat(tst, Mt)[keep]]),
    np.concatenate([f5, ft5[keep].astype(np.float32)]),
)[:nv]
Fv = wf(iv, tsr, f5)
T = open("work/fresh4_1118/src/t46_runs.txt").read().strip().split(",")
P5 = "work/fresh5_1118/preds/f5q"


def lq(r):
    name, tag = (r.split(":") + ["best"])[:2]
    f = f"{P5}/val_{name}_{tag}.npy"
    if os.path.exists(f):
        P = np.load(f).astype(np.float64)
        return fz(P[:, 0] + 0.25 * P[:, 1])
    return load(r)


zv = fz(sum(load(r) for r in T))
zq = fz(sum(lq(r) for r in T))
print(
    "heads re-predicted in q world:",
    sum(
        os.path.exists(f"{P5}/val_{r.split(':')[0]}_{(r.split(':') + ['best'])[1]}.npy")
        for r in T
    ),
)
zA = fz(
    np.load(
        "work/avito_claude/research_claude/lastfeed/u4749_s42_h47w3_h49w3_val_corr.npy"
    ).astype(np.float64)
)
mf = lgb.Booster(model_file=f"{D}/f5corr_model.txt")
n = lambda sc: ndcg_np(sc, y, fx)[clean]
P4 = "work/fresh4_1118/preds/f5x"


def lx(r):
    name, tag = (r.split(":") + ["best"])[:2]
    f = f"{P4}/val_{name}_{tag}.npy"
    if os.path.exists(f):
        P = np.load(f).astype(np.float64)
        return fz(P[:, 0] + 0.25 * P[:, 1])
    return load(r)


zx = fz(sum(lx(r) for r in T))
Fx = np.load("work/fresh4_1118/data/feat/val_f5corrx_raw.npy")
for tag, z, F in [
    ("val-only world", zv, Fv),
    ("private-like world q=0.15", zq, Fq),
    ("public-like world val+test", zx, Fx),
]:
    c = mf.predict(np.concatenate([F, ctx(z)], 1))
    print(
        f"== {tag}: my part t46 alone lam0 {n(z).mean():.5f} lam0.5 {n(z + 0.5 * c).mean():.5f} lam1 {n(z + c).mean():.5f}"
    )
    ref = n(zA + 1.0 * z + 0.5385 * c)
    print("   z10 (a 1.0, b 0.538):", round(ref.mean(), 5))
    for aa, bb in [
        (0.538, 0.538),
        (1.2, 0.538),
        (1.4, 0.538),
        (1.6, 0.538),
        (1.86, 0.538),
        (2.3, 0.538),
        (3.0, 0.538),
        (1.0, 0.3),
        (1.0, 0.75),
        (1.4, 0.4),
        (1.4, 0.75),
        (1.86, 0.75),
        (1.86, 1.0),
    ]:
        v = n(zA + aa * z + bb * c)
        d = v - ref
        print(
            f"   a {aa} b {bb} (w {aa / (1 + aa):.2f}): {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f}",
            flush=True,
        )
print("f5q3 done")
