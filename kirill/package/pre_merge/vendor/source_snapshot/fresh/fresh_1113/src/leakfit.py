# In-regime f5 leak correction: residual booster on val (shuffled regime, real labels) over my stack score, using only f5-dynamics features.
# Reports random 5-fold and day-split CV; writes test scores for the chosen setting.
import sys, os, json, time

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, pandas as pd, lightgbm as lgb, warnings

warnings.filterwarnings("ignore")
W = "work/fresh_1113"
D = W + "/data"
base = sys.argv[1]
T = int(os.environ.get("THREADS", "6"))
t0 = time.time()
fn = json.load(open(f"{D}/feat/f5dyn_names.json"))
ix = {n: i for i, n in enumerate(fn)}


def grp(split):
    K = np.load(f"{D}/feat/{split}_v1_K.npy")
    f = K[:, 0]
    start = np.r_[0, np.flatnonzero(np.diff(f)) + 1]
    cnt = np.diff(np.r_[start, len(f)])
    inv = np.repeat(np.arange(len(start)), cnt)
    return K, start, cnt, inv


def zs(x, start, cnt, inv):
    x = np.asarray(x, dtype=np.float64)
    mu = np.add.reduceat(x, start) / cnt
    d = x - mu[inv]
    sd = np.sqrt(np.add.reduceat(d * d, start) / cnt)
    return d / (sd[inv] + 1e-9)


def feats(split):
    F = np.load(f"{D}/feat/{split}_f5dyn.npy").astype(np.float32)
    Fw = np.load(f"{D}/feat/{split}_f5w.npy").astype(np.float32)
    f5 = np.load(f"{D}/{split}/c_f5.npy").astype(np.float32)
    d = F[:, ix["d_nextrun"]]
    rel = np.where(
        d < 0, d / np.maximum(f5, 1e-3), d / np.maximum(1 - f5, 1e-3)
    ).astype(np.float32)
    return np.concatenate([F, Fw, f5[:, None], rel[:, None]], 1), fn + [
        f"f5w{j}" for j in range(Fw.shape[1])
    ] + ["f5", "rel_nextrun"]


Kv, sv, cv_, iv = grp("val")
yv = Kv[:, 2].astype(np.float64)
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")
nf = len(sv)
Xv, names = feats("val")
bz = zs(np.load(f"{W}/subs/{base}_val.npy"), sv, cv_, iv)


def ndcg(score):
    order = np.lexsort((yv, -score, iv))
    ys = yv[order]
    rank = np.arange(len(yv)) - np.repeat(sv, cv_)
    disc = 1 / np.log2(rank + 2)
    dcg = np.bincount(iv, weights=ys * disc, minlength=nf)
    npos = np.bincount(iv, weights=ys, minlength=nf).astype(int)
    cd = np.r_[0, np.cumsum(1 / np.log2(np.arange(1, 400) + 1))]
    return np.where(npos > 0, dcg / np.maximum(cd[npos], 1e-9), 1.0)


n0 = ndcg(bz)
print(f"base {base}: all {n0.mean():.4f} clean {n0[clean].mean():.4f}", flush=True)
ts = np.load(f"{D}/val/ts.npy").astype(np.int64)
day = (ts + 3 * 3600) // 86400
fod = (day > np.sort(np.unique(day))[0] + 1).astype(int)
r5 = np.random.default_rng(0).integers(0, 5, nf)
fin = np.isfinite(Xv[:, ix["d_nextrun"]])
fobs = np.bincount(iv, weights=fin, minlength=nf) > 0
print("val feeds with any next-run row", fobs.mean().round(3), flush=True)


def run(C, leaves, rounds, lr=0.03, mdl=400):
    P = dict(
        objective="lambdarank",
        learning_rate=lr,
        num_leaves=leaves,
        min_data_in_leaf=mdl,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=20,
        num_threads=T,
        verbose=-1,
        lambdarank_truncation_level=300,
        max_bin=63,
    )
    out = {}
    for nm, fo in (("random5", r5), ("day2", fod)):
        oof = np.zeros(len(yv))
        fr = fo[iv]
        for k in np.unique(fo):
            tr = fr != k
            m = lgb.train(
                P,
                lgb.Dataset(Xv[tr], yv[tr], group=cv_[fo != k], init_score=C * bz[tr]),
                rounds,
            )
            oof[~tr] = C * bz[~tr] + m.predict(Xv[~tr])
        n = ndcg(oof)
        out[nm] = n
        d = n - n0
        print(
            f"  C={C} leaves={leaves} rounds={rounds} [{nm}]: clean {n[clean].mean():.4f} delta {d.mean():+.4f} ± {d.std() / np.sqrt(nf):.4f} | on feeds with next-run rows {d[fobs].mean():+.4f}, others {d[~fobs].mean():+.4f} | by day {[round(float(d[fod == j].mean()), 4) for j in (0, 1)]}",
            round(time.time() - t0),
            flush=True,
        )
    return P


best = None
for C, leaves, rounds in [
    (2.0, 7, 150),
    (2.0, 7, 400),
    (2.0, 15, 300),
    (3.0, 7, 300),
    (1.0, 7, 300),
]:
    P = run(C, leaves, rounds)
C, leaves, rounds = [float(x) for x in os.environ.get("FINAL", "2.0,7,300").split(",")]
P = dict(P, num_leaves=int(leaves))
Kt, st, ct, it = grp("test")
Xt, _ = feats("test")
bt = zs(np.load(f"{W}/subs/{base}_test.npy"), st, ct, it)
corr = 0
for sd in range(3):
    m = lgb.train(
        dict(P, seed=sd), lgb.Dataset(Xv, yv, group=cv_, init_score=C * bz), int(rounds)
    )
    corr = corr + m.predict(Xt) / 3
imp = m.feature_importance("gain")
top = np.argsort(-imp)[:10]
print("top gain:", [(names[j], round(float(imp[j] / imp.sum()), 2)) for j in top])
np.save(f"{W}/subs/{base}_leakcorr_test.npy", (corr / C).astype(np.float32))
d = Xt[:, ix["d_nextrun"]]
fi = np.isfinite(d)
c = corr / C
print(
    f"test correction (in z units of my score): std {c.std():.3f}; rows with next-run obs: up {c[fi & (d > 0)].mean():+.3f} down {c[fi & (d < 0)].mean():+.3f} none {c[~fi].mean():+.3f}",
    flush=True,
)
print("done", flush=True)
