# Submission builder v2: NN ensemble + GBDT (val-trained, leak-safe table features) + future-feed override. Reports val on all feeds and on feeds without any future.
# usage: python assemble2.py <out_name> <run1[:tag],run2,...> [w_nn=auto]
import sys, os, json, time

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, pandas as pd, polars as pl, lightgbm as lgb, warnings

warnings.filterwarnings("ignore")
W = "work/fresh_1113"
D = W + "/data"
out = sys.argv[1]
runs = sys.argv[2].split(",")
WNN = sys.argv[3] if len(sys.argv) > 3 else "auto"
LAM = 0.25
t0 = time.time()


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


def fz(x, f):
    s = pd.Series(np.asarray(x, dtype=np.float64))
    g = s.groupby(f)
    return ((s - g.transform("mean")) / (g.transform("std") + 1e-9)).to_numpy()


FE = os.environ.get("FEATS", "v1_X,covis2,ist2,prev,cf,svd64,f5dyn,pte").split(",")


def feats(split):
    ps = []
    for n in FE:
        a = np.load(f"{D}/feat/{split}_{n}.npy").astype(np.float32)
        ps.append(a[:, :16] if n == "cf" else a)
    return np.concatenate(ps, 1)


Xv = feats("val")
Xt = feats("test")
Kv = np.load(f"{D}/feat/val_v1_K.npy")
Kt = np.load(f"{D}/feat/test_v1_K.npy")
yv = Kv[:, 2].astype(np.float64)
fv = Kv[:, 0]
ft = Kt[:, 0]
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")


def rp(name, s):
    n = ndcg(s, yv, fv, per_feed=True)
    print(f"{name}: all {n.mean():.4f} clean {n[clean].mean():.4f}", flush=True)
    return n


P = dict(
    objective="lambdarank",
    learning_rate=0.02,
    num_leaves=31,
    min_data_in_leaf=200,
    feature_fraction=0.7,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=10,
    num_threads=int(os.environ.get("THREADS", "8")),
    verbose=-1,
    lambdarank_truncation_level=300,
    max_bin=127,
)
R = 1000
uf = np.unique(fv)
r = np.random.default_rng(0)
fo_ = dict(zip(uf, r.integers(0, 5, len(uf))))
fo = np.array([fo_[f] for f in fv])
oof = np.zeros(len(yv))
cache = f"{D}/feat/oof_as2_{'_'.join(FE)}.npy"
if os.path.exists(cache):
    oof = np.load(cache)
else:
    for k in range(5):
        tr_ = fo != k
        m = lgb.train(
            P,
            lgb.Dataset(
                Xv[tr_], yv[tr_], group=np.unique(fv[tr_], return_counts=True)[1]
            ),
            R,
        )
        oof[fo == k] = m.predict(Xv[fo == k])
    np.save(cache, oof)
rp("GBDT OOF", oof)
print(round(time.time() - t0), flush=True)
tc = f"{D}/feat/test_as2_{'_'.join(FE)}.npy"
if os.path.exists(tc):
    gt = np.load(tc)
else:
    gt = np.zeros(len(ft))
    for sd in range(3):
        gt += (
            lgb.train(
                dict(P, seed=sd),
                lgb.Dataset(Xv, yv, group=np.unique(fv, return_counts=True)[1]),
                R,
            ).predict(Xt)
            / 3
        )
    np.save(tc, gt)
nv = np.zeros(len(yv))
nt = np.zeros(len(ft))
for rn in runs:
    name, tag = (rn.split(":") + ["best"])[:2]
    Pv = np.load(f"{W}/runs/{name}/val_pred_{tag}.npy").astype(np.float64)
    Pt = np.load(f"{W}/runs/{name}/test_pred_{tag}.npy").astype(np.float64)
    a = Pv[:, 0] + LAM * Pv[:, 1]
    rp(f"NN {name}:{tag}", a)
    nv += fz(a, fv) / len(runs)
    nt += fz(Pt[:, 0] + LAM * Pt[:, 1], ft) / len(runs)
rp("NN ensemble", nv)
zg = fz(oof, fv)
best = (0, 0.5)
for w in [0.4, 0.5, 0.6, 0.7, 0.8]:
    n = ndcg(w * fz(nv, fv) + (1 - w) * zg, yv, fv, per_feed=True)
    print(
        f"  blend w_nn={w}: all {n.mean():.4f} clean {n[clean].mean():.4f}", flush=True
    )
    if n[clean].mean() > best[0]:
        best = (n[clean].mean(), w)
w = best[1] if WNN == "auto" else float(WNN)
bv = w * fz(nv, fv) + (1 - w) * zg
bt = w * fz(nt, ft) + (1 - w) * fz(gt, ft)
nb = rp(f"blend (w_nn={w})", bv)
Ktr = np.load(f"{D}/feat/tr400_v1_K.npy")
Ltr = np.load(f"{D}/leak/train_X.npy")
rows = np.flatnonzero(Ltr[:, 0] > 0)
XA = np.concatenate(
    [np.load(f"{D}/feat/tr400_v1_X.npy", mmap_mode="r")[rows], Ltr[rows]], 1
)
yA = Ktr[rows, 2].astype(np.float32)
fA = Ktr[rows, 0]
ml = lgb.train(
    dict(P, learning_rate=0.05, num_leaves=63, min_data_in_leaf=50, lambda_l2=5),
    lgb.Dataset(XA, yA, group=np.unique(fA, return_counts=True)[1]),
    300,
)


def override(base, split, K):
    L = np.load(f"{D}/leak/{split}_X.npy")
    m = L[:, 0] > 0
    s = base.copy()
    if m.any():
        pr = ml.predict(
            np.concatenate([np.load(f"{D}/feat/{split}_v1_X.npy")[m], L[m]], 1)
        )
        s[m] = fz(pr, K[m, 0]) + 0.1 * base[m]
    return s, m


sv, mv = override(bv, "val", Kv)
st, mt = override(bt, "test", Kt)
nf = rp("final (future override)", sv)
fid = np.load(f"{D}/test/feed_id.npy")
os.makedirs(f"{W}/subs", exist_ok=True)
sub = pl.DataFrame(
    {
        "feed_id": fid[Kt[:, 0]].astype(np.int32),
        "item_id": Kt[:, 1].astype(np.int32),
        "score": st.astype(np.float32),
    }
)
ss = pl.read_parquet(
    "work/avito_jupyter_bundle/work/data/competition/sample_submission.parquet"
)
chk = ss.select(["feed_id", "item_id"]).join(sub, on=["feed_id", "item_id"], how="left")
assert len(sub) == len(ss) and chk["score"].null_count() == 0 and np.isfinite(st).all()
chk.write_parquet(f"{W}/subs/{out}.parquet", compression="zstd")
np.save(f"{W}/subs/{out}_val.npy", sv)
np.save(f"{W}/subs/{out}_test.npy", st)
print(
    json.dumps(
        {
            "out": out,
            "runs": runs,
            "w_nn": w,
            "val_blend_all": round(float(nb.mean()), 4),
            "val_blend_clean": round(float(nb[clean].mean()), 4),
            "val_final_all": round(float(nf.mean()), 4),
            "test_future_feeds": int(len(np.unique(ft[mt]))),
        }
    ),
    flush=True,
)
