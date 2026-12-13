# Submission builder v3: linear listwise stacker (val 5-fold CV) over NN heads of several runs + val-GBDT + within-feed z-features, then future-feed override.
# usage: THREADS=6 python src/assemble3.py <out_name> <run1[:tag],run2,...>
import sys, os, json, time

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, polars as pl, lightgbm as lgb, torch, warnings

warnings.filterwarnings("ignore")
torch.set_num_threads(int(os.environ.get("THREADS", "4")))
W = "work/fresh_1113"
D = W + "/data"
out = sys.argv[1]
runs = sys.argv[2].split(",")
t0 = time.time()
FE = os.environ.get(
    "FEATS", "v1_X,covis2,ist2,prev,cf,svd64,f5dyn,pte,cfrec,prev2"
).split(",")
L2S = [float(x) for x in os.environ.get("L2", "-1,0.01,0.03,0.1").split(",")]
Kv = np.load(f"{D}/feat/val_v1_K.npy")
Kt = np.load(f"{D}/feat/test_v1_K.npy")
yv = Kv[:, 2].astype(np.float64)
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")


class G:
    def __init__(s, f):
        s.start = np.r_[0, np.flatnonzero(np.diff(f)) + 1]
        s.cnt = np.diff(np.r_[s.start, len(f)])
        s.nf = len(s.start)
        s.inv = np.repeat(np.arange(s.nf), s.cnt)

    def fz(s, X):
        X = np.asarray(X, dtype=np.float64)
        X = X.reshape(len(X), -1)
        mu = np.add.reduceat(X, s.start, axis=0) / s.cnt[:, None]
        d = X - mu[s.inv]
        sd = np.sqrt(np.add.reduceat(d * d, s.start, axis=0) / s.cnt[:, None])
        return (d / (sd[s.inv] + 1e-6)).astype(np.float32)


gv = G(Kv[:, 0])
gt = G(Kt[:, 0])


def ndcg(score):
    order = np.lexsort((yv, -score, gv.inv))
    ys = yv[order]
    rank = np.arange(len(yv)) - np.repeat(gv.start, gv.cnt)
    disc = 1 / np.log2(rank + 2)
    dcg = np.bincount(gv.inv, weights=ys * disc, minlength=gv.nf)
    npos = np.bincount(gv.inv, weights=ys, minlength=gv.nf).astype(int)
    cd = np.r_[0, np.cumsum(1 / np.log2(np.arange(1, 400) + 1))]
    return np.where(npos > 0, dcg / np.maximum(cd[npos], 1e-9), 1.0)


def rp(name, s):
    n = ndcg(s)
    print(f"{name}: all {n.mean():.4f} clean {n[clean].mean():.4f}", flush=True)
    return n


def heads(split, g):
    S = []
    for rn in runs:
        name, tag = (rn.split(":") + ["best"])[:2]
        P = np.load(f"{W}/runs/{name}/{split}_pred_{tag}.npy").astype(np.float64)
        S += [P[:, 0], P[:, 1]]
    return g.fz(np.stack(S, 1))


def feats(split, g):
    ps = []
    for n in FE:
        a = np.load(f"{D}/feat/{split}_{n}.npy").astype(np.float32)
        a = a[:, :16] if n == "cf" else a
        ps.append(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0))
    X = np.concatenate(ps, 1)
    return g.fz(np.sign(X) * np.log1p(np.abs(X)))


Sv = heads("val", gv)
St = heads("test", gt)
nS = Sv.shape[1]
ens = gv.fz(
    sum(
        Sv[:, 2 * i] * 0
        + gv.fz(
            np.load(
                f"{W}/runs/{(rn.split(':') + ['best'])[0]}/val_pred_{(rn.split(':') + ['best'])[1]}.npy"
            ).astype(np.float64)
            @ np.array([1.0, 0.25])
        )[:, 0]
        for i, rn in enumerate(runs)
    )
)[:, 0]
rp("equal-weight NN ensemble", ens)
tag_ = "_".join(FE)
gov = gv.fz(np.load(f"{D}/feat/oof_as2_{tag_}.npy"))[:, 0]
got = gt.fz(np.load(f"{D}/feat/test_as2_{tag_}.npy"))[:, 0]
rp("z-blend 0.8/0.2", 0.8 * ens + 0.2 * gov)
Zv = feats("val", gv)
Zt = feats("test", gt)
keep = (Zv.std(0) > 1e-3) & (Zt.std(0) > 1e-3)
Zv = Zv[:, keep]
Zt = Zt[:, keep]
print("z-features", int(keep.sum()), round(time.time() - t0), flush=True)
uf = np.unique(Kv[:, 0])
r = np.random.default_rng(0)
fo_ = dict(zip(uf, r.integers(0, 5, len(uf))))
fo = np.array([fo_[f] for f in Kv[:, 0]])
yt_ = torch.from_numpy(yv).float()
invt = torch.from_numpy(gv.inv).long()
nf = gv.nf
npos = torch.zeros(nf).index_add_(0, invt, yt_)


def fit(Xa, l2, rows, pen, iters=150):
    Xt_ = torch.from_numpy(Xa)
    b = torch.zeros(Xa.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS(
        [b], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe"
    )
    fm = torch.zeros(nf).index_add_(0, invt, torch.from_numpy(rows).float()) > 0
    nfm = fm.sum()

    def closure():
        opt.zero_grad()
        s = Xt_ @ b
        mx = torch.full((nf,), -1e9).scatter_reduce(
            0, invt, s, reduce="amax", include_self=True
        )
        lse = (
            torch.log(torch.zeros(nf).index_add_(0, invt, torch.exp(s - mx[invt]))) + mx
        )
        ll = torch.zeros(nf).index_add_(0, invt, yt_ * (s - lse[invt])) / npos.clamp(
            min=1
        )
        loss = -(ll * fm).sum() / nfm + l2 * (b[pen:] ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return b.detach().numpy()


best = None
for l2 in L2S:
    Av = np.concatenate([Sv, gov[:, None]] + ([Zv] if l2 >= 0 else []), 1)
    oof = np.zeros(len(yv))
    for k in range(5):
        b = fit(Av, max(l2, 0.0), fo != k, nS + 1)
        oof[fo == k] = Av[fo == k] @ b
    n = rp(
        f"linear stack ({'no features' if l2 < 0 else 'z-features l2=' + str(l2)})", oof
    )
    if best is None or n[clean].mean() > best[0] + 1e-4:
        best = (n[clean].mean(), l2, oof)
l2 = best[1]
bv = best[2]
Av = np.concatenate([Sv, gov[:, None]] + ([Zv] if l2 >= 0 else []), 1)
At = np.concatenate([St, got[:, None]] + ([Zt] if l2 >= 0 else []), 1)
b = fit(Av, max(l2, 0.0), np.ones(len(yv), bool), nS + 1)
bt = At @ b
nb = rp(f"chosen l2={l2}", bv)
print("head weights", np.round(b[: nS + 1], 3).tolist(), flush=True)
bv = gv.fz(bv)[:, 0].astype(np.float64)
bt = gt.fz(bt)[:, 0].astype(np.float64)
Ktr = np.load(f"{D}/feat/tr400_v1_K.npy")
Ltr = np.load(f"{D}/leak/train_X.npy")
rows = np.flatnonzero(Ltr[:, 0] > 0)
XA = np.concatenate(
    [np.load(f"{D}/feat/tr400_v1_X.npy", mmap_mode="r")[rows], Ltr[rows]], 1
)
yA = Ktr[rows, 2].astype(np.float32)
fA = Ktr[rows, 0]
P = dict(
    objective="lambdarank",
    learning_rate=0.05,
    num_leaves=63,
    min_data_in_leaf=50,
    feature_fraction=0.7,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=5,
    num_threads=int(os.environ.get("THREADS", "4")),
    verbose=-1,
    lambdarank_truncation_level=300,
    max_bin=127,
)
ml = lgb.train(P, lgb.Dataset(XA, yA, group=np.unique(fA, return_counts=True)[1]), 300)


def override(base, split, K, g):
    L = np.load(f"{D}/leak/{split}_X.npy")
    m = L[:, 0] > 0
    s = base.copy()
    if m.any():
        pr = ml.predict(
            np.concatenate([np.load(f"{D}/feat/{split}_v1_X.npy")[m], L[m]], 1)
        )
        import pandas as pd

        z = (
            pd.Series(pr)
            .groupby(K[m, 0])
            .transform(lambda x: (x - x.mean()) / (x.std() + 1e-9))
            .to_numpy()
        )
        s[m] = z + 0.1 * base[m]
    return s, m


sv, mv = override(bv, "val", Kv, gv)
st, mt = override(bt, "test", Kt, gt)
nfin = rp("final (future override)", sv)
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
            "l2": l2,
            "val_stack_all": round(float(nb.mean()), 4),
            "val_stack_clean": round(float(nb[clean].mean()), 4),
            "val_final_all": round(float(nfin.mean()), 4),
            "val_final_clean": round(float(nfin[clean].mean()), 4),
            "test_future_feeds": int(len(np.unique(Kt[mt, 0]))),
        }
    ),
    flush=True,
)
