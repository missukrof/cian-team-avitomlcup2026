# Submission builder v4: robust linear listwise stacker. Columns: equal-weight NN ensemble (free), val-GBDT (free), individual NN heads (ridge l2h -> shrinks to equal weights),
# within-feed z-features (ridge l2z). Reports random 5-fold CV and day-split CV (fit on one val day, predict the other). Then future-feed override.
# assemble5 = assemble4 + HIS=1: Kirill's base u4749_s42_h47w3_h49w3 (val OOF val_corr / test parquet mapped to my rows) as a free column (allowed 16.11).
# usage: L2H=0.3 L2Z=1.0 THREADS=6 python src/assemble4.py <out_name> <run1[:tag],run2,...>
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
L2H = float(os.environ.get("L2H", "0.3"))
L2Z = float(os.environ.get("L2Z", "1.0"))
USEG = os.environ.get("GBDT", "1") == "1"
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


def eq(split, g):
    return g.fz(
        sum(
            g.fz(
                np.load(
                    f"{W}/runs/{(rn.split(':') + ['best'])[0]}/{split}_pred_{(rn.split(':') + ['best'])[1]}.npy"
                ).astype(np.float64)
                @ np.array([1.0, 0.25])
            )
            for rn in runs
        )
    )


Ev = eq("val", gv)
Et = eq("test", gt)
rp("equal-weight NN ensemble", Ev[:, 0].astype(np.float64))
tag_ = "_".join(FE)
gov = gv.fz(np.load(f"{D}/feat/oof_as2_{tag_}.npy"))
got = gt.fz(np.load(f"{D}/feat/test_as2_{tag_}.npy"))
rp("z-blend 0.8/0.2", 0.8 * Ev[:, 0] + 0.2 * gov[:, 0])
Zv = feats("val", gv)
Zt = feats("test", gt)
keep = (Zv.std(0) > 1e-3) & (Zt.std(0) > 1e-3)
Zv = Zv[:, keep]
Zt = Zt[:, keep]
print("z-features", int(keep.sum()), round(time.time() - t0), flush=True)
uf = np.unique(Kv[:, 0])
r = np.random.default_rng(0)
fo_ = dict(zip(uf, r.integers(0, 5, len(uf))))
fo5 = np.array([fo_[f] for f in uf])
ts = np.load(f"{D}/val/ts.npy").astype(np.int64)
day = (ts + 3 * 3600) // 86400
fod = (day > np.sort(np.unique(day))[0] + 1).astype(int)
yt_ = torch.from_numpy(yv).float()
invt = torch.from_numpy(gv.inv).long()
nf = gv.nf
npos = torch.zeros(nf).index_add_(0, invt, yt_)


def fit(Xa, pv, fm, iters=200):
    Xt_ = torch.from_numpy(Xa)
    b = torch.zeros(Xa.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS(
        [b], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe"
    )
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
        loss = -(ll * fm).sum() / nfm + (pv * b * b).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return b.detach().numpy()


HIS = os.environ.get("HIS", "0") == "1"
if HIS:
    Hv_ = gv.fz(
        np.load(
            "work/avito_claude/research_claude/lastfeed/u4749_s42_h47w3_h49w3_val_corr.npy"
        )
    )
    Ht_ = gt.fz(np.load(f"{D}/feat/test_his_base.npy"))


def blocks(E, g, S, Z):
    his = [Hv_ if len(E) == len(yv) else Ht_] if HIS else []
    return np.concatenate([E] + ([g] if USEG else []) + his + [S, Z], 1)


pv = torch.cat(
    [
        torch.zeros(1 + (1 if USEG else 0) + (1 if HIS else 0)),
        torch.full((nS,), L2H),
        torch.full((Zv.shape[1],), L2Z),
    ]
)
Av = blocks(Ev, gov, Sv, Zv)
At = blocks(Et, got, St, Zt)


def cv(fo, Xa):
    oof = np.zeros(len(yv))
    for k in np.unique(fo):
        b = fit(Xa, pv, torch.from_numpy((fo != k).astype(np.float32)))
        m = fo[gv.inv] == k
        oof[m] = Xa[m] @ b
    return oof


bv = cv(fo5, Av)
nb = rp(f"robust stack l2h={L2H} l2z={L2Z} gbdt={USEG}, random 5-fold", bv)
gd = f"{D}/feat/oof_gbdt_day2.npy"
if os.path.exists(gd):
    od = cv(fod, blocks(Ev, np.load(gd) if USEG else gov, Sv, Zv))
    nd_ = rp("  same, day-split (fit on one val day, predict the other)", od)
b = fit(Av, pv, torch.ones(nf))
bt = At @ b
l2 = L2Z
print(
    "weights: ensemble",
    round(float(b[0]), 3),
    "gbdt",
    round(float(b[1]), 3) if USEG else None,
    "his",
    round(float(b[1 + int(USEG)]), 3) if HIS else None,
    "| heads (deviation from equal):",
    np.round(b[1 + int(USEG) + int(HIS) : 1 + int(USEG) + int(HIS) + nS], 3).tolist(),
    flush=True,
)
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
