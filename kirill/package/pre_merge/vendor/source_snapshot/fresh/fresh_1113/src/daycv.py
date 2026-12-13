# Does the val-fitted stack transfer across days? Compare random-fold CV with day-split CV (fit on Sep 22 -> predict Sep 24 and back),
# with a random 2-fold control of the same training size.
import sys, os, json, time

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, lightgbm as lgb, torch, warnings

warnings.filterwarnings("ignore")
T = int(os.environ.get("THREADS", "5"))
torch.set_num_threads(T)
W = "work/fresh_1113"
D = W + "/data"
runs = sys.argv[1].split(",")
t0 = time.time()
FE = "v1_X,covis2,ist2,prev,cf,svd64,f5dyn,pte,cfrec,prev2".split(",")
Kv = np.load(f"{D}/feat/val_v1_K.npy")
yv = Kv[:, 2].astype(np.float64)
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")
f = Kv[:, 0]
start = np.r_[0, np.flatnonzero(np.diff(f)) + 1]
cnt = np.diff(np.r_[start, len(f)])
nf = len(start)
inv = np.repeat(np.arange(nf), cnt)


def fz(X):
    X = np.asarray(X, dtype=np.float64)
    X = X.reshape(len(X), -1)
    mu = np.add.reduceat(X, start, axis=0) / cnt[:, None]
    d = X - mu[inv]
    sd = np.sqrt(np.add.reduceat(d * d, start, axis=0) / cnt[:, None])
    return (d / (sd[inv] + 1e-6)).astype(np.float32)


def ndcg(score):
    order = np.lexsort((yv, -score, inv))
    ys = yv[order]
    rank = np.arange(len(yv)) - np.repeat(start, cnt)
    disc = 1 / np.log2(rank + 2)
    dcg = np.bincount(inv, weights=ys * disc, minlength=nf)
    npos = np.bincount(inv, weights=ys, minlength=nf).astype(int)
    cd = np.r_[0, np.cumsum(1 / np.log2(np.arange(1, 400) + 1))]
    return np.where(npos > 0, dcg / np.maximum(cd[npos], 1e-9), 1.0)


ts = np.load(f"{D}/val/ts.npy").astype(np.int64)
day = (ts + 3 * 3600) // 86400
d0 = np.sort(np.unique(day))
dayfold = (day > d0[0] + 1).astype(int)
print("feeds per day fold", np.bincount(dayfold), flush=True)
rng = np.random.default_rng(0)
r5 = rng.integers(0, 5, nf)
r2 = rng.integers(0, 2, nf)
FOLDS = {"random5": r5, "random2": r2, "day2": dayfold}
S = []
for rn in runs:
    name, tag = (rn.split(":") + ["best"])[:2]
    P = np.load(f"{W}/runs/{name}/val_pred_{tag}.npy").astype(np.float64)
    S += [P[:, 0], P[:, 1]]
S = fz(np.stack(S, 1))
ens = fz(sum(S[:, 2 * i] + 0 for i in range(len(runs))))[:, 0]
ps = []
for n in FE:
    a = np.load(f"{D}/feat/val_{n}.npy").astype(np.float32)
    a = a[:, :16] if n == "cf" else a
    ps.append(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0))
X = np.concatenate(ps, 1)
Z = fz(np.sign(X) * np.log1p(np.abs(X)))
Z = Z[:, Z.std(0) > 1e-3]
P = dict(
    objective="lambdarank",
    learning_rate=0.02,
    num_leaves=31,
    min_data_in_leaf=200,
    feature_fraction=0.7,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=10,
    num_threads=T,
    verbose=-1,
    lambdarank_truncation_level=300,
    max_bin=127,
)
G = {}
for nm, fo in FOLDS.items():
    fr = fo[inv]
    o = np.zeros(len(yv))
    for k in np.unique(fo):
        tr = fr != k
        m = lgb.train(P, lgb.Dataset(X[tr], yv[tr], group=cnt[fo != k]), 1000)
        o[~tr] = m.predict(X[~tr])
    G[nm] = fz(o)
    n = ndcg(o)
    print(
        f"GBDT alone, {nm}: all {n.mean():.4f} clean {n[clean].mean():.4f} | by day fold {[round(float(n[dayfold == j].mean()), 4) for j in (0, 1)]}",
        round(time.time() - t0),
        flush=True,
    )
yt = torch.from_numpy(yv).float()
invt = torch.from_numpy(inv).long()
npos = torch.zeros(nf).index_add_(0, invt, yt)


def fit(Xt, pv, fm, iters=150):
    b = torch.zeros(Xt.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS(
        [b], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe"
    )
    nfm = fm.sum()

    def closure():
        opt.zero_grad()
        s = Xt @ b
        mx = torch.full((nf,), -1e9).scatter_reduce(
            0, invt, s, reduce="amax", include_self=True
        )
        lse = (
            torch.log(torch.zeros(nf).index_add_(0, invt, torch.exp(s - mx[invt]))) + mx
        )
        ll = torch.zeros(nf).index_add_(0, invt, yt * (s - lse[invt])) / npos.clamp(
            min=1
        )
        loss = -(ll * fm).sum() / nfm + (pv * b * b).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return b.detach()


def cv(blocks, l2s, fo):
    Xt = torch.from_numpy(np.concatenate(blocks, 1))
    pv = torch.cat([torch.full((b_.shape[1],), float(l)) for b_, l in zip(blocks, l2s)])
    oof = torch.zeros(len(yv))
    fot = torch.from_numpy(fo)
    for k in np.unique(fo):
        b = fit(Xt, pv, (fot != k).float())
        m = torch.from_numpy(fo[inv] == k)
        oof[m] = Xt[m] @ b
    return ndcg(oof.numpy().astype(np.float64))


n = ndcg(ens.astype(np.float64))
print(
    f"equal-weight heads (no fitting): all {n.mean():.4f} clean {n[clean].mean():.4f}",
    flush=True,
)
for nm, fo in FOLDS.items():
    g = G[nm]
    res = [("heads", cv([S], [0], fo)), ("heads+GBDT", cv([S, g], [0, 0], fo))]
    for l2 in (0.03, 0.1, 0.3, 1.0):
        res.append((f"heads+GBDT+zfeat l2={l2}", cv([S, g, Z], [0, 0, l2], fo)))
    for l2 in (0.1, 1.0):
        res.append((f"heads+zfeat (no GBDT) l2={l2}", cv([S, Z], [0, l2], fo)))
    for tag_, n in res:
        print(
            f"[{nm}] {tag_}: all {n.mean():.4f} clean {n[clean].mean():.4f}", flush=True
        )
    print(round(time.time() - t0), flush=True)
print("done", flush=True)
