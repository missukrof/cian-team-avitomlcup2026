# Linear listwise stacker on val (5-fold CV by feed): NN heads of several runs + GBDT OOF + within-feed normalised raw features.
import sys, os, json, time

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, torch

torch.set_num_threads(int(os.environ.get("THREADS", "4")))
W = "work/fresh_1113"
D = W + "/data"
t0 = time.time()
runs = sys.argv[1].split(",")
FE = os.environ.get(
    "FEATS", "v1_X,covis2,ist2,prev,cf,svd64,f5dyn,pte,cfrec,prev2"
).split(",")
Kv = np.load(f"{D}/feat/val_v1_K.npy")
yv = Kv[:, 2].astype(np.float64)
fv = Kv[:, 0]
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")
start = np.r_[0, np.flatnonzero(np.diff(fv)) + 1]
cnt = np.diff(np.r_[start, len(fv)])
nf = len(start)
inv = np.repeat(np.arange(nf), cnt)


def ndcg(score):
    order = np.lexsort((yv, -score, inv))
    ys = yv[order]
    rank = np.arange(len(inv)) - np.repeat(start, cnt)
    disc = 1 / np.log2(rank + 2)
    dcg = np.bincount(inv, weights=ys * disc, minlength=nf)
    npos = np.bincount(inv, weights=ys, minlength=nf).astype(int)
    cd = np.r_[0, np.cumsum(1 / np.log2(np.arange(1, 400) + 1))]
    return np.where(npos > 0, dcg / np.maximum(cd[npos], 1e-9), 1.0)


def rp(name, s):
    n = ndcg(s)
    print(f"{name}: all {n.mean():.4f} clean {n[clean].mean():.4f}", flush=True)
    return n


def fz(X):
    X = np.asarray(X, dtype=np.float64)
    X = X.reshape(len(X), -1)
    mu = np.add.reduceat(X, start, axis=0) / cnt[:, None]
    d = X - mu[inv]
    sd = np.sqrt(np.add.reduceat(d * d, start, axis=0) / cnt[:, None])
    return (d / (sd[inv] + 1e-6)).astype(np.float32)


def frank(X):
    X = np.asarray(X, dtype=np.float64).reshape(len(X), -1)
    out = np.zeros(X.shape, np.float32)
    for j in range(X.shape[1]):
        o = np.lexsort((X[:, j], inv))
        r = np.empty(len(o))
        r[o] = np.arange(len(o)) - np.repeat(start, cnt)
        out[:, j] = r / np.maximum(cnt[inv] - 1, 1) - 0.5
    return out


S = []
sn = []
for rn in runs:
    name, tag = (rn.split(":") + ["best"])[:2]
    P = np.load(f"{W}/runs/{name}/val_pred_{tag}.npy").astype(np.float64)
    S += [P[:, 0], P[:, 1]]
    sn += [f"{rn}.c", f"{rn}.p"]
S = fz(np.stack(S, 1))
ens = fz(
    sum(
        fz(
            np.load(
                f"{W}/runs/{(rn.split(':') + ['best'])[0]}/val_pred_{(rn.split(':') + ['best'])[1]}.npy"
            ).astype(np.float64)
            @ np.array([1.0, 0.25])
        )
        for rn in runs
    )
)[:, 0]
rp("equal-weight NN ensemble (c+0.25p)", ens)
g = fz(np.load(f"{D}/feat/oof_as2_{'_'.join(FE)}.npy"))[:, 0]
for w in [0.7, 0.8]:
    rp(f"z-blend w_nn={w}", w * ens + (1 - w) * g)
Xs = []
for n in FE:
    a = np.load(f"{D}/feat/val_{n}.npy").astype(np.float32)
    a = a[:, :16] if n == "cf" else a
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    Xs.append(a)
X = np.concatenate(Xs, 1)
X = np.sign(X) * np.log1p(np.abs(X))
Z = fz(X)
keep = Z.std(0) > 1e-3
Z = Z[:, keep]
print(
    "features", X.shape[1], "kept", int(keep.sum()), round(time.time() - t0), flush=True
)
R = (
    frank(X[:, keep])
    if os.environ.get("RANK", "1") == "1"
    else np.zeros((len(X), 0), np.float32)
)
print("ranks done", round(time.time() - t0), flush=True)
uf = np.unique(fv)
r = np.random.default_rng(0)
fo_ = dict(zip(uf, r.integers(0, 5, len(uf))))
fo = np.array([fo_[f] for f in fv])
ffold = fo[start]
yt = torch.from_numpy(yv).float()
invt = torch.from_numpy(inv).long()
npos = torch.zeros(nf).index_add_(0, invt, yt)


def fit(Xa, l2, mask_rows, iters=150, init=None):
    Xt = torch.from_numpy(Xa)
    b = (
        torch.zeros(Xa.shape[1], requires_grad=True)
        if init is None
        else torch.tensor(init, dtype=torch.float32, requires_grad=True)
    )
    opt = torch.optim.LBFGS(
        [b], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe"
    )
    mr = torch.from_numpy(mask_rows)
    fm = torch.zeros(nf).index_add_(0, invt, mr.float()) > 0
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
        loss = -(ll * fm).sum() / nfm + l2 * (b[pen:] ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return b.detach().numpy()


def cv(name, Xa, l2, npen):
    global pen
    pen = npen
    oof = np.zeros(len(yv))
    for k in range(5):
        b = fit(Xa, l2, fo != k)
        oof[fo == k] = Xa[fo == k] @ b
    n = rp(f"{name} l2={l2}", oof)
    return oof, n


A0 = np.concatenate([S], 1)
o1, _ = cv("lin: NN heads", A0, 0.0, A0.shape[1])
A1 = np.concatenate([S, g[:, None]], 1)
o2, _ = cv("lin: NN heads + GBDT oof", A1, 0.0, A1.shape[1])
b = fit(A1, 0.0, np.ones(len(yv), bool))
print(
    "weights:", {n_: round(float(x), 3) for n_, x in zip(sn + ["gbdt"], b)}, flush=True
)
for l2 in [1e-3, 1e-2]:
    A2 = np.concatenate([S, g[:, None], Z], 1)
    o3, _ = cv("lin: NN heads + GBDT + z-features", A2, l2, A1.shape[1])
    if R.shape[1]:
        A3 = np.concatenate([S, g[:, None], Z, R], 1)
        o4, _ = cv("lin: NN heads + GBDT + z + rank features", A3, l2, A1.shape[1])
np.save(f"{D}/feat/oof_linstack.npy", o3)
print("done", round(time.time() - t0), flush=True)
