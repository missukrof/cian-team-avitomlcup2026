# Linear listwise probe on val (5-fold CV, GPU L-BFGS): NN head scores + GBDT OOF + z-features + penultimate representations of selected nets.
# usage: python src/linprobe.py <runs for head scores> <pen nets run:tag,...|none> [l2p grid]
import sys, os, json, time

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, torch

W = "work/fresh_1113"
D = W + "/data"
runs = sys.argv[1].split(",")
pens = [] if sys.argv[2] == "none" else sys.argv[2].split(",")
L2P = [
    float(x)
    for x in (sys.argv[3] if len(sys.argv) > 3 else "0.01,0.03,0.1,0.3").split(",")
]
L2F = float(os.environ.get("L2F", "0.03"))
dev = "cuda"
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


def rp(name, s, ref=None):
    n = ndcg(s)
    extra = (
        ""
        if ref is None
        else f"  delta {(n - ref).mean():+.4f} ± {(n - ref).std() / np.sqrt(len(n)):.4f}"
    )
    print(f"{name}: all {n.mean():.4f} clean {n[clean].mean():.4f}{extra}", flush=True)
    return n


S = []
for rn in runs:
    name, tag = (rn.split(":") + ["best"])[:2]
    P = np.load(f"{W}/runs/{name}/val_pred_{tag}.npy").astype(np.float64)
    S += [P[:, 0], P[:, 1]]
S = fz(np.stack(S, 1))
g = fz(np.load(f"{D}/feat/oof_as2_{'_'.join(FE)}.npy"))
ps = []
for n in FE:
    a = np.load(f"{D}/feat/val_{n}.npy").astype(np.float32)
    a = a[:, :16] if n == "cf" else a
    ps.append(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0))
X = np.concatenate(ps, 1)
Z = fz(np.sign(X) * np.log1p(np.abs(X)))
Z = Z[:, Z.std(0) > 1e-3]


def pen(rt):
    name, tag = rt.split(":")
    h = np.load(f"{W}/runs/{name}/pen_val_{tag}.npy").astype(np.float32)
    mu = np.add.reduceat(h, start, axis=0) / cnt[:, None]
    h -= mu[inv]
    h /= h.std(0) + 1e-6
    return h


PEN = [pen(rt) for rt in pens]
print(
    "loaded: heads",
    S.shape[1],
    "z-feats",
    Z.shape[1],
    "pen dims",
    [p.shape[1] for p in PEN],
    round(time.time() - t0),
    flush=True,
)
uf = np.unique(f)
r = np.random.default_rng(0)
fo_ = dict(zip(uf, r.integers(0, 5, len(uf))))
fo = np.array([fo_[x] for x in f])
yt = torch.from_numpy(yv).float().to(dev)
invt = torch.from_numpy(inv).long().to(dev)
npos = torch.zeros(nf, device=dev).index_add_(0, invt, yt)
fot = torch.from_numpy(fo[start]).to(dev)


def fit(Xt, pen_vec, fm, iters=200):
    b = torch.zeros(Xt.shape[1], device=dev, requires_grad=True)
    opt = torch.optim.LBFGS(
        [b], lr=1.0, max_iter=iters, history_size=30, line_search_fn="strong_wolfe"
    )
    nfm = fm.sum()

    def closure():
        opt.zero_grad()
        s = Xt @ b
        mx = torch.full((nf,), -1e9, device=dev).scatter_reduce(
            0, invt, s, reduce="amax", include_self=True
        )
        lse = (
            torch.log(
                torch.zeros(nf, device=dev).index_add_(0, invt, torch.exp(s - mx[invt]))
            )
            + mx
        )
        ll = torch.zeros(nf, device=dev).index_add_(
            0, invt, yt * (s - lse[invt])
        ) / npos.clamp(min=1)
        loss = -(ll * fm).sum() / nfm + (pen_vec * b * b).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return b.detach()


def cv(name, blocks, l2s, ref=None):
    Xt = torch.from_numpy(np.concatenate(blocks, 1)).to(dev)
    pv = torch.cat(
        [torch.full((b_.shape[1],), l, device=dev) for b_, l in zip(blocks, l2s)]
    )
    oof = torch.zeros(len(yv), device=dev)
    for k in range(5):
        b = fit(Xt, pv, (fot != k).float())
        m = torch.from_numpy(fo == k).to(dev)
        oof[m] = Xt[m] @ b
    del Xt
    torch.cuda.empty_cache()
    o = oof.cpu().numpy().astype(np.float64)
    return o, rp(name, o, ref)


o0, n0 = cv("stack: heads + GBDT + z-features", [S, g, Z], [0, 0, L2F])
np.save(f"{D}/feat/oof_probe_base.npy", o0)
best = (n0[clean].mean(), None, None)
for i in range(1, len(PEN) + 1):
    for l2 in L2P:
        o, n = cv(
            f"  + pen of {pens[:i]} l2p={l2}",
            [S, g, Z] + PEN[:i],
            [0, 0, L2F] + [l2] * i,
            n0,
        )
        if n[clean].mean() > best[0]:
            best = (n[clean].mean(), (i, l2), o)
if len(PEN) > 1:
    for j in range(1, len(PEN)):
        o, n = cv(
            f"  + pen of only {pens[j]} l2p={L2P[len(L2P) // 2]}",
            [S, g, Z, PEN[j]],
            [0, 0, L2F, L2P[len(L2P) // 2]],
            n0,
        )
print("best", best[0], best[1])
if best[2] is not None:
    np.save(f"{D}/feat/oof_probe_best.npy", best[2])
print("done", round(time.time() - t0), flush=True)
