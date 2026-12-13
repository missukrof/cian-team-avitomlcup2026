# Joint listwise stacker on val: my columns (equal-weight NN ensemble, val-GBDT, NN heads, z-features) + Kirill's base (u4749_s42_h47w3_h49w3, OOF val_corr)
# + gated terms D*gate where D = zHis - zMyEns and gates = within-feed z-features and feed-level features (who to trust where). Random 5-fold and day-split CV.
# usage: L2H=1 L2Z=1 L2I=3 THREADS=8 python src/joint2.py <run1,run2,...>
import sys, os, json, time

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, torch, warnings

warnings.filterwarnings("ignore")
torch.set_num_threads(int(os.environ.get("THREADS", "4")))
W = "work/fresh_1113"
D = W + "/data"
KA = "work/avito_claude/research_claude"
runs = sys.argv[1].split(",")
t0 = time.time()
FE = "v1_X,covis2,ist2,prev,cf,svd64,f5dyn,pte,cfrec,prev2".split(",")
L2H = float(os.environ.get("L2H", "1"))
L2Z = float(os.environ.get("L2Z", "1"))
L2I = float(os.environ.get("L2I", "3"))
Kv = np.load(f"{D}/feat/val_v1_K.npy")
yv = Kv[:, 2].astype(np.float64)
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy").astype(bool)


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


def ndcg(score):
    order = np.lexsort((yv, -score, gv.inv))
    ys = yv[order]
    rank = np.arange(len(yv)) - np.repeat(gv.start, gv.cnt)
    disc = 1 / np.log2(rank + 2)
    dcg = np.bincount(gv.inv, weights=ys * disc, minlength=gv.nf)
    npos = np.bincount(gv.inv, weights=ys, minlength=gv.nf).astype(int)
    cd = np.r_[0, np.cumsum(1 / np.log2(np.arange(1, 400) + 1))]
    return np.where(npos > 0, dcg / np.maximum(cd[npos], 1e-9), 1.0)


ts = np.load(f"{D}/val/ts.npy").astype(np.int64)
day = (ts + 3 * 3600) // 86400
d0 = np.sort(np.unique(day))[0]
fod = (day > d0 + 1).astype(int)


def rp(name, s, ref=None):
    n = ndcg(s)
    r = f"{name}: clean {n[clean].mean():.5f} | d22 {n[clean & (fod == 0)].mean():.5f} d24 {n[clean & (fod == 1)].mean():.5f}"
    if ref is not None:
        x = (n - ref)[clean]
        r += f" | gain {x.mean():+.5f} se {x.std(ddof=1) / np.sqrt(len(x)):.5f}"
    print(r, flush=True)
    return n


S = []
for rn in runs:
    name, tag = (rn.split(":") + ["best"])[:2]
    P = np.load(f"{W}/runs/{name}/val_pred_{tag}.npy").astype(np.float64)
    S += [P[:, 0], P[:, 1]]
Sv = gv.fz(np.stack(S, 1))
nS = Sv.shape[1]
Ev = gv.fz(
    sum(
        gv.fz(
            np.load(
                f"{W}/runs/{(rn.split(':') + ['best'])[0]}/val_pred_{(rn.split(':') + ['best'])[1]}.npy"
            ).astype(np.float64)
            @ np.array([1.0, 0.25])
        )
        for rn in runs
    )
)
tag_ = "_".join(FE)
gov = gv.fz(np.load(f"{D}/feat/oof_as2_{tag_}.npy"))
god = gv.fz(np.load(f"{D}/feat/oof_gbdt_day2.npy"))
Hv = gv.fz(np.load(f"{KA}/lastfeed/u4749_s42_h47w3_h49w3_val_corr.npy"))
Av = gv.fz(Hv[:, 0] + 0.2 * gov[:, 0])
ps = []
for n in FE:
    a = np.load(f"{D}/feat/val_{n}.npy").astype(np.float32)
    a = a[:, :16] if n == "cf" else a
    ps.append(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0))
Xr = np.concatenate(ps, 1)
Zv = gv.fz(np.sign(Xr) * np.log1p(np.abs(Xr)))
keep = Zv.std(0) > 1e-3
Zv = Zv[:, keep]
Xr = Xr[:, keep]
# feed-level gates: log M, log history length, feed means of raw (signed-log) features; standardized across feeds
Hl = np.load(f"{D}/val/H.npy").astype(np.float64)
Ml = gv.cnt.astype(np.float64)
Xs = np.sign(Xr) * np.log1p(np.abs(Xr))
fm = np.add.reduceat(Xs.astype(np.float64), gv.start, axis=0) / gv.cnt[:, None]
Fg = np.concatenate([np.log1p(Ml)[:, None], np.log1p(Hl)[:, None], fm], 1)
Fg = (Fg - Fg.mean(0)) / (Fg.std(0) + 1e-6)
Fg = Fg[:, Fg.std(0) > 1e-3]
print(
    "z-features",
    Zv.shape[1],
    "feed gates",
    Fg.shape[1],
    round(time.time() - t0),
    flush=True,
)
uf = np.arange(gv.nf)
r = np.random.default_rng(0)
fo5 = r.integers(0, 5, gv.nf)
yt_ = torch.from_numpy(yv).float()
invt = torch.from_numpy(gv.inv).long()
nf = gv.nf
npos = torch.zeros(nf).index_add_(0, invt, yt_)


def fit(Xa, pv, fmk, iters=300):
    Xt_ = torch.from_numpy(Xa)
    b = torch.zeros(Xa.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS(
        [b], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe"
    )
    nfm = fmk.sum()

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
        loss = -(ll * fmk).sum() / nfm + (pv * b * b).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return b.detach().numpy()


def cv(fo, Xa, pv):
    oof = np.zeros(len(yv))
    for k in np.unique(fo):
        b = fit(Xa, pv, torch.from_numpy((fo != k).astype(np.float32)))
        m = fo[gv.inv] == k
        oof[m] = Xa[m] @ b
    return oof


def run(nm, cols, pens, ref):
    pv = torch.cat([torch.full((c.shape[1],), p) for c, p in zip(cols, pens)])
    for fo, fn in [(fo5, "rand5"), (fod, "day")]:
        cols_ = [god if (c is gov and fn == "day") else c for c in cols]
        Xa = np.concatenate(cols_, 1).astype(np.float32)
        rp(f"{nm} [{fn}]", cv(fo, Xa, pv), ref)


nA = rp("his A (base+0.2 gbdt)", Av[:, 0].astype(np.float64))
nH = rp("his base", Hv[:, 0].astype(np.float64))
mine = [Ev, gov, Sv, Zv]
mp = [0.0, 0.0, L2H, L2Z]
run("my stack alone", mine, mp, nA)
for w in [0.35, 0.5]:
    ms = np.load(f"{W}/subs/sub_v18b_val.npy")
    rp(f"plain A+sub_v18b w{w}", (1 - w) * Av[:, 0] + w * gv.fz(ms)[:, 0], nA)
run("joint: mine + his (free)", mine + [Hv], mp + [0.0], nA)
Dd = (Hv[:, 0] - Ev[:, 0])[:, None]
run(f"joint + D*zfeat (l2i {L2I})", mine + [Hv, Dd * Zv], mp + [0.0, L2I], nA)
run(
    f"joint + D*zfeat + D*feedgate (l2i {L2I})",
    mine + [Hv, Dd * Zv, Dd * Fg[gv.inv].astype(np.float32)],
    mp + [0.0, L2I, L2I],
    nA,
)
print("done", round(time.time() - t0), flush=True)
