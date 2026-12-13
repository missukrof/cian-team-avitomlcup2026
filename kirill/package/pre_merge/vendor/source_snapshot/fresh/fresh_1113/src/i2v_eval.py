# Evaluate item2vec embeddings on val: similarity of candidates to the user's history (single features + GBDT-CV gain + gain over the NN ensemble).
import sys, os, json, time

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, lightgbm as lgb, warnings

warnings.filterwarnings("ignore")
W = "work/fresh_1113"
D = W + "/data"
NAME = sys.argv[1]
t0 = time.time()
T = int(os.environ.get("THREADS", "6"))
E = np.load(f"{D}/i2v/{NAME}.npy", mmap_mode="r")
has = np.load(f"{D}/i2v/{NAME}_has.npy")


def feats(split):
    M = np.load(f"{D}/{split}/M.npy").astype(np.int64)
    H = np.load(f"{D}/{split}/H.npy").astype(np.int64)
    coff = np.r_[0, np.cumsum(M)]
    hoff = np.r_[0, np.cumsum(H)]
    ct = np.load(f"{D}/i2v/{split}_ctok.npy").astype(np.int64)
    ht = np.load(f"{D}/i2v/{split}_tok.npy").astype(np.int64)
    ct = np.where((ct >= 0) & has[np.maximum(ct, 0)], ct, -1)
    ht = np.where((ht >= 0) & has[np.maximum(ht, 0)], ht, -1)
    uq = np.unique(np.r_[ct[ct >= 0], ht[ht >= 0]])
    Eu = np.asarray(E[uq]).astype(np.float32)
    cti = np.searchsorted(uq, np.maximum(ct, 0))
    hti = np.searchsorted(uq, np.maximum(ht, 0))
    F = np.zeros((len(ct), 9), np.float32)
    for i in range(len(M)):
        a, b = coff[i], coff[i + 1]
        ha, hb = hoff[i], hoff[i + 1]
        cv = ct[a:b] >= 0
        hv = ht[ha:hb] >= 0
        F[a:b, 0] = cv
        F[a:b, 1] = hv.sum() / max(hb - ha, 1)
        if not cv.any() or not hv.any():
            continue
        C = Eu[cti[a:b][cv]]
        Hh = Eu[hti[ha:hb][hv]]
        S = C @ Hh.T
        hp = np.flatnonzero(hv)
        w = 0.95**hp
        ss = np.sort(S, 1)[:, ::-1]
        r = np.flatnonzero(cv) + a
        F[r, 2] = ss[:, 0]
        F[r, 3] = S.mean(1)
        F[r, 4] = ss[:, :3].mean(1)
        F[r, 5] = (S * w).sum(1) / w.sum()
        F[r, 6] = S[:, : min(10, S.shape[1])].max(1)
        F[r, 7] = (S > 0.5).sum(1)
        F[r, 8] = (S > 0.7).sum(1)
    return F


Fv = feats("val")
np.save(f"{D}/feat/val_i2v_{NAME}.npy", Fv)
print(
    "val feats",
    Fv.shape,
    "cand coverage",
    Fv[:, 0].mean().round(3),
    "hist coverage",
    Fv[:, 1].mean().round(3),
    round(time.time() - t0),
    flush=True,
)
Kv = np.load(f"{D}/feat/val_v1_K.npy")
yv = Kv[:, 2].astype(np.float64)
fv = Kv[:, 0]
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")
assert (np.load(f"{D}/val/c_item_id.npy") == Kv[:, 1]).all()


def ndcg(score):
    order = np.lexsort((yv, -score, fv))
    ys = yv[order]
    f = fv[order]
    start = np.r_[0, np.flatnonzero(np.diff(f)) + 1]
    cnt = np.diff(np.r_[start, len(f)])
    rank = np.arange(len(f)) - np.repeat(start, cnt)
    disc = 1 / np.log2(rank + 2)
    uf, inv = np.unique(f, return_inverse=True)
    nf = len(uf)
    dcg = np.bincount(inv, weights=ys * disc, minlength=nf)
    npos = np.bincount(inv, weights=ys, minlength=nf).astype(int)
    cd = np.r_[0, np.cumsum(1 / np.log2(np.arange(1, 400) + 1))]
    return np.where(npos > 0, dcg / np.maximum(cd[npos], 1e-9), 1.0)


names = ["has", "hcov", "smax", "smean", "top3", "sdec", "smax10", "cnt05", "cnt07"]
for j, n in enumerate(names):
    print(f"single {n}: {ndcg(Fv[:, j].astype(np.float64)).mean():.4f}", flush=True)
cov = Fv[:, 0] > 0
print("CTR with vector", yv[cov].mean().round(4), "without", yv[~cov].mean().round(4))
q = np.quantile(Fv[cov, 2], [0.5, 0.8, 0.9, 0.95, 0.99])
print(
    "CTR by smax quantile bucket:",
    [round(float(yv[cov][(Fv[cov, 2] > lo)].mean()), 4) for lo in q],
    flush=True,
)
import pandas as pd


def fz(x):
    s = pd.Series(np.asarray(x, dtype=np.float64))
    g = s.groupby(fv)
    return ((s - g.transform("mean")) / (g.transform("std") + 1e-9)).to_numpy()


FE = "v1_X,covis2,ist2,prev,cf,svd64,f5dyn,pte,cfrec,prev2".split(",")
X0 = np.concatenate(
    [
        (lambda a: a[:, :16] if n == "cf" else a)(
            np.load(f"{D}/feat/val_{n}.npy").astype(np.float32)
        )
        for n in FE
    ],
    1,
)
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
uf = np.unique(fv)
r = np.random.default_rng(0)
fo_ = dict(zip(uf, r.integers(0, 5, len(uf))))
fo = np.array([fo_[f] for f in fv])


def cv(X):
    oof = np.zeros(len(yv))
    for k in range(5):
        tr_ = fo != k
        m = lgb.train(
            P,
            lgb.Dataset(
                X[tr_], yv[tr_], group=np.unique(fv[tr_], return_counts=True)[1]
            ),
            1000,
        )
        oof[fo == k] = m.predict(X[fo == k])
    return oof


o0 = np.load(f"{D}/feat/oof_as2_{'_'.join(FE)}.npy")
n0 = ndcg(o0)
print(f"GBDT base: all {n0.mean():.4f} clean {n0[clean].mean():.4f}", flush=True)
Zi = np.concatenate([Fv, np.stack([fz(Fv[:, j]) for j in (2, 4, 5)], 1)], 1)
o1 = cv(np.concatenate([X0, Zi], 1))
n1 = ndcg(o1)
d = n1 - n0
print(
    f"GBDT + i2v: all {n1.mean():.4f} clean {n1[clean].mean():.4f}  delta {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}",
    flush=True,
)
np.save(f"{D}/feat/oof_i2v_{NAME}.npy", o1)
runs = "full_l:best,full_o:ema,full_m:best,full_h:best,full_l:best".split(",")
nv = 0
for rn in runs:
    nm, tg = rn.split(":")
    Pv = np.load(f"{W}/runs/{nm}/val_pred_{tg}.npy").astype(np.float64)
    nv = nv + fz(Pv[:, 0] + 0.25 * Pv[:, 1])
nv = fz(nv)
for w in [0.7, 0.8]:
    a = ndcg(w * nv + (1 - w) * fz(o0))
    b = ndcg(w * nv + (1 - w) * fz(o1))
    print(
        f"blend w_nn={w}: base clean {a[clean].mean():.4f} -> with i2v {b[clean].mean():.4f}  delta {(b - a).mean():+.4f} ± {(b - a).std() / np.sqrt(len(a)):.4f}",
        flush=True,
    )
print("done", round(time.time() - t0), flush=True)
