import os
import time
from pathlib import Path
import numpy as np

t0 = time.time()


def log(m):
    print(f'[{time.time() - t0:5.1f}s] {m}', flush=True)


C3 = Path(os.environ['CUP3_DATA_DIR'])
D = C3 / 'val'
E = np.memmap(C3 / 'emb_all.i8', dtype=np.int8, mode='r').reshape(-1, 128)
log(f'emb table: {E.shape}')

ce = np.load(D / 'c_eidx.npy').astype(np.int64)
ci = np.load(D / 'c_item.npy').astype(np.int64)
cc = np.load(D / 'c_cat.npy').astype(np.int64)
cf = np.load(D / 'c_f.npy').astype(np.float64)
hi = np.load(D / 'h_item.npy').astype(np.int64)
f4 = cf[:, 3]


u, first = np.unique(ci, return_index=True)
it_e, it_c, it_f4 = ce[first], cc[first], f4[first]
in_hist = np.isin(u, np.unique(hi))
ok = (it_e >= 0) & (it_c > 0)
u, it_e, it_c, it_f4, in_hist = u[ok], it_e[ok], it_c[ok], it_f4[ok], in_hist[ok]
log(f'items: {len(u):,} | in some val history: {100 * in_hist.mean():.1f}%')

q05, q50 = np.quantile(it_f4, [0.05, 0.5])
new = (it_f4 <= q05) & (~in_hist)
old = it_f4 >= q50
log(f'NEW (f4<=q05 & no hist): {new.sum():,} | OLD (f4>=median): {old.sum():,}')

rng = np.random.default_rng(0)


def take(mask, n):
    idx = np.flatnonzero(mask)
    return rng.choice(idx, size=min(n, len(idx)), replace=False)


tr = take(old, 60000)
rest_old = np.setdiff1d(np.flatnonzero(old), tr)
te_old = rng.choice(rest_old, size=20000, replace=False)
te_new = take(new, 20000)


def emb(idx):
    X = np.asarray(E[np.sort(it_e[idx])], dtype=np.float32)
    order = np.argsort(np.argsort(it_e[idx]))
    X = X[order]
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6)


Xtr, Xo, Xn = emb(tr), emb(te_old), emb(te_new)
ytr, yo, yn = it_c[tr], it_c[te_old], it_c[te_new]
log('embeddings loaded')


cats = np.unique(ytr)
C = np.stack([Xtr[ytr == k].mean(0) for k in cats])
C /= np.linalg.norm(C, axis=1, keepdims=True)


def acc_nc(X, y):
    return (cats[np.argmax(X @ C.T, 1)] == y).mean()


maj_o = np.bincount(yo).max() / len(yo)
maj_n = np.bincount(yn).max() / len(yn)
print(f'\n=== CATEGORY PROBE (centroids fit on OLD items) ===')
print(
    f'  nearest-centroid acc: OLD held-out = {100 * acc_nc(Xo, yo):.2f}% | NEW cold = {100 * acc_nc(Xn, yn):.2f}%  (majority baseline {100 * maj_o:.1f}% / {100 * maj_n:.1f}%)'
)
try:
    from sklearn.linear_model import LogisticRegression

    lr = LogisticRegression(max_iter=300, C=10.0, n_jobs=8).fit(Xtr, ytr)
    print(
        f'  logistic acc:         OLD held-out = {100 * lr.score(Xo, yo):.2f}% | NEW cold = {100 * lr.score(Xn, yn):.2f}%'
    )
except Exception as ex:
    print('  sklearn unavailable:', ex)


pool = np.vstack([Xo[:10000], Xn[:10000]])
ypool = np.concatenate([yo[:10000], yn[:10000]])
isnew = np.r_[np.zeros(10000), np.ones(10000)].astype(bool)
S = pool @ pool.T
np.fill_diagonal(S, -9)
nn = np.argpartition(-S, 10, axis=1)[:, :10]
pur = (ypool[nn] == ypool[:, None]).mean(1)
print(f'\n=== kNN-10 CATEGORY PURITY (mixed pool 10k old + 10k new) ===')
print(
    f'  OLD: {100 * pur[~isnew].mean():.2f}% | NEW: {100 * pur[isnew].mean():.2f}% | share of NEW among neighbours of NEW: {100 * isnew[nn[isnew]].mean():.1f}% (50% = no age separation)'
)


for thr in [0.99, 0.97, 0.95]:
    m = S > thr
    rows = m.any(1)
    same_cat = (ypool[np.nonzero(m)[0]] == ypool[np.nonzero(m)[1]]).mean() if m.sum() else float('nan')
    print(
        f'  pairs cos>{thr}: items with a twin = {100 * rows.mean():.2f}% | twin same category = {100 * same_cat:.1f}%'
    )


no, nn_ = (
    np.linalg.norm(np.asarray(E[np.sort(it_e[te_old[:5000]])], np.float32), axis=1),
    np.linalg.norm(np.asarray(E[np.sort(it_e[te_new[:5000]])], np.float32), axis=1),
)
print(
    f'\n=== RAW int8 NORM === OLD mean {no.mean():.1f} sd {no.std():.1f} | NEW mean {nn_.mean():.1f} sd {nn_.std():.1f}'
)
print(
    f'  mean cos to own category centroid: OLD {np.mean(np.sum(Xo * C[np.searchsorted(cats, yo)], 1)):.3f} | NEW {np.mean(np.sum(Xn * C[np.searchsorted(cats, np.clip(yn, cats.min(), cats.max()))], 1)):.3f}'
)
log('DONE')
