"""Covariate-shift weights for train feeds: classifier train-feed vs (val+test)-feed on feed-level features
(no labels used), weight = p/(1-p), normalised to mean 1 and clipped.  out: ./tmp/cup2/data/train/w_shift.npy"""

import numpy as np, lightgbm as lgb, time

D = './tmp/cup2/data'


def feed_feats(p):
    off = np.load(f'{D}/{p}/c_off.npy')
    hoff = np.load(f'{D}/{p}/h_off.npy')
    M = np.diff(off)
    H = np.diff(hoff)
    f = np.load(f'{D}/{p}/c_f.npy', mmap_mode='r')
    n = len(M)
    mu = np.zeros((n, 5), np.float32)
    sd = np.zeros((n, 5), np.float32)
    step = 200000
    for s in range(0, n, step):
        e = min(s + step, n)
        x = np.asarray(f[off[s] : off[e]]).astype(np.float32)
        o = off[s:e] - off[s]
        sm = np.add.reduceat(x, o, 0)
        sq = np.add.reduceat(x * x, o, 0)
        m = M[s:e, None]
        mu[s:e] = sm / m
        sd[s:e] = np.sqrt(np.maximum(sq / m - (sm / m) ** 2, 0))
    cat = np.load(f'{D}/{p}/c_cat.npy', mmap_mode='r')
    ncat = np.zeros(n, np.float32)
    for s in range(0, n, step):
        e = min(s + step, n)
        c = np.asarray(cat[off[s] : off[e]]).astype(np.int64)
        fid = np.repeat(np.arange(e - s), M[s:e])
        ncat[s:e] = np.bincount(np.unique(fid * 64 + c) // 64, minlength=e - s)
    ts = np.load(f'{D}/{p}/ts.npy').astype(np.int64)
    uid = np.load(f'{D}/{p}/user_id.npy')
    hour = ((ts + 3 * 3600) // 3600) % 24
    return np.column_stack([M, H, mu, sd, ncat, hour, (uid == 0).astype(np.float32)]).astype(np.float32)


t0 = time.time()
Xtr = feed_feats('train')
Xv = feed_feats('val')
Xt = feed_feats('test')
print('feats', Xtr.shape, time.time() - t0, flush=True)
names = (
    ['M', 'H'] + [f'f{j}_mean' for j in range(1, 6)] + [f'f{j}_std' for j in range(1, 6)] + ['ncat', 'hour', 'user0']
)
Xo = np.concatenate([Xv, Xt])
no = len(Xo)
ntr = len(Xtr)
rng = np.random.default_rng(0)
fold_tr = rng.integers(0, 3, ntr)
fold_o = rng.integers(0, 3, no)
p_tr = np.zeros(ntr)
p_o = np.zeros(no)
P = dict(
    objective='binary',
    learning_rate=0.1,
    num_leaves=63,
    min_data_in_leaf=200,
    feature_fraction=0.8,
    bagging_fraction=0.5,
    bagging_freq=1,
    verbose=-1,
    num_threads=24,
    scale_pos_weight=ntr / no / 10,
)
for k in range(3):
    # train on 2/3 of "other" feeds + a 15% sample of train feeds from the other folds; predict fold k
    mtr = (fold_tr != k) & (rng.random(ntr) < 0.15)
    mo = fold_o != k
    X = np.concatenate([Xtr[mtr], Xo[mo]])
    y = np.r_[np.zeros(mtr.sum()), np.ones(mo.sum())]
    m = lgb.train(P, lgb.Dataset(X, y, feature_name=names), 300)
    p_tr[fold_tr == k] = m.predict(Xtr[fold_tr == k])
    p_o[fold_o == k] = m.predict(Xo[fold_o == k])
    print('fold', k, time.time() - t0, flush=True)
    if k == 0:
        print('gain', sorted(zip(m.feature_importance('gain').round(0), names), reverse=True)[:8])
# AUC train vs other (out-of-fold)
s = np.r_[p_tr, p_o]
lab = np.r_[np.zeros(ntr), np.ones(no)]
o = np.argsort(s)
r = np.empty(len(s))
r[o] = np.arange(len(s))
auc = (r[lab == 1].sum() - no * (no - 1) / 2) / (no * ntr)
print('AUC train-vs-(val+test):', auc)
w = p_tr / np.maximum(1 - p_tr, 1e-6)
w = w / w.mean()
for clip in (5.0,):
    wc = np.clip(w, 1 / (4 * clip), clip)
    wc = wc / wc.mean()
    print(
        'clip',
        clip,
        'pct',
        np.percentile(wc, [1, 10, 50, 90, 99]),
        'eff sample size frac',
        wc.sum() ** 2 / (wc**2).sum() / ntr,
    )
np.save(f'{D}/train/w_shift.npy', wc.astype(np.float32))
M = Xtr[:, 0]
print('train mean M', M.mean(), 'weighted', (M * wc).sum() / wc.sum(), 'val', Xv[:, 0].mean(), 'test', Xt[:, 0].mean())
print(
    'f1_mean train',
    Xtr[:, 2].mean(),
    'weighted',
    (Xtr[:, 2] * wc).sum() / wc.sum(),
    'val',
    Xv[:, 2].mean(),
    'test',
    Xt[:, 2].mean(),
)
