# Linear "relevance calibration" layer on top of NN scores: conditional logit (listwise softmax within feed) on feed-centred
# features, fitted on VAL by folds (same user folds as everywhere) -> OOF val + test (fit on all val).
# Usage: python calib_lin.py <tag> name:val.npy:test.npy [more score files...]   (first score = main)
#   env L2 (default 3.0), FEATS=base|fx
import numpy as np, sys, json, os, time
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

tag = sys.argv[1]
specs = sys.argv[2:]
L2 = float(os.environ.get('L2', '3.0'))
FEATS = os.environ.get('FEATS', 'fx')
FT = './tmp/cup7/feat'
n1 = json.load(open(f'{FT}/v1_names.json'))


def build(part):
    d = load(part, ['c_off', 'c_f'], mmap=False)
    off = d['c_off']
    fi = feed_index(off)
    Lf = np.diff(off).astype(np.float64)
    F = len(Lf)
    A = np.load(f'{FT}/{part}_v1.npy')
    col = lambda n: A[:, n1.index(n)].astype(np.float64)
    cols, names = [], []

    def z(x):  # feed z-score
        mu = np.bincount(fi, weights=x, minlength=F) / Lf
        sd = np.sqrt(np.maximum(np.bincount(fi, weights=x * x, minlength=F) / Lf - mu**2, 1e-12))
        return (x - mu[fi]) / sd[fi]

    def c(x):  # feed centring only
        return x - (np.bincount(fi, weights=x, minlength=F) / Lf)[fi]

    for i, sp in enumerate(specs):
        nm, pv, pt = sp.split(':')
        s = np.load(pv if part == 'val' else pt).astype(np.float64)
        cols.append(z(s))
        names.append(f's_{nm}')
    f = d['c_f'].astype(np.float64)
    for j in range(5):
        cols.append(c(f[:, j]))
        names.append(f'f{j + 1}')
    cols.append(c(f[:, 0] ** 2))
    names.append('f1sq')
    cols.append(c(f[:, 2] ** 2))
    names.append('f3sq')
    cols.append(c((f[:, 3] < 0.1).astype(float)))
    names.append('f4low')
    cols.append(c((f[:, 4] < 0.1).astype(float)))
    names.append('f5low')
    cols.append(c((f[:, 1] == 0).astype(float)))
    names.append('f2zero')
    for n in ['h_max', 'h_l10mean', 'h_top5', 'h_l10max', 'h_last1', 'ui_cos', 'hc_share', 'cat_feed_share']:
        cols.append(c(np.nan_to_num(col(n), nan=0.0)))
        names.append(n)
    for n in ['hc_cnt10', 'hc_cnt', 'itr_imp', 'itr_hcnt']:
        cols.append(c(np.log1p(col(n))))
        names.append('log_' + n)
    cols.append(c(np.log1p(np.minimum(col('hc_first'), 256))))
    names.append('log_hc_first')
    cols.append(c(col('cold')))
    names.append('cold')
    cols.append(c(col('itr_ctr')))
    names.append('itr_ctr')
    if FEATS == 'fx' and os.path.exists(f'{FT}/{part}_fx.npy'):
        nfx = json.load(open(f'{FT}/fx_names.json'))
        X = np.load(f'{FT}/{part}_fx.npy').astype(np.float64)
        for n in ['fx_f1_res', 'fx_f3_res', 'fx_f5_res', 'fx_d5_next', 'fx_d5_prev']:
            x = X[:, nfx.index(n)]
            cols.append(c(np.nan_to_num(x, nan=0.0)))
            names.append(n)
        cols.append(c(np.log1p(X[:, nfx.index('fx_n')])))
        names.append('log_fx_n')
        cols.append(c(np.isnan(X[:, nfx.index('fx_d5_next')]).astype(float)))
        names.append('no_next')
    M = np.stack(cols, 1)
    return M, names, off, fi


Xv, names, off, fi = build('val')
Xt, _, offt, fit_ = build('test')
sc = Xv.std(0) + 1e-9
Xv = Xv / sc
Xt = Xt / sc
v = load('val', ['c_tgt', 'user_id'], mmap=False)
y = v['c_tgt'].astype(np.float64)
F = len(off) - 1
uid = v['user_id'].astype(np.int64)
g = np.where(uid > 0, uid, -(np.arange(F) + 1))
_, gi = np.unique(g, return_inverse=True)
fold = np.random.default_rng(12345).permutation(gi.max() + 1)[gi] % 5
nclk = np.bincount(fi, weights=y, minlength=F)


def fit(rows):
    X = Xv[rows]
    yy = y[rows]
    f_ = fi[rows]
    w_feed = 1.0 / np.maximum(nclk, 1)
    yw = yy * w_feed[f_]
    nf = len(np.unique(f_))

    def obj(w):
        s = X @ w
        s = s - s.max()  # global shift ok (per-feed lse below handles it)
        e = np.exp(s)
        den = np.bincount(f_, weights=e, minlength=F)
        lse = np.log(np.maximum(den, 1e-300))
        ll = (yw * (s - lse[f_])).sum()
        p = e / np.maximum(den[f_], 1e-300)
        nactive = np.bincount(f_, weights=yw, minlength=F)  # = 1 for feeds with clicks
        grad = X.T @ (yw - p * nactive[f_])
        w0 = w.copy()
        w0[0] -= 1.0  # shrink towards "main score only"
        return -ll / nf + 0.5 * L2 * (w0[1:] ** 2).sum() / nf, -grad / nf + L2 * np.r_[0.0, w0[1:]] / nf

    w0 = np.zeros(X.shape[1])
    w0[0] = 1.0
    r = minimize(obj, w0, jac=True, method='L-BFGS-B', options=dict(maxiter=300))
    return r.x


t0 = time.time()
oof = np.zeros(len(y))
for k in range(5):
    w = fit((fold != k)[fi])
    r = (fold == k)[fi]
    oof[r] = Xv[r] @ w
base = ndcg_feeds(Xv[:, 0], y, off)
per = ndcg_feeds(oof, y, off, return_per_feed=True)
print(
    f'[{tag}] main score alone {base:.5f} -> calibrated OOF {np.nanmean(per):.5f} ({np.nanmean(per) - base:+.5f})  t={time.time() - t0:.0f}s'
)
w = fit(np.ones(len(y), bool))
print('weights:', ' '.join(f'{n}:{x:+.3f}' for n, x in sorted(zip(names, w), key=lambda t: -abs(t[1]))[:22]))
od = f'./tmp/cup7/out/{tag}'
os.makedirs(od, exist_ok=True)
np.save(f'{od}/val_oof.npy', oof.astype(np.float32))
np.save(f'{od}/test.npy', (Xt @ w).astype(np.float32))
json.dump(dict(names=names, w=w.tolist(), L2=L2, specs=specs), open(f'{od}/meta.json', 'w'))
