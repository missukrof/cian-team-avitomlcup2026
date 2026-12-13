import math
import sys

sys.path.insert(0, 're')
from pathlib import Path
import numpy as np
import polars as pl
from scipy.optimize import minimize
import r66lib as L

OUT = Path(L.WORK)
OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / 'r67.log'
log = lambda *a: L.say(*a, fh=LOG)
J = L.Judge(log)
sj = J.sj
code, n = sj.code, sj.n
y = sj.t.astype(np.float64)

v = L.load_store('val')
te = L.load_store('test')
needed = np.unique(np.r_[v['item'], te['item']])
cnt = L.item_day_counts(needed, f'{L.WORK}/item_day_vt.parquet')
nv = len(v['item'])
NAMES = ['lg_n', 'ctr', 'f4', 'f4sq', 'cold', 'r_f5', 'r_f1', 'r_f2', 'f5miss', 'lg_n_long']


def feats(st, cut, p_glob):
    nrow = len(st['item'])
    nn, cc = L.counts_before(cnt, st['item'], np.full(nrow, cut))
    f = st['f']
    code_, nf = st['code'], len(st['feed_id'])
    long_ = (st['M'][code_] > 120).astype(float)
    X = np.stack(
        [
            np.log1p(nn),
            np.log((cc + 20 * p_glob) / (nn + 20)) - math.log(p_glob),
            f[:, 3],
            f[:, 3] ** 2,
            (nn == 0).astype(float),
            L.ranks_in_feed(code_, f[:, 4], nf),
            L.ranks_in_feed(code_, f[:, 0], nf),
            L.ranks_in_feed(code_, f[:, 1], nf),
            (f[:, 4] == 0).astype(float),
            np.log1p(nn) * long_,
        ],
        1,
    )
    return X


tot = cnt.select(pl.col('n').sum(), pl.col('clk').sum()).row(0)
p_glob = tot[1] / tot[0]
log(f'global train CTR {p_glob:.5f}')
XR = {}
for rg, cut in L.CUT.items():
    X = feats(v, cut, p_glob)
    al = J.align(v['feed_id'][v['code']], v['item'], {nm: X[:, j] for j, nm in enumerate(NAMES)})
    XR[rg] = np.stack([al[nm] for nm in NAMES], 1)
    assert np.isfinite(XR[rg]).all()
mu, sd = XR['fresh'].mean(0), XR['fresh'].std(0) + 1e-9
for rg in XR:
    XR[rg] = (XR[rg] - mu) / sd
    log(
        f'{rg}: feature means (standardised on fresh) '
        + ', '.join(f'{nm} {m:+.3f}' for nm, m in zip(NAMES, XR[rg].mean(0)))
    )
with np.errstate(over='ignore'):
    FOLD = (((sj.ukey.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(33)) % np.uint64(5)).astype(
        np.int64
    )[code]


def kappa_of(s, rows):
    c, yy, ss = code[rows], y[rows], s[rows]
    has = np.bincount(c, yy, minlength=n) > 0
    mx = np.full(n, -np.inf)
    np.maximum.at(mx, c, ss)

    def ll(k):
        m = k * mx
        lse = m + np.log(np.bincount(c, np.exp(k * ss - m[c]), minlength=n) + 1e-300)
        return float(((k * ss - lse[c]) * yy).sum() / max(has.sum(), 1))

    a, b = 0.1, 20.0
    g = (math.sqrt(5) - 1) / 2
    x1, x2 = b - g * (b - a), a + g * (b - a)
    f1, f2 = ll(x1), ll(x2)
    for _ in range(40):
        if f1 < f2:
            a, x1, f1 = x1, x2, f2
            x2 = a + g * (b - a)
            f2 = ll(x2)
        else:
            b, x2, f2 = x2, x1, f1
            x1 = b - g * (b - a)
            f1 = ll(x1)
    return (a + b) / 2


def fit(base, Z, rows, k, l2=1.0):
    c, yy, b0, ZZ = code[rows], y[rows], k * base[rows], Z[rows]
    nf = (np.bincount(c, yy, minlength=n) > 0).sum()
    wy = np.bincount(c, yy, minlength=n)

    def f(beta):
        s = b0 + ZZ @ beta
        mx = np.full(n, -np.inf)
        np.maximum.at(mx, c, s)
        e = np.exp(s - mx[c])
        den = np.bincount(c, e, minlength=n)
        p = e / den[c]
        ll = ((s - mx[c] - np.log(den[c])) * yy).sum()
        g = ZZ.T @ (yy - p * wy[c])
        return -(ll - 0.5 * l2 * beta @ beta) / nf, -(g - l2 * beta) / nf

    return minimize(f, np.zeros(Z.shape[1]), jac=True, method='L-BFGS-B').x


corr, betas = {}, {}
for rg in sj.RG:
    corr[rg] = np.zeros(len(y))
    betas[rg] = []
    for fo in range(5):
        tr_ = np.flatnonzero(FOLD != fo)
        ho = np.flatnonzero(FOLD == fo)
        k = kappa_of(J.Z10[rg], tr_)
        beta = fit(J.Z10[rg], XR[rg], tr_, k)
        corr[rg][ho] = XR[rg][ho] @ beta / k
        betas[rg].append(beta.round(4).tolist())
    bm, bs = np.mean(betas[rg], 0), np.std(betas[rg], 0)
    log(f'{rg}: beta (mean over folds / sd) ' + ', '.join(f'{nm} {m:+.3f}/{s:.3f}' for nm, m, s in zip(NAMES, bm, bs)))
sc = {f'lincal@{lam}': {rg: J.Z10[rg] + lam * corr[rg] for rg in sj.RG} for lam in (0.25, 0.5, 0.75, 1.0, 1.5)}
J.run('LINCAL', sc, OUT / 'r67.json')
log('R67 DONE')
