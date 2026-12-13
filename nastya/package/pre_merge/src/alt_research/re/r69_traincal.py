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
LOG = OUT / 'r69.log'
log = lambda *a: L.say(*a, fh=LOG)
NAMES = ['lg_n', 'ctr', 'f4', 'f4sq', 'cold', 'r_f5', 'r_f1', 'r_f2', 'f5miss', 'lg_n_long']


def ufold(user_id, feed_id, k):
    key = np.where(user_id == 0, feed_id.astype(np.int64) + (1 << 40), user_id.astype(np.int64)).astype(np.uint64)
    with np.errstate(over='ignore'):
        h = (key * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(33)
    return (h % np.uint64(k)).astype(np.int64)


def feats(item, f, code, nf, M, cut, cnt, p_glob):
    nn, cc = L.counts_before(cnt, item, cut)
    long_ = (M[code] > 120).astype(float)
    return np.stack(
        [
            np.log1p(nn),
            np.log((cc + 20 * p_glob) / (nn + 20)) - math.log(p_glob),
            f[:, 3],
            f[:, 3] ** 2,
            (nn == 0).astype(float),
            L.ranks_in_feed(code, f[:, 4], nf),
            L.ranks_in_feed(code, f[:, 0], nf),
            L.ranks_in_feed(code, f[:, 1], nf),
            (f[:, 4] == 0).astype(float),
            np.log1p(nn) * long_,
        ],
        1,
    )


def zfeed(s, code, nf):
    c = np.bincount(code, minlength=nf)
    mu = np.bincount(code, s, minlength=nf) / np.maximum(c, 1)
    sd = np.sqrt(np.maximum(np.bincount(code, (s - mu[code]) ** 2, minlength=nf) / np.maximum(c, 1), 0))
    return (s - mu[code]) / np.where(sd[code] > 0, sd[code], 1)


rp = np.load(f'{L.A}/code5/ln/assets/rand_p.npz')
rp_ = pl.DataFrame({'feed_id': rp['feed_id'].astype(np.int64), 'p': rp['p']})
h0s = np.load(f'{L.A}/run_div/h0/train_scores.npy', mmap_mode='r')
off = 0
R = {k: [] for k in ('item', 'f', 'y', 's', 'feed', 'day', 'lag', 'M')}
items_all = []
for tag in L.TAGS:
    st = L.load_store(tag)
    nr = len(st['item'])
    s_tag = np.asarray(h0s[off : off + nr], np.float64)
    off += nr
    p = (
        pl.DataFrame({'feed_id': st['feed_id']})
        .with_row_index('r')
        .join(rp_, on='feed_id', how='left')
        .sort('r')['p']
        .fill_null(0)
        .to_numpy()
    )
    with np.errstate(over='ignore'):
        lag = 3 + (
            ((st['feed_id'].astype(np.uint64) * np.uint64(0xD1B54A32D192ED03)) >> np.uint64(40)) % np.uint64(10)
        ).astype(np.int64)
    sel = (p > 0.5) & (st['M'] >= 20) & (ufold(st['user_id'], st['feed_id'], 2) == 1) & (st['day'] - lag + 1 > 20704)
    rows = np.flatnonzero(sel[st['code']])
    R['item'].append(st['item'][rows])
    R['f'].append(st['f'][rows])
    R['y'].append(st['tgt'][rows].astype(float))
    R['s'].append(s_tag[rows])
    R['feed'].append(st['feed_id'][st['code'][rows]])
    R['day'].append(st['day'][st['code'][rows]])
    R['lag'].append(lag[st['code'][rows]])
    R['M'].append(st['M'][st['code'][rows]])
    log(f'{tag}: feeds kept {sel.sum()}, rows {len(rows)}')
assert off == len(h0s), f'train_scores rows {len(h0s)} != stores {off}'
R = {k: np.concatenate(v) for k, v in R.items()}
fu, code = np.unique(R['feed'], return_inverse=True)
o = np.argsort(code, kind='stable')
R = {k: v[o] for k, v in R.items()}
code = code[o]
nf = len(fu)
Mrow = np.bincount(code, minlength=nf)
log(
    f'train rows {len(code)}, feeds {nf}, CTR {R["y"].mean():.4f}, feeds with a click {(np.bincount(code, R["y"], minlength=nf) > 0).mean():.3f}'
)

v = L.load_store('val')
te = L.load_store('test')
needed = np.unique(np.r_[v['item'], te['item'], R['item']])
cnt = L.item_day_counts(needed, f'{L.WORK}/item_day_vtr.parquet')
tot = cnt.select(pl.col('n').sum(), pl.col('clk').sum()).row(0)
p_glob = tot[1] / tot[0]
cut_tr = R['day'] - R['lag'] + 1
Xt = feats(R['item'], R['f'], code, nf, Mrow, cut_tr, cnt, p_glob)
mu, sd = Xt.mean(0), Xt.std(0) + 1e-9
Xt = (Xt - mu) / sd
zt = zfeed(R['s'], code, nf)
y = R['y']


def kappa_of(s, rows, code, n):
    c, yy, ss = code[rows], y_[rows], s[rows]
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


def fit(base, Z, rows, k, code, n, l2=1.0):
    c, yy, b0, ZZ = code[rows], y_[rows], k * base[rows], Z[rows]
    nfl = (np.bincount(c, yy, minlength=n) > 0).sum()
    wy = np.bincount(c, yy, minlength=n)

    def f(beta):
        s = b0 + ZZ @ beta
        mx = np.full(n, -np.inf)
        np.maximum.at(mx, c, s)
        e = np.exp(s - mx[c])
        den = np.bincount(c, e, minlength=n)
        p = e / den[c]
        ll = ((s - mx[c] - np.log(den[c])) * yy).sum()
        return -(ll - 0.5 * l2 * beta @ beta) / nfl, -(ZZ.T @ (yy - p * wy[c]) - l2 * beta) / nfl

    return minimize(f, np.zeros(Z.shape[1]), jac=True, method='L-BFGS-B').x


def ndcg_feeds(s, yy, code, n):
    o = np.lexsort((-s, code))
    cntf = np.bincount(code, minlength=n)
    start = np.r_[0, np.cumsum(cntf)[:-1]]
    r = np.arange(len(s)) - start[code[o]]
    dcg = np.bincount(code[o], yy[o] / np.log2(r + 2), minlength=n)
    npos = np.bincount(code, yy, minlength=n).astype(int)
    cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(1, cntf.max() + 2) + 1))]
    return np.where(npos > 0, dcg / np.maximum(cs[npos], 1e-12), np.nan)


y_ = y
with np.errstate(over='ignore'):
    hold_f = (((fu.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(36)) % np.uint64(5)) == 0
hold = hold_f[code]
k_tr = kappa_of(zt, np.flatnonzero(~hold), code, nf)
beta = fit(zt, Xt, np.flatnonzero(~hold), k_tr, code, nf)
log(f'train fit: kappa {k_tr:.3f}; beta ' + ', '.join(f'{nm} {b:+.3f}' for nm, b in zip(NAMES, beta)))
nd0 = ndcg_feeds(zt, y, code, nf)
for lam in (0.5, 1.0):
    nd1 = ndcg_feeds(zt + lam * (Xt @ beta) / k_tr, y, code, nf)
    d = (nd1 - nd0)[hold_f & np.isfinite(nd0)]
    log(
        f'in-domain (held-out train feeds {len(d)}): lambda {lam}: NDCG {np.nanmean(nd0[hold_f]):.5f} -> {np.nanmean(nd1[hold_f]):.5f}, '
        f'gain {d.mean():+.5f} +- {d.std() / np.sqrt(len(d)):.5f}'
    )


J = L.Judge(log)
sj = J.sj
y_ = sj.t.astype(np.float64)
k_a = kappa_of(J.Z10['fresh'], np.arange(len(y_)), sj.code, sj.n)
log(f'kappa of alt10 on val {k_a:.3f} (train base h0: {k_tr:.3f})')
C = {}
for rg, cut in L.CUT.items():
    Xv = (
        feats(v['item'], v['f'], v['code'], len(v['feed_id']), v['M'], np.full(len(v['item']), cut), cnt, p_glob) - mu
    ) / sd
    al = J.align(v['feed_id'][v['code']], v['item'], {'c': Xv @ beta / k_a})
    C[rg] = al['c']
    assert np.isfinite(C[rg]).all()
    log(f'{rg}: correction sd {C[rg].std():.4f}')
sc = {f'traincal@{lam}': {rg: J.Z10[rg] + lam * C[rg] for rg in sj.RG} for lam in (0.25, 0.5, 0.75, 1.0, 1.5)}
J.run('TRAINCAL', sc, OUT / 'r69.json')
log('R69 DONE')
