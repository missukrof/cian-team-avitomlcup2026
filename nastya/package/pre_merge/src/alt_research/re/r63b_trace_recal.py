import json, math, sys, time

sys.path.insert(0, 're')
from pathlib import Path
import numpy as np, polars as pl
from scipy.optimize import minimize
import stackjudge as sj
from stackjudge import *
import wrake_alt, fastndcg

FR, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()


def say(*s):
    line = f'[{time.time() - t0:6.0f}s] ' + ' '.join(str(x) for x in s)
    print(line, flush=True)
    with open(OUT / 'log_b.txt', 'a') as fh:
        fh.write(line + '\n')


KISH = wrake_alt.install(sj)
fn = fastndcg.use(sj)
meta = json.loads((FR / 'meta.json').read_text())
COLS = meta['cols']
ci = {c: i for i, c in enumerate(COLS)}
j10 = member(H + 'e10_results/x/e5j_e10_s80_{}.parquet')
e11j = member(H + 'e11_results/x/e5j_e11_s82_{}.parquet')
LONG = (Mf[code] > 120).astype(float)
S10 = {rg: zf(B[rg] + 0.3 * LAY + 0.05 * j10[rg] + 0.2 * LONG * e11j[rg]) for rg in RG}
N10 = {rg: fn(S10[rg]) for rg in RG}
rv = np.load(FR.parent / 'rows_val.npz')
kv = pl.DataFrame(
    {'feed_id': rv['feed_id'].astype(np.int64), 'item_id': rv['item_id'].astype(np.int64)}
).with_row_index('_s')
mp = K.join(kv, on=['feed_id', 'item_id'], how='left').sort('_r')['_s'].to_numpy()
FILE = {'fresh': 'val_fresh', 'pub': 'val_k4', 'priv': 'val_k7'}
LG, G0 = math.log(96 * 3600) - math.log(128.0), math.log(128.0)


def indicators(Xr):
    has = Xr[:, ci['x2_has_first']] > 0
    gap = np.exp(Xr[:, ci['x2_f30_gap']] * LG + G0)
    real = has & (Xr[:, ci['x2_q_f5_missing']] == 0) & (Xr[:, ci['x2_f30_f5_missing']] == 0)
    d = Xr[:, ci['x2_f30_df5']]
    out = []
    for lo, hi in ((1800, 21600), (21600, 86400), (86400, 4 * 86400 + 1)):
        band = real & (gap >= lo * 0.999) & (gap < hi)
        out += [band & (d > 0), band & (d == 0), band & (d < 0)]
    return np.stack(out, 1).astype(np.float64)


NAMES = [f'{b}:{s}' for b in ('30m-6h', '6-24h', '1-4d') for s in ('grew', 'flat', 'fell')]
y = t.astype(np.float64)
with np.errstate(over='ignore'):
    FOLD = (((ukey.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(33)) % np.uint64(5)).astype(
        np.int64
    )[code]


def fit(base, Z, rows, k):
    c, yy, b0, ZZ = code[rows], y[rows], k * base[rows], Z[rows]
    has = np.bincount(c, yy, minlength=n) > 0
    nf = has.sum()

    def f(beta):
        s = b0 + ZZ @ beta
        mx = np.full(n, -np.inf)
        np.maximum.at(mx, c, s)
        e = np.exp(s - mx[c])
        den = np.bincount(c, e, minlength=n)
        p = e / den[c]
        ll = ((s - mx[c] - np.log(den[c])) * yy).sum()
        wy = np.bincount(c, yy, minlength=n)
        g = ZZ.T @ (yy - p * wy[c])
        return -(ll - 0.5 * beta @ beta) / nf, -(g - beta) / nf

    r = minimize(f, np.zeros(Z.shape[1]), jac=True, method='L-BFGS-B')
    return r.x


def kappa_of(s, rows):
    c = code[rows]
    yy = y[rows]
    ss = s[rows]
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


corr, betas = {}, {}
for rg in RG:
    Z = indicators(np.load(FR / f'{FILE[rg]}.npy', mmap_mode='r')[mp])
    say(f'{rg}: share of rows per indicator ' + ', '.join(f'{nm} {Z[:, j].mean():.4f}' for j, nm in enumerate(NAMES)))
    corr[rg] = np.zeros(len(y))
    betas[rg] = []
    for f in range(5):
        tr_ = np.flatnonzero(FOLD != f)
        ho = np.flatnonzero(FOLD == f)
        k = kappa_of(S10[rg], tr_)
        beta = fit(S10[rg], Z, tr_, k)
        corr[rg][ho] = Z[ho] @ beta / k
        betas[rg].append(beta.round(3).tolist())
    bm = np.mean(betas[rg], 0)
    say(
        f'{rg}: mean beta over folds '
        + ', '.join(f'{nm} {v:+.3f}' for nm, v in zip(NAMES, bm))
        + f' | sd over folds {np.std(betas[rg], 0).max():.3f}'
    )
LAMS = (0.25, 0.5, 0.75, 1.0, 1.5)
SIDES = [h for hh in halves for h in (hh, ~hh)]
opts = {'nothing': {rg: np.zeros(n) for rg in RG}}
for lam in LAMS:
    opts[f'recal@{lam}'] = {rg: fn(S10[rg] + lam * corr[rg]) - N10[rg] for rg in RG}
    d = opts[f'recal@{lam}']
    say(
        f'  recal@{lam:<5} '
        + ' | '.join(
            f'{rg} {wm(d[rg], rg):+.5f}±{wse(d[rg], rg):.5f} ({sum(wm(d[rg], rg, h) > 0 for h in SIDES)}/6)'
            for rg in RG
        )
    )
reads = {rg: [] for rg in RG}
picks = []
for i, sd in enumerate(SIDES):
    kk = max(opts, key=lambda o: 0.3 * wm(opts[o]['pub'], 'pub', sd) + 0.7 * wm(opts[o]['priv'], 'priv', sd))
    picks.append(kk)
    for rg in RG:
        reads[rg].append(wm(opts[kk][rg], rg, SIDES[i ^ 1]))
res = {rg: (float(np.mean(reads[rg])), int(sum(r > 0 for r in reads[rg]))) for rg in RG}
ok = all(res[rg][0] > 0.0002 and res[rg][1] >= 4 for rg in ('pub', 'priv'))
say('HONEST recal: ' + ' | '.join(f'{rg} {res[rg][0]:+.5f} ({res[rg][1]}/6)' for rg in RG) + f' | picks {picks}')
say(f'RULE: {"PASS" if ok else "not passed"}')
(OUT / 'report_b.json').write_text(json.dumps(dict(honest=res, rule_pass=ok, betas=betas, names=NAMES), indent=1))
