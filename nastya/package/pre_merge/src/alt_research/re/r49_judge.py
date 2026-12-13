import sys, numpy as np, polars as pl

Z = np.load(sys.argv[1])
code = Z['code'].astype(np.int64)
t = Z['t'].astype(float)
keep = Z['keep']
dayA = Z['dayA']
Mf = Z['M']
n = len(Z['fid'])
cnt = np.bincount(code, minlength=n)
start = np.r_[0, np.cumsum(cnt)[:-1]]
npos = np.bincount(code, t, minlength=n).astype(int)
cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(400) + 2))]
tie = np.random.default_rng(0).random(len(code))
RG = ('fresh', 'pub', 'priv')
W = {rg: Z[f'W_{rg}'] for rg in RG}
halves = [Z['h0'], Z['h1'], Z['h2']]
SIDES = [h for hh in halves for h in (hh, ~hh)]
K = pl.DataFrame({'feed_id': Z['ek_feed'], 'item_id': Z['ek_item']}).with_row_index('_r')


def col(p):
    b = pl.read_parquet(p).select(
        pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col('score').cast(pl.Float64).alias('x')
    )
    j = K.join(b, on=['feed_id', 'item_id'], how='left').sort('_r')
    assert j['x'].null_count() == 0, p
    return j['x'].to_numpy()


def ndcg(x):
    o = np.lexsort((tie, -x, code))
    r = np.arange(len(code)) - start[code[o]]
    return np.bincount(code[o], t[o] / np.log2(r + 2), minlength=n) / cs[npos]


def zf(x):
    x = x.astype(float)
    mu = np.bincount(code, x, minlength=n) / cnt
    sd = np.sqrt(np.maximum(np.bincount(code, (x - mu[code]) ** 2, minlength=n) / cnt, 0))
    return (x - mu[code]) / np.where(sd[code] > 0, sd[code], 1)


def wm(x, rg, m=None):
    w = W[rg] if m is None else W[rg] * m
    return float((x * w).sum() / w.sum())


def wse(d, rg):
    w = W[rg]
    m = keep
    ww = w[m] / w[m].sum()
    mu = (d[m] * ww).sum()
    return float(np.sqrt(((d[m] - mu) ** 2 * ww**2).sum()))


def show(name, d):
    print(
        f'  {name:22s} '
        + ' | '.join(
            f'{rg} {wm(d[rg], rg):+.5f}±{wse(d[rg], rg):.5f} (A {wm(d[rg], rg, dayA):+.5f} B {wm(d[rg], rg, ~dayA):+.5f}; '
            f'{sum(wm(d[rg], rg, h) > 0 for h in SIDES)}/6)'
            for rg in RG
        ),
        flush=True,
    )


def honest(opts, tag):
    reads = {rg: [] for rg in RG}
    picks = []
    for i, sd in enumerate(SIDES):
        k = max(opts, key=lambda o: 0.3 * wm(opts[o]['pub'], 'pub', sd) + 0.7 * wm(opts[o]['priv'], 'priv', sd))
        picks.append(k)
        for rg in RG:
            reads[rg].append(wm(opts[k][rg], rg, SIDES[i ^ 1]))
    print(
        f'HONEST {tag}: '
        + ' | '.join(f'{rg} {np.mean(reads[rg]):+.5f} ({sum(r > 0 for r in reads[rg])}/6)' for rg in RG)
        + f' | picks {picks}',
        flush=True,
    )


LONG = (Mf[code] > 120).astype(float)
LAY = np.maximum(Z['f5'].astype(float), 0)
zb = {rg: zf(Z[f'b96_{rg}']) for rg in RG}
zm = {rg: zf(Z[f'ma75_{rg}']) for rg in RG}
rest = {rg: 0.3 * LAY + 0.05 * zf(Z[f'e10j_{rg}']) + 0.2 * LONG * zf(Z[f'e11j_{rg}']) for rg in RG}
S10 = {rg: zb[rg] + rest[rg] for rg in RG}
N10 = {rg: ndcg(S10[rg]) for rg in RG}
chk = zf(col(sys.argv[3]))
print('chk96 vs interface base96 (fresh) max |dz|:', float(np.abs(chk - zb['fresh']).max()))
print('alt10 levels: ' + ' '.join(f'{rg} {wm(N10[rg], rg):.5f}' for rg in RG))
print('corr z(ma75) vs z(b96) fresh %.4f' % np.corrcoef(zm['fresh'], zb['fresh'])[0, 1])
print('== A: MA@75 in place of base96 (a = share of MA)')
optA = {'nothing': {rg: np.zeros(n) for rg in RG}}
for a in (0.25, 0.5, 0.75, 1.0):
    optA[f'ma{a}'] = d = {rg: ndcg((1 - a) * zb[rg] + a * zm[rg] + rest[rg]) - N10[rg] for rg in RG}
    show(f'ma{a}', d)
honest(optA, 'MA')
x = zf(col(sys.argv[2]))
print(
    '== B: R48 within-category layer; corr with alt10 fresh %.3f, single fresh %.5f'
    % (np.corrcoef(x, zf(S10['fresh']))[0, 1], wm(ndcg(x), 'fresh'))
)
optB = {'nothing': {rg: np.zeros(n) for rg in RG}}
for g, G in {'all': 1.0, 'long': LONG, 'short': 1 - LONG}.items():
    for lam in (0.02, 0.05, 0.1, 0.2, 0.3):
        optB[f'{g}@{lam}'] = d = {rg: ndcg(S10[rg] + lam * G * x) - N10[rg] for rg in RG}
        if g == 'all':
            show(f'wcat {g}@{lam}', d)
honest(optB, 'WCAT')
