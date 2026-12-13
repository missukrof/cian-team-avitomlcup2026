import glob, sys, time, numpy as np, polars as pl

DATA, B1, B2 = sys.argv[1:4]
T0 = time.time()
log = lambda s: print(f'[{time.time() - T0:6.0f}s] {s}', flush=True)
Z = np.load(B1)
Zm = np.load(B2)
K_ = pl.DataFrame({'feed_id': Z['ek_feed'], 'item_id': Z['ek_item']}).with_row_index('_r')
v = pl.concat(
    [
        pl.read_parquet(f, columns=['feed_id', 'item_id', 'category_id', 'history__category_id'])
        for f in sorted(glob.glob(f'{DATA}/val/impressions/*.parquet'))
    ]
)
v = v.with_columns(pl.col('history__category_id').list.head(5).alias('rec5'))
e = (
    v.select('feed_id', 'item_id', 'category_id', 'rec5')
    .explode('item_id', 'category_id')
    .with_columns(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64))
)
e = e.with_columns(pl.col('rec5').list.contains(pl.col('category_id')).fill_null(False).alias('sess')).select(
    'feed_id', 'item_id', 'category_id', 'sess'
)
fv = K_.join(e, on=['feed_id', 'item_id'], how='left').sort('_r')
assert fv['category_id'].null_count() == 0
log('val categories')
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
SIDES = [h for hh in (Z['h0'], Z['h1'], Z['h2']) for h in (hh, ~hh)]
P_ = np.flatnonzero(t > 0)
pr = np.repeat(np.arange(len(P_)), cnt[code[P_]])
rr = np.concatenate([np.arange(start[code[p]], start[code[p]] + cnt[code[p]]) for p in P_])
pp = P_[pr]
fp = code[P_]


def ndcg(x):
    a, b = x[rr], x[pp]
    ahead = (a > b) | ((a == b) & (tie[rr] < tie[pp]))
    return np.bincount(fp, 1 / np.log2(np.bincount(pr, ahead, minlength=len(P_)) + 2), minlength=n) / cs[npos]


def zf(x):
    x = x.astype(float)
    mu = np.bincount(code, x, minlength=n) / cnt
    sd = np.sqrt(np.maximum(np.bincount(code, (x - mu[code]) ** 2, minlength=n) / cnt, 0))
    return (x - mu[code]) / np.where(sd[code] > 0, sd[code], 1)


def wm(x, rg, m=None):
    w = W[rg] if m is None else W[rg] * m
    return float((x * w).sum() / max(w.sum(), 1e-12))


def wse(d, rg):
    w = W[rg] * keep
    ww = w / w.sum()
    mu = (d * ww).sum()
    return float(np.sqrt(((d - mu) ** 2 * ww**2).sum()))


def show(name, d):
    log(
        f'  {name:24s} '
        + ' | '.join(
            f'{rg} {wm(d[rg], rg):+.5f}±{wse(d[rg], rg):.5f} (A {wm(d[rg], rg, dayA):+.5f} B {wm(d[rg], rg, ~dayA):+.5f}; '
            f'{sum(wm(d[rg], rg, h) > 0 for h in SIDES)}/6)'
            for rg in RG
        )
    )


LONG = (Mf[code] > 120).astype(float)
SHORT = (Mf[code] <= 60).astype(float)
LAY = np.maximum(Z['f5'].astype(float), 0)
REST = {rg: zf(Z[f'b96_{rg}']) + 0.05 * zf(Z[f'e10j_{rg}']) + 0.2 * LONG * zf(Z[f'e11j_{rg}']) for rg in RG}
S10 = {rg: REST[rg] + 0.3 * LAY for rg in RG}
N10 = {rg: ndcg(S10[rg]) for rg in RG}
log('alt10 ' + ' '.join(f'{rg} {wm(N10[rg], rg):.5f}' for rg in RG))
cat = fv['category_id'].to_numpy().astype(np.int64)
sess = fv['sess'].to_numpy().astype(float)


def above_same(s, K):
    o = np.lexsort((tie, -s, code))
    rk = np.empty(len(s), np.int64)
    rk[o] = np.arange(len(s)) - start[code[o]]
    d = pl.DataFrame({'f': code[o], 'c': cat[o], 'i': o}).with_columns(
        pl.int_range(pl.len()).over(['f', 'c']).alias('a')
    )
    a = np.empty(len(s))
    a[d['i'].to_numpy()] = d['a'].to_numpy()
    return np.where(rk < K, a, 0.0)


def honest(opts, tag):
    obj = lambda d, sd: 0.3 * wm(d['pub'], 'pub', sd) + 0.7 * wm(d['priv'], 'priv', sd)
    reads = {rg: [] for rg in RG}
    picks = []
    for i, sd in enumerate(SIDES):
        k = max(opts, key=lambda o: obj(opts[o], sd))
        picks.append(k)
        for rg in RG:
            reads[rg].append(wm(opts[k][rg], rg, SIDES[i ^ 1]))
    full = max(opts, key=lambda o: obj(opts[o], np.ones(n, bool)))
    log(
        f'HONEST {tag}: '
        + ' | '.join(f'{rg} {np.mean(reads[rg]):+.5f} ({sum(r > 0 for r in reads[rg])}/6)' for rg in RG)
        + f' | picks {picks} | full-data pick {full}'
    )


zero = {rg: np.zeros(n) for rg in RG}
log('== 1b concentration (opposite sign)')
o1 = {'nothing': zero}
AB = {(rg, K): above_same(S10[rg], K) for rg in RG for K in (5, 10)}
for gname, G in (('long', LONG), ('all', 1.0)):
    for K in (5, 10):
        for lam in (0.05, 0.1, 0.2):
            o1[f'{gname}K{K}@-{lam}'] = d = {rg: ndcg(S10[rg] + lam * G * AB[(rg, K)]) - N10[rg] for rg in RG}
            show(f'conc {gname} K{K} λ{lam}', d)
honest(o1, 'CONC')
log('done')
sys.exit(0)
log('== 2 consensus (std of 9 members)')
SD = {}
for rg in RG:
    St = np.stack(
        [zf(Z[f'b96_{rg}'])]
        + [Zm[f'{m}_{rg}'].astype(float) for m in ('e8kd', 'e8', 'e10', 'e11', 'sf', 's9', 'mw', 'e9c')]
    )
    SD[rg] = St.std(0)
    del St
o2 = {'nothing': zero}
for gname, G in (('all', 1.0), ('long', LONG)):
    for lam in (0.05, 0.1, 0.2, 0.3):
        o2[f'{gname}@{lam}'] = d = {rg: ndcg(S10[rg] - lam * G * SD[rg]) - N10[rg] for rg in RG}
        show(f'cons {gname} λ{lam}', d)
honest(o2, 'CONS')
log('== 3 f5 layer weight by length')
o3 = {'nothing': zero}
for gname, G in (('long', LONG), ('short', SHORT)):
    for dl in (-0.5, 0.5, 1.0, 2.0):
        o3[f'{gname}{dl:+}'] = d = {rg: ndcg(S10[rg] + 0.3 * dl * G * LAY) - N10[rg] for rg in RG}
        show(f'f5 {gname} δ{dl:+}', d)
honest(o3, 'F5LEN')
log(
    f'== 4 session category (share of rows {sess[keep[code]].mean():.3f}; CTR {t[(sess > 0) & keep[code]].mean():.4f} vs {t[(sess == 0) & keep[code]].mean():.4f})'
)
o4 = {'nothing': zero}
for gname, G in (('all', 1.0), ('long', LONG)):
    for lam in (-0.1, 0.05, 0.1, 0.2, 0.3):
        o4[f'{gname}@{lam}'] = d = {rg: ndcg(S10[rg] + lam * G * sess) - N10[rg] for rg in RG}
        show(f'sess {gname} λ{lam}', d)
honest(o4, 'SESS')
log('done')
