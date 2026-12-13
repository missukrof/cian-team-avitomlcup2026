import sys, numpy as np, polars as pl
from pathlib import Path

Z = np.load(sys.argv[1])
C = np.load(sys.argv[2])
R = Path(sys.argv[3])
code = Z['code'].astype(np.int64)
t = Z['t'].astype(float)
keep = Z['keep']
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
rows = np.load(R / 'rows_val.npz')
L = pl.DataFrame(
    {'feed_id': rows['feed_id'].astype(np.int64), 'item_id': rows['item_id'].astype(np.int64)}
).with_row_index('_l')
IDX = K.join(L, on=['feed_id', 'item_id'], how='left').sort('_r')['_l'].to_numpy()


def order(x):
    return np.lexsort((tie, -x, code))


def ndcg(x):
    o = order(x)
    r = np.arange(len(code)) - start[code[o]]
    return np.bincount(code[o], t[o] / np.log2(r + 2), minlength=n) / cs[npos]


def top1(x):
    o = order(x)
    return o[start[code[o]] == np.arange(len(code))][np.argsort(code[o][start[code[o]] == np.arange(len(code))])]


def zf(x):
    x = x.astype(float)
    mu = np.bincount(code, x, minlength=n) / cnt
    sd = np.sqrt(np.maximum(np.bincount(code, (x - mu[code]) ** 2, minlength=n) / cnt, 0))
    return (x - mu[code]) / np.where(sd[code] > 0, sd[code], 1)


def wm(x, rg, m=None):
    w = W[rg] * keep if m is None else W[rg] * keep * m
    return float((x * w).sum() / w.sum())


def wse(d, rg):
    w = W[rg] * keep
    ww = w / w.sum()
    mu = (d * ww).sum()
    return float(np.sqrt(((d - mu) ** 2 * ww**2).sum()))


def neff(rg):
    w = W[rg] * keep
    return w.sum() ** 2 / (w**2).sum()


def wcorr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


LONG = (Mf[code] > 120).astype(float)
LAY = np.maximum(Z['f5'].astype(float), 0)
SKIP = Z['skip'].astype(float)
zb = {rg: zf(Z[f'b96_{rg}']) for rg in RG}
e10 = {rg: zf(Z[f'e10j_{rg}']) for rg in RG}
e11 = {rg: zf(Z[f'e11j_{rg}']) for rg in RG}
FILE = {'fresh': 'val_fresh.npy', 'pub': 'val_k4.npy', 'priv': 'val_k7.npy'}


def pool(ms):
    return {rg: zf(np.mean([zf(np.load(R / m / FILE[rg]).astype(np.float64)[IDX]) for m in ms], 0)) for rg in RG}


P4 = pool(['t1', 't2', 't3', 's1'])
P6 = pool(['t1', 't2', 't3', 's1', 's2', 's3'])
S05 = {rg: zb[rg] + 0.3 * LAY for rg in RG}
S09 = {rg: S05[rg] + 0.05 * e10[rg] for rg in RG}
S10 = {rg: S09[rg] + 0.2 * LONG * e11[rg] for rg in RG}
print(
    f'Kish n_eff pub {neff("pub"):.0f} priv {neff("priv"):.0f} of {int(keep.sum())} scored feeds; Public has 8580 feeds',
    flush=True,
)
print('== A: sent steps on val (pub = val_k4 raked to Public, priv = val_k7 raked to Private)')
STEPS = [
    ('alt09=alt05+0.05e10j', S05, S09, +0.00030, lambda rg: e10[rg]),
    ('alt10=alt09+0.2long*e11j', S09, S10, +0.00020, lambda rg: LONG * e11[rg]),
    ('alt11=alt10+0.75skip(0/-1)', S10, {rg: S10[rg] + 0.75 * SKIP for rg in RG}, -0.00005, lambda rg: SKIP),
    ('alt12=alt10+0.2pool4', S10, {rg: S10[rg] + 0.06 * LAY + 0.2 * P4[rg] for rg in RG}, -0.00005, lambda rg: P4[rg]),
    ('alt15=alt10+0.3pool6', S10, {rg: S10[rg] + 0.3 * P6[rg] for rg in RG}, -0.00034, lambda rg: P6[rg]),
]
D15 = None
for nm, A, B, pubfact, add in STEPS:
    d = {rg: ndcg(B[rg]) - ndcg(A[rg]) for rg in ('pub', 'priv')}
    ch = top1(A['pub']) != top1(B['pub'])
    dp = d['pub'][keep]
    sd_feed = float(np.sqrt(np.average((d['pub'] - wm(d['pub'], 'pub')) ** 2, weights=W['pub'] * keep + 1e-12)))
    se_public = sd_feed / np.sqrt(8580)
    corr = wcorr(add('pub'), S10['pub'] if 'alt1' in nm[:5] else A['pub'])
    print(
        f'  {nm:26s} val pub {wm(d["pub"], "pub"):+.5f}±{wse(d["pub"], "pub"):.5f} priv {wm(d["priv"], "priv"):+.5f}±{wse(d["priv"], "priv"):.5f} | '
        f'Public fact {pubfact:+.5f}, Public-size SE {se_public:.5f} (fact/SE {pubfact / se_public:+.2f}) | top-1 changed {ch[keep[code[top1(A["pub"])]] if False else slice(None)].mean():.3f} | '
        f'corr(added, base) {corr:.3f} | share of |gain| from feeds with top-1 change {np.abs(d["pub"][ch]).sum() / max(np.abs(d["pub"]).sum(), 1e-12):.2f}',
        flush=True,
    )
    if nm.startswith('alt15'):
        D15 = d
print(
    '== B: placebo members (z(alt10) + 0.36 N(0,1), corr ~0.94, no information) through the R53 grid: 7 pools x {all,long,short} x w{.05,.1,.2,.3,.5}'
)
G = {'all': 1.0, 'long': LONG, 'short': 1 - LONG}
WS = (0.05, 0.1, 0.2, 0.3, 0.5)
N10 = {rg: ndcg(S10[rg]) for rg in ('pub', 'priv')}


def grid(PL):
    opts = {}
    for pn, P in PL.items():
        for g, gg in G.items():
            for w in WS:
                opts[f'{pn}:{g}@{w}'] = {rg: ndcg(S10[rg] + w * gg * P[rg]) - N10[rg] for rg in ('pub', 'priv')}
    return opts


def summarize(opts, tag):
    obj = {k: 0.3 * wm(v['pub'], 'pub') + 0.7 * wm(v['priv'], 'priv') for k, v in opts.items()}
    kb = max(obj, key=obj.get)
    v = opts[kb]
    npos_opts = sum(o > 0 for o in obj.values())
    reads = {'pub': [], 'priv': []}
    allo = dict(opts)
    allo['nothing'] = {rg: np.zeros(n) for rg in ('pub', 'priv')}
    for i, sd in enumerate(SIDES):
        k = max(allo, key=lambda o: 0.3 * wm(allo[o]['pub'], 'pub', sd) + 0.7 * wm(allo[o]['priv'], 'priv', sd))
        for rg in reads:
            reads[rg].append(wm(allo[k][rg], rg, SIDES[i ^ 1]))
    print(
        f'  {tag:10s} best fixed {kb:16s} pub {wm(v["pub"], "pub"):+.5f} ({sum(wm(v["pub"], "pub", h) > 0 for h in SIDES)}/6) priv {wm(v["priv"], "priv"):+.5f} '
        f'({sum(wm(v["priv"], "priv", h) > 0 for h in SIDES)}/6) | options > 0: {npos_opts}/{len(obj)} | honest pub {np.mean(reads["pub"]):+.5f} priv {np.mean(reads["priv"]):+.5f}',
        flush=True,
    )


zS = {rg: zf(S10[rg]) for rg in RG}
for s in range(2):
    rng = np.random.default_rng(100 + s)
    PL = {}
    for k in range(7):
        e = rng.standard_normal(len(code))
        PL[f'p{k}'] = {rg: zf(zS[rg] + 0.36 * e) for rg in ('pub', 'priv')}
    summarize(grid(PL), f'placebo{s}')
print(
    '  (real LN grid, R53: best fixed all6:all@0.3 pub +0.00046 (4/6) priv +0.00062 (5/6); honest pub -0.00016 priv -0.00010)'
)
print('== C: alt15 step by feed cold share (train-cold candidates) and length')
cold = C['cold'].astype(float)
csh = np.bincount(code, np.maximum(cold, 0), minlength=n) / cnt
for nm, m in {
    'cold<20%': csh < 0.2,
    'cold 20-50%': (csh >= 0.2) & (csh < 0.5),
    'cold>=50%': csh >= 0.5,
    'M<=60': Mf <= 60,
    'M61-120': (Mf > 60) & (Mf <= 120),
    'M>120': Mf > 120,
}.items():
    m = m.astype(float)
    print(
        f'  {nm:12s} share(pub w) {wm(m, "pub"):.3f} | pub {wm(D15["pub"], "pub", m):+.5f} priv {wm(D15["priv"], "priv", m):+.5f} | '
        f'contribution pub {wm(D15["pub"] * m, "pub"):+.5f}',
        flush=True,
    )
print('done')
