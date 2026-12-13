import sys, numpy as np, polars as pl
from pathlib import Path

Z = np.load(sys.argv[1])
R = Path(sys.argv[2])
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
rows = np.load(R / 'rows_val.npz')
L = pl.DataFrame(
    {'feed_id': rows['feed_id'].astype(np.int64), 'item_id': rows['item_id'].astype(np.int64)}
).with_row_index('_l')
J = K.join(L, on=['feed_id', 'item_id'], how='left').sort('_r')
assert J['_l'].null_count() == 0
IDX = J['_l'].to_numpy()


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
        f'  {name:24s} '
        + ' | '.join(
            f'{rg} {wm(d[rg], rg):+.5f}±{wse(d[rg], rg):.5f} ({sum(wm(d[rg], rg, h) > 0 for h in SIDES)}/6)'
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
S10 = {rg: zb[rg] + 0.3 * LAY + 0.05 * zf(Z[f'e10j_{rg}']) + 0.2 * LONG * zf(Z[f'e11j_{rg}']) for rg in RG}
N10 = {rg: ndcg(S10[rg]) for rg in RG}
print('alt10 levels: ' + ' '.join(f'{rg} {wm(N10[rg], rg):.5f}' for rg in RG), flush=True)
FILE = {'fresh': 'val_fresh.npy', 'pub': 'val_k4.npy', 'priv': 'val_k7.npy'}


def mem(m):
    ft = m.endswith('ft')
    d = m[:-2] if ft else m
    return {rg: zf(np.load(R / d / (('ft_' if ft else '') + FILE[rg])).astype(np.float64)[IDX]) for rg in RG}


MEM = {m: mem(m) for m in ['t1', 't2', 't3', 's1', 's2', 's3', 'd1', 't1ft', 's1ft', 's2ft', 's3ft']}
for m, x in MEM.items():
    print(
        f'  single {m:5s} '
        + ' '.join(f'{rg} {wm(ndcg(x[rg]), rg):.5f}' for rg in RG)
        + f' | corr alt10 pub {np.corrcoef(x["pub"], S10["pub"])[0, 1]:.4f}',
        flush=True,
    )
POOLS = {
    's123': ['s1', 's2', 's3'],
    's123ft': ['s1ft', 's2ft', 's3ft'],
    's123mix': ['s1', 's2', 's3', 's1ft', 's2ft', 's3ft'],
    'all6': ['t1', 't2', 't3', 's1', 's2', 's3'],
    'all6ft': ['t1', 't2', 't3', 's1', 's2', 's3', 't1ft', 's1ft', 's2ft', 's3ft'],
    't123s1': ['t1', 't2', 't3', 's1'],
    'd1': ['d1'],
}
allopts = {'nothing': {rg: np.zeros(n) for rg in RG}}
for pn, ms in POOLS.items():
    P = {rg: zf(np.mean([MEM[m][rg] for m in ms], 0)) for rg in RG}
    print(
        f'== pool {pn}: single '
        + ' '.join(f'{rg} {wm(ndcg(P[rg]), rg):.5f}' for rg in RG)
        + f' | corr alt10 pub {np.corrcoef(P["pub"], S10["pub"])[0, 1]:.4f}',
        flush=True,
    )
    opts = {'nothing': allopts['nothing']}
    for g, G in {'all': 1.0, 'long': LONG, 'short': 1 - LONG}.items():
        for w in (0.05, 0.1, 0.2, 0.3, 0.5):
            d = {rg: ndcg(S10[rg] + w * G * P[rg]) - N10[rg] for rg in RG}
            opts[f'{pn}:{g}@{w}'] = allopts[f'{pn}:{g}@{w}'] = d
            if g == 'all' or w == 0.2:
                show(f'{pn}:{g}@{w}', d)
    honest(opts, pn)
honest(allopts, 'ALL POOLS')
