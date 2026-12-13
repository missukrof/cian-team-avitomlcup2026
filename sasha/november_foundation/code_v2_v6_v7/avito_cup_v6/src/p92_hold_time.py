"""v6 21.11 p92: прибор на отложенных лентах train в разрезе по времени внутри блока — аналог хронологического разбиения test на public и private.
Признаки будущих показов у train считались внутри блоков подряд идущих дней (дни 1–4, 5–9, 11–13), будущие показы — только до конца блока.
Test устроен так же (4 дня подряд), и если public — первые 30 % лент по времени, то у public «будущего» внутри test много, а у private — мало.
Здесь отложенные ленты делятся по доле прошедшего времени блока: ранние 30 % (как public) и поздние 70 % (как private; отдельно 30–65 % и 65–100 %).
По каждой части: покрытие, уровень сетей без X2 и с X2, выигрыш от X2, оптимальная доля веса сетей с X2 и цена отхода от неё.
python p92_hold_time.py <сети с X2 ...> -- <сети без X2 ...>"""

import sys, os, time, numpy as np

t0 = time.time()
P = lambda *a: print(*a, flush=True)
args = sys.argv[1:]
sep = args.index('--')
KX = args[:sep]
K0 = args[sep + 1 :]
RUNS = os.path.expandvars('$SASHA_STORE/avito_cup_v6/runs')
D = os.path.expanduser('./cup3/data/train')
LO = 3000000
cl_all = np.load(f'{D}/c_len.npy').astype(np.int64)
off_all = np.concatenate([[0], np.cumsum(cl_all)])
ts_all = np.load(f'{D}/ts.npy').astype(np.int64)
S = {n: np.load(f'{RUNS}/{n}/hold.npy').astype(np.float64).ravel() for n in KX + K0}
nrows = len(next(iter(S.values())))
a = int(off_all[LO])
hi = int(np.searchsorted(off_all, a + nrows))
assert off_all[hi] - a == nrows
b = a + nrows
nf = hi - LO
cl = cl_all[LO:hi]
off = np.concatenate([[0], np.cumsum(cl)])
fid = np.repeat(np.arange(nf), cl)
ts = ts_all[LO:hi]
y = np.asarray(np.load(f'{D}/c_y.npy', mmap_mode='r')[a:b]).astype(np.float64)
X = np.asarray(np.load('./tmp/v6_kek/x2/train_x2_all_i8.npy', mmap_mode='r')[a:b])
cov = X[:, 36] > 0
corr = X[:, 30].astype(np.float64) / 25.0
fsum = lambda v: np.add.reduceat(v, off[:-1])
fc = fsum(cov.astype(np.float64)) / cl
# блоки дней: сутки МСК от первого дня train; блок 1 — дни 0–3, блок 2 — дни 4–8, блок 3 — дни 11–13
day_all = (ts_all + 3 * 3600) // 86400
d0 = int(day_all.min())
day = (ts + 3 * 3600) // 86400 - d0
bstart = np.where(day <= 3, 0, np.where(day <= 8, 4, 11))
blen = np.where(day <= 3, 4, np.where(day <= 8, 5, 3))
pos = ((ts + 3 * 3600) - (d0 + bstart) * 86400) / (blen * 86400.0)
assert pos.min() >= 0 and pos.max() <= 1.0001, (pos.min(), pos.max())
SEG = [
    ('все', np.ones(nf, bool)),
    ('ранние 30 % (как public)', pos < 0.30),
    ('поздние 70 % (как private)', pos >= 0.30),
    ('  30–65 %', (pos >= 0.30) & (pos < 0.65)),
    ('  65–100 %', pos >= 0.65),
]
P(
    f'отложенные ленты {nf}; блоки: дни 1–4 — {(bstart == 0).mean():.3f}, дни 5–9 — {(bstart == 4).mean():.3f}, дни 11–13 — {(bstart == 11).mean():.3f}'
)
P(
    'покрытие по времени внутри блока: '
    + '; '.join(
        f'{nm.strip()}: лент {m.mean():.3f}, покрыто строк {cov[np.repeat(m, cl)].mean():.3f}, лент с покрытием >= 20 % {(fc[m] >= 0.2).mean():.3f}'
        for nm, m in SEG
    )
)
P('для сравнения test: public — покрыто строк 0,254, лент с покрытием >= 20 % 0,666; private — 0,147 и 0,278')


def zf(s):
    m = fsum(s) / cl
    v = fsum(s * s) / cl - m * m
    sd = np.sqrt(np.maximum(v, 1e-12))
    return (s - m[fid]) / sd[fid]


rng = np.random.default_rng(0)
tie7 = rng.random(nrows) * 1e-7
disc_cum = np.concatenate([[0], np.cumsum(1.0 / np.log2(np.arange(int(cl.max())) + 2.0))])
npos = fsum(y).astype(np.int64)
idcg = disc_cum[npos]
rank0 = np.arange(nrows) - np.repeat(off[:-1], cl)
disc = 1.0 / np.log2(rank0 + 2.0)
fkey = fid.astype(np.float64) * 256.0


def nd(score):
    o = np.argsort(fkey - np.clip(score, -100.0, 100.0) + tie7, kind='stable')
    dcg = np.add.reduceat(y[o] * disc, off[:-1])
    return np.where(idcg > 0, dcg / np.maximum(idcg, 1e-12), 0.0)


lev = lambda x: ' | '.join(f'{x[m].mean():.5f}' for _, m in SEG)
dif = lambda x, r: ' | '.join(
    '{0:+6.1f}±{1:3.1f}'.format((x - r)[m].mean() * 1e4, (x - r)[m].std(ddof=1) / np.sqrt(m.sum()) * 1e4)
    for _, m in SEG
)
Z = {n: zf(v) for n, v in S.items()}
m0 = zf(np.mean([Z[n] for n in K0], 0))
mk = zf(np.mean([Z[n] for n in KX], 0))
P('\nстолбцы: ' + ' | '.join(nm.strip() for nm, _ in SEG))
n0 = nd(m0)
nk = nd(mk)
P(f'семейство без X2 ({len(K0)} сети):        {lev(n0)}')
P(f'семейство с X2 ({len(KX)} сети):         {lev(nk)}')
P(f'  выигрыш от X2:                  {dif(nk, n0)}')
AW = (0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.15)


def best(base, m=None):
    out = [(aw, nd(base + aw * corr)) for aw in AW]
    j = int(np.argmax([(x.mean() if m is None else x[m].mean()) for _, x in out]))
    return out[j]


b0 = best(m0)
P(f'без X2 + поправка (a {b0[0]}):          {lev(b0[1])};  поправка даёт {dif(b0[1], n0)}')
P(f'  сети с X2 − [без X2 + поправка]: {dif(nk, b0[1])}')
P('\nдоля веса сетей с X2 в смеси (поправка с лучшим общим весом), разность к доле 0,75:')
R = {w: best(zf(w * mk + (1 - w) * m0)) for w in (0.0, 0.25, 0.5, 0.625, 0.75, 0.875, 1.0)}
for w, (aw, x) in R.items():
    P(f'  w {w:5.3f} (a {aw:4.2f}): {lev(x)}' + ('' if w == 0.75 else f';  к 0,75: {dif(x, R[0.75][1])}'))
P('\nаналог ночных шагов (доля сетей с X2): 0,5 → 0,75 и 0,75 → 0,875')
P(f'  0,5 → 0,75:   {dif(R[0.75][1], R[0.5][1])}')
P(f'  0,75 → 0,875: {dif(R[0.875][1], R[0.75][1])}')
P(f'  0 → 0,75:     {dif(R[0.75][1], R[0.0][1])}')
e = R[0.75][1] - R[0.5][1]
pub = e[SEG[1][1]].mean()
prv = e[SEG[2][1]].mean()
P(f'  отношение эффекта шага 0,5 → 0,75 на поздних 70 % к ранним 30 %: {prv / pub:.2f}')
e = nk - n0
P(
    f'  отношение выигрыша от X2 (семейство) на поздних 70 % к ранним 30 %: {e[SEG[2][1]].mean() / e[SEG[1][1]].mean():.2f}'
)
P(f'P92_DONE ({time.time() - t0:.0f} с)')
