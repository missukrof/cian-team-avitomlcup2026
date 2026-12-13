"""v6 21.11 p93: сравнение рецептов сетей на отложенных лентах train — прежде всего на поздней части (аналог private).
Разбиение test хронологическое: private — поздние ≈ 70 % лент. Отложенные ленты делятся по доле прошедшего времени своего блока дней.
Берутся все сети, у которых на шаре есть hold.npy нужной длины. Опора — сети с X2 без самообучения (…_h_s77, …_h_s78).
Столбцы: все | поздние 70 % | последняя треть | ранние 30 % | покрытие < 20 %. Разности — к среднему по лентам двух опорных сетей, ×1e-4 ± ошибка (парная, по лентам).
Затем — как растёт семейство сетей с X2 с числом сетей (среднее z), на всех лентах и на поздних 70 %.
python p93_recipes.py [сеть ...]      (без аргументов — все найденные)"""

import sys, os, glob, time, numpy as np

t0 = time.time()
P = lambda *a: print(*a, flush=True)
RUNS = os.path.expandvars('$SASHA_STORE/avito_cup_v6/runs')
D = os.path.expanduser('./cup3/data/train')
LO = 3000000
REF = ['v6k_x2_pd045_drop00_h_s77', 'v6k_x2_pd045_drop00_h_s78']
names = sys.argv[1:] or sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(f'{RUNS}/*/hold.npy'))
cl_all = np.load(f'{D}/c_len.npy').astype(np.int64)
off_all = np.concatenate([[0], np.cumsum(cl_all)])
ts_all = np.load(f'{D}/ts.npy').astype(np.int64)
a = int(off_all[LO])
hi = LO + 150000
b = int(off_all[hi])
nrows = b - a
nf = hi - LO
S = {}
for n in names:
    v = np.load(f'{RUNS}/{n}/hold.npy').astype(np.float64).ravel()
    if len(v) == nrows and np.isfinite(v).all():
        S[n] = v
    else:
        P(f'пропущена {n}: строк {len(v)}')
cl = cl_all[LO:hi]
off = np.concatenate([[0], np.cumsum(cl)])
fid = np.repeat(np.arange(nf), cl)
ts = ts_all[LO:hi]
y = np.asarray(np.load(f'{D}/c_y.npy', mmap_mode='r')[a:b]).astype(np.float64)
X = np.load('./tmp/v6_kek/x2/train_x2_all_i8.npy', mmap_mode='r')
cov = np.asarray(X[a:b, 36]) > 0
fsum = lambda v: np.add.reduceat(v, off[:-1])
fc = fsum(cov.astype(np.float64)) / cl
day_all = (ts_all + 3 * 3600) // 86400
d0 = int(day_all.min())
day = (ts + 3 * 3600) // 86400 - d0
bstart = np.where(day <= 3, 0, np.where(day <= 8, 4, 11))
blen = np.where(day <= 3, 4, np.where(day <= 8, 5, 3))
pos = ((ts + 3 * 3600) - (d0 + bstart) * 86400) / (blen * 86400.0)
SEG = [
    ('все', np.ones(nf, bool)),
    ('поздние 70 %', pos >= 0.30),
    ('последняя треть', pos >= 0.65),
    ('ранние 30 %', pos < 0.30),
    ('покрытие < 20 %', fc < 0.2),
]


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
ND = {n: nd(z) for n, z in Z.items()}
ref = np.mean([ND[n] for n in REF if n in ND], 0) if any(n in ND for n in REF) else None
P('столбцы: ' + ' | '.join(nm for nm, _ in SEG))
P(f'доли лент: ' + ', '.join(f'{nm} {m.mean():.3f}' for nm, m in SEG[1:]))
if ref is not None:
    P(f'опора (среднее по лентам двух сетей без самообучения): {lev(ref)}')
for n in sorted(ND, key=lambda k: -ND[k][SEG[1][1]].mean()):
    P(f'  {n:<36} {lev(ND[n])}' + (f'   к опоре: {dif(ND[n], ref)}' if ref is not None and n not in REF else ''))
KX = [n for n in ND if '_x2_' in n and 'nox2' not in n]
K0 = [n for n in ND if 'nox2' in n]
if len(KX) >= 2:
    P('\nсемейство сетей с X2 по числу сетей (в порядке убывания метрики на поздних 70 %; среднее z):')
    order = sorted(KX, key=lambda k: -ND[k][SEG[1][1]].mean())
    prev = None
    for k in range(1, len(order) + 1):
        x = nd(zf(np.mean([Z[n] for n in order[:k]], 0)))
        P(f'  {k:2d} сетей: {lev(x)}' + (f'   прирост: {dif(x, prev)}' if prev is not None else ''))
        prev = x
    if K0:
        m0 = zf(np.mean([Z[n] for n in K0], 0))
        mk = zf(np.mean([Z[n] for n in KX], 0))
        P(f'\nсмесь всех сетей с X2 ({len(KX)}) и без X2 ({len(K0)}), доля веса сетей с X2:')
        base = None
        for w in (0.5, 0.625, 0.75, 0.875, 1.0):
            x = nd(zf(w * mk + (1 - w) * m0))
            base = x if w == 0.75 else base
            P(f'  w {w:5.3f}: {lev(x)}')
P(f'P93_DONE ({time.time() - t0:.0f} с)')
