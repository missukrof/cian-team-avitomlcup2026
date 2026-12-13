"""v6 22.11 p108: рецепты сетей БЕЗ признаков будущих показов на прежнем приборе (случайные отложенные ленты 3 000 000…3 149 999) — парные разности к опорным
сетям без X2 тех же сидов (v6k_nox2_pd045_drop00_h_s79 / _s80), ×1e-4 ± ошибка по лентам. Столбцы: все | поздние 70 % | последняя треть | ранние 30 % | покрытие < 20 %,
затем по дню ленты: 06–08.09 | 09–11.09 | 12–14.09 | 15–17.09 | 18–19.09 (у рецептов без таблиц по всему train утечки будущего нет, разрез — для сверки).
python p108_nox2_recipe.py <сеть> [<сеть> ...]"""

import os, sys, time, numpy as np

t0 = time.time()
P = lambda *a: print(*a, flush=True)
RUNS = os.path.expandvars('$SASHA_STORE/avito_cup_v6/runs')
D = os.path.expanduser('./cup3/data/train')
LO = 3000000
NH = 150000
cl_all = np.load(f'{D}/c_len.npy').astype(np.int64)
off_all = np.concatenate([[0], np.cumsum(cl_all)])
ts = np.load(f'{D}/ts.npy').astype(np.int64)[LO : LO + NH]
a, b = int(off_all[LO]), int(off_all[LO + NH])
nrows = b - a
cl = cl_all[LO : LO + NH]
off = np.concatenate([[0], np.cumsum(cl)])
fid = np.repeat(np.arange(NH), cl)
y = np.asarray(np.load(f'{D}/c_y.npy', mmap_mode='r')[a:b]).astype(np.float64)
fsum = lambda v: np.add.reduceat(v, off[:-1])
X = np.load('./tmp/v6_kek/x2/train_x2_all_i8.npy', mmap_mode='r')
fc = fsum((np.asarray(X[a:b, 36]) > 0).astype(np.float64)) / cl
r = np.empty(NH)
r[np.argsort(ts, kind='stable')] = (np.arange(NH) + 0.5) / NH
day = ts // 86400 - 20702  # как в p98: день 0 = 20702
SEG = [
    ('все', np.ones(NH, bool)),
    ('поздние 70 %', r >= 0.30),
    ('последняя треть', r >= 0.631),
    ('ранние 30 %', r < 0.30),
    ('покрытие < 20 %', fc < 0.2),
]
DAY = [
    ('06–08.09', day <= 2),
    ('09–11.09', (day >= 3) & (day <= 5)),
    ('12–14.09', (day >= 6) & (day <= 8)),
    ('15–17.09', (day >= 9) & (day <= 11)),
    ('18–19.09', day >= 12),
]
rng = np.random.default_rng(0)
tie7 = rng.random(nrows) * 1e-7
disc_cum = np.concatenate([[0], np.cumsum(1.0 / np.log2(np.arange(int(cl.max())) + 2.0))])
npos = fsum(y).astype(np.int64)
idcg = disc_cum[npos]
rank0 = np.arange(nrows) - np.repeat(off[:-1], cl)
disc = 1.0 / np.log2(rank0 + 2.0)
fkey = fid.astype(np.float64) * 256.0


def nd(n):
    s = np.load(f'{RUNS}/{n}/hold.npy').astype(np.float64).ravel()
    assert len(s) == nrows, (n, len(s))
    o = np.argsort(fkey - np.clip(s, -100.0, 100.0) + tie7, kind='stable')
    dcg = np.add.reduceat(y[o] * disc, off[:-1])
    return np.where(idcg > 0, dcg / np.maximum(idcg, 1e-12), 0.0)


dif = lambda d, S: ' | '.join(
    '{0:+6.1f}±{1:3.1f}'.format(d[m].mean() * 1e4, d[m].std(ddof=1) / np.sqrt(max(m.sum(), 2)) * 1e4) for _, m in S
)
R = {s: nd(f'v6k_nox2_pd045_drop00_h_s{s}') for s in (79, 80)}
rm = 0.5 * (R[79] + R[80])
P('столбцы: ' + ' | '.join(n for n, _ in SEG) + '   ||   ' + ' | '.join(n for n, _ in DAY))
P('лент: ' + ' | '.join(str(int(m.sum())) for _, m in SEG) + '   ||   ' + ' | '.join(str(int(m.sum())) for _, m in DAY))
P(
    f'опорные без X2: s79 {R[79].mean():.5f}, s80 {R[80].mean():.5f}; разность сидов s80 − s79: {dif(R[80] - R[79], SEG)}'
)
for n in sys.argv[1:]:
    if not os.path.exists(f'{RUNS}/{n}/hold.npy'):
        P(f'нет {n}')
        continue
    x = nd(n)
    sd = int(n.rsplit('_s', 1)[1])
    P(f'{n}: {x.mean():.5f}')
    if sd in R:
        P(f'  к опорной того же сида (s{sd}): {dif(x - R[sd], SEG)}   ||   {dif(x - R[sd], DAY)}')
    P(f'  к среднему двух опорных:        {dif(x - rm, SEG)}   ||   {dif(x - rm, DAY)}')
P(f'P108_DONE ({time.time() - t0:.0f} с)')
