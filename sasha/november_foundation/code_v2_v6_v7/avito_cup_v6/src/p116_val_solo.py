"""v6 22.11 p116: одиночные сети на val (ленты устроены как test: полные, без порядка показа) — парные разности к опорной сети.
Зачем: отложенные ленты и проверка «вперёд» устроены как train (ленты обрезаны), для входов «показы в чужих лентах» (X2, журнал) они завышают величину.
Val — единственные размеченные ленты вида test; одиночная сеть на нём шумит (± 4…5 на разность двух сетей), поэтому сравнивать семействами и парно.
Столбцы: весь val | 22.09 | 24.09 | покрытие < 20 % | покрытие >= 20 %. Разности ×1e-4 ± ошибка (парная, по лентам).
python p116_val_solo.py <опорная сеть или несколько через запятую> <сеть> [<сеть> ...]      (имена — каталоги runs/ на шаре с val_zs.npy)"""

import sys, os, numpy as np

P = lambda *a: print(*a, flush=True)
RUNS = os.path.expandvars('$SASHA_STORE/avito_cup_v6/runs')
D = os.path.expanduser('./cup3/data/val')
cl = np.load(f'{D}/c_len.npy').astype(np.int64)
off = np.concatenate([[0], np.cumsum(cl)])
nf = len(cl)
nrows = int(off[-1])
fid = np.repeat(np.arange(nf), cl)
ts = np.load(f'{D}/ts.npy').astype(np.int64)
y = np.load(f'{D}/c_y.npy').astype(np.float64)
cov = np.asarray(np.load('./tmp/v6_kek/x2/val_x2_i8.npy', mmap_mode='r')[:, 36]) > 0
fsum = lambda v: np.add.reduceat(v, off[:-1])
fc = fsum(cov.astype(np.float64)) / cl
day = (ts + 10800) // 86400
d0 = int(day.min())
SEG = [
    ('весь val', np.ones(nf, bool)),
    ('22.09', day == d0),
    ('24.09', day > d0),
    ('покрытие < 20 %', fc < 0.2),
    ('покрытие >= 20 %', fc >= 0.2),
]


def zf(s):
    m = fsum(s) / cl
    v = fsum(s * s) / cl - m * m
    return (s - m[fid]) / np.sqrt(np.maximum(v, 1e-12))[fid]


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


def load(n):
    v = np.load(f'{RUNS}/{n}/val_zs.npy').astype(np.float64).ravel()
    assert len(v) == nrows and np.isfinite(v).all(), n
    return zf(v)


refs = sys.argv[1].split(',')
nets = sys.argv[2:]
Z = {n: load(n) for n in refs + nets}
ND = {n: nd(z) for n, z in Z.items()}
P('столбцы: ' + ' | '.join(nm for nm, _ in SEG))
P('лент: ' + ' | '.join(str(int(m.sum())) for _, m in SEG))
r1 = np.mean([ND[n] for n in refs], 0)
zr = zf(np.mean([Z[n] for n in refs], 0))
rf = nd(zr)
P(f'опора ({len(refs)}): ' + ' '.join(refs))
P(f'  среднее одиночных: {lev(r1)}')
P(f'  вместе (среднее z): {lev(rf)}')
for n in nets:
    P(f'{n}: {lev(ND[n])}')
    P(f'    к среднему одиночных опорных: {dif(ND[n], r1)}')
    P(
        f'    третьей / добавкой к опорным (поровну по сетям), к опорным вместе: {dif(nd(zf((len(refs) * zr + Z[n]) / (len(refs) + 1))), rf)}'
    )
P('P116_DONE')
