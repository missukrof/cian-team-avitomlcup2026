"""v6 22.11 p119: восстанавливается ли место кандидата в выдаче (pos) по его признакам. В train место известно (c_pos), в val и test — нет, а ленты там полные:
к просмотренной части добавлен непросмотренный хвост (≈ 23 % кандидатов), которого сеть при обучении не видела. Если место предсказуемо, хвост можно опускать.
На отложенных лентах train 3,0–3,15 млн: (1) ранговая корреляция внутри ленты между местом и каждым из признаков f1–f5 (и их знаком); (2) то же для длинных лент (>= 40);
(3) линейная проба: ранг места ~ ранги f1–f5 внутри ленты (R² по лентам); (4) как устроен pos: шаг, пропуски, начало.
python p119_pos_probe.py"""

import os, numpy as np

P = lambda *a: print(*a, flush=True)
D = os.path.expanduser('./cup3/data/train')
LO, HI = 3000000, 3150000
cl_all = np.load(f'{D}/c_len.npy').astype(np.int64)
off_all = np.concatenate([[0], np.cumsum(cl_all)])
a, b = int(off_all[LO]), int(off_all[HI])
cl = cl_all[LO:HI]
off = np.concatenate([[0], np.cumsum(cl)])
nf = len(cl)
n = b - a
pos = np.asarray(np.load(f'{D}/c_pos.npy', mmap_mode='r')[a:b]).astype(np.float64)
F = np.asarray(np.load(f'{D}/c_f.npy', mmap_mode='r')[a:b]).astype(np.float64)
y = np.asarray(np.load(f'{D}/c_y.npy', mmap_mode='r')[a:b]).astype(np.float64)
P(
    'строк',
    n,
    'лент',
    nf,
    'c_f',
    F.shape,
    'pos: min',
    pos.min(),
    'max',
    pos.max(),
    'доля целых',
    float((pos == np.round(pos)).mean()),
)
fid = np.repeat(np.arange(nf), cl)
fsum = lambda v: np.add.reduceat(v, off[:-1])
first = pos[off[:-1]]
last = pos[off[1:] - 1]
P(
    f'pos первого кандидата в файле: 0 у {(first == 0).mean():.3f} лент; pos упорядочен по файлу у {np.mean([np.all(np.diff(pos[off[i] : off[i + 1]]) > 0) for i in range(0, nf, 50)]):.3f} лент; (max pos + 1) / длина ленты: медиана {np.median((fsum(np.zeros(n)) + np.maximum.reduceat(pos, off[:-1]) + 1) / cl):.3f}'
)


def rk(v):  # ранг внутри ленты, 0…1
    o = np.lexsort((v, fid))
    r = np.empty(n)
    r[o] = np.arange(n) - np.repeat(off[:-1], cl)
    return r / np.maximum(np.repeat(cl, cl) - 1, 1)


rp = rk(pos)
R = np.stack([rk(F[:, j]) for j in range(F.shape[1])], 1)


def corr_feed(u, v, m):  # средняя по лентам корреляция Пирсона рангов (= Спирмен), только ленты из маски
    mu = fsum(u) / cl
    mv = fsum(v) / cl
    du = u - mu[fid]
    dv = v - mv[fid]
    num = fsum(du * dv)
    den = np.sqrt(fsum(du * du) * fsum(dv * dv))
    c = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    return float(np.nanmean(c[m]))


ALL = cl >= 5
LONG = cl >= 40
P('ранговая корреляция места с признаком внутри ленты (все ленты >= 5 | ленты >= 40 кандидатов):')
for j in range(F.shape[1]):
    P(
        f'  f{j + 1}: {corr_feed(rp, R[:, j], ALL):+.3f} | {corr_feed(rp, R[:, j], LONG):+.3f}   доля нулей {float((F[:, j] == 0).mean()):.3f}, различных значений в выборке {len(np.unique(F[::997, j]))}'
    )
P(f'  клик (для масштаба): {corr_feed(rp, y, ALL):+.3f} | {corr_feed(rp, y, LONG):+.3f}')
X = np.concatenate([R, np.ones((n, 1))], 1)
m = np.repeat(LONG, cl)
w, *_ = np.linalg.lstsq(X[m][::7], rp[m][::7], rcond=None)
pr = X @ w
P(
    'линейная проба ранг места ~ ранги f1–f5 (обучена на каждой 7-й строке длинных лент): веса',
    np.round(w, 3),
    f'; корреляция предсказания с местом внутри ленты: {corr_feed(rp, pr, ALL):+.3f} | {corr_feed(rp, pr, LONG):+.3f}',
)
P('P119_DONE')
