"""v6 22.11 p120: выход вспомогательной головы «порядок прода» как поправка к скору кликов на лентах вида test.
Гипотеза: ленты val и test полные (просмотренная часть + непросмотренный хвост ≈ 23 % кандидатов), сеть училась только на просмотренных кандидатах train.
Голова порядка (head2: общий порядок показа; head3: порядок внутри категории) предсказывает место кандидата в выдаче прода; кандидаты, которых прод поставил далеко,
на test чаще непросмотренные и кликнуты быть не могут. Проверка: NDCG(z кликов + γ · z головы) на val при разных γ — с выбором γ на одном дне и оценкой на другом;
контроль — отложенные ленты train (хвоста нет: поправка помогать не должна). Там же — насколько голова восстанавливает место (ранговая корреляция с pos внутри ленты).
Вход: каталог с val_aux.npy и hold_aux.npy (столбцы: клики, общий порядок, порядок внутри категории; cup3_v6m.py --stage aux), число отложенных лент.
python p120_aux_prior.py <каталог> <число отложенных лент>"""

import sys, os, numpy as np

P = lambda *a: print(*a, flush=True)
A = sys.argv[1]
NH = int(sys.argv[2])
D = os.path.expanduser('./cup3/data')


def prep(cl, y):
    off = np.concatenate([[0], np.cumsum(cl)])
    nf = len(cl)
    n = int(off[-1])
    fid = np.repeat(np.arange(nf), cl)
    fsum = lambda v: np.add.reduceat(v, off[:-1])

    def zf(s):
        m = fsum(s) / cl
        v = fsum(s * s) / cl - m * m
        return (s - m[fid]) / np.sqrt(np.maximum(v, 1e-12))[fid]

    rng = np.random.default_rng(0)
    tie = rng.random(n) * 1e-7
    dc = np.concatenate([[0], np.cumsum(1.0 / np.log2(np.arange(int(cl.max())) + 2.0))])
    idcg = dc[fsum(y).astype(np.int64)]
    rank0 = np.arange(n) - np.repeat(off[:-1], cl)
    disc = 1.0 / np.log2(rank0 + 2.0)
    fkey = fid.astype(np.float64) * 256.0

    def nd(sc):
        o = np.argsort(fkey - np.clip(sc, -100.0, 100.0) + tie, kind='stable')
        dcg = np.add.reduceat(y[o] * disc, off[:-1])
        return np.where(idcg > 0, dcg / np.maximum(idcg, 1e-12), 0.0)

    def rk(v):  # ранг внутри ленты по убыванию, 0…1
        o = np.lexsort((-v, fid))
        r = np.empty(n)
        r[o] = rank0
        return r / np.maximum(np.repeat(cl, cl) - 1, 1)

    def spear(u, v):
        ru, rv = rk(u), rk(v)
        mu = fsum(ru) / cl
        mv = fsum(rv) / cl
        du = ru - mu[fid]
        dv = rv - mv[fid]
        den = np.sqrt(fsum(du * du) * fsum(dv * dv))
        c = np.where(den > 0, fsum(du * dv) / np.maximum(den, 1e-12), np.nan)
        return c

    return off, nf, n, fid, fsum, zf, nd, rk, spear


GAM = (-0.3, -0.15, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.5)


def table(name, S, zf, nd, SEG, pick=None):
    zc, z2, z3 = zf(S[:, 0]), zf(S[:, 1]), zf(S[:, 2])
    base = nd(zc)
    lev = lambda x: ' | '.join(f'{x[m].mean():.5f}' for _, m in SEG)
    dif = lambda x: ' | '.join(
        '{0:+6.1f}±{1:3.1f}'.format((x - base)[m].mean() * 1e4, (x - base)[m].std(ddof=1) / np.sqrt(m.sum()) * 1e4)
        for _, m in SEG
    )
    P(f'\n== {name}: столбцы ' + ' | '.join(nm for nm, _ in SEG))
    P('лент: ' + ' | '.join(str(int(m.sum())) for _, m in SEG))
    P(f'  скор кликов:                 {lev(base)}')
    P(f'  голова общего порядка одна:  {lev(nd(z2))}')
    P(f'  голова порядка в категории:  {lev(nd(z3))}')
    res = {}
    for lab, zz in (('общий порядок', z2), ('порядок в категории', z3), ('обе головы поровну', zf(z2 + z3))):
        P(f'  клики + γ · {lab}:')
        for g in GAM:
            x = nd(zc + g * zz)
            res[(lab, g)] = x
            P(f'    γ {g:+5.2f}: {dif(x)}')
    if pick:  # выбор γ на одном дне, оценка на другом
        (na, ma), (nb, mb) = pick
        for lab in ('общий порядок', 'порядок в категории', 'обе головы поровну'):
            ga = max(GAM, key=lambda g: res[(lab, g)][ma].mean())
            gb = max(GAM, key=lambda g: res[(lab, g)][mb].mean())
            d1 = (res[(lab, ga)] - base)[mb]
            d2 = (res[(lab, gb)] - base)[ma]
            d = np.concatenate([d1, d2])
            P(
                f'  {lab}: γ по «{na}» = {ga:+.2f} → на «{nb}» {d1.mean() * 1e4:+.1f}; γ по «{nb}» = {gb:+.2f} → на «{na}» {d2.mean() * 1e4:+.1f}; вместе {d.mean() * 1e4:+.1f} ± {d.std(ddof=1) / np.sqrt(len(d)) * 1e4:.1f}'
            )
    return zc, z2, z3


# val
cl = np.load(f'{D}/val/c_len.npy').astype(np.int64)
y = np.load(f'{D}/val/c_y.npy').astype(np.float64)
ts = np.load(f'{D}/val/ts.npy').astype(np.int64)
off, nf, n, fid, fsum, zf, nd, rk, spear = prep(cl, y)
S = np.load(f'{A}/val_aux.npy').astype(np.float64)
assert len(S) == n, (len(S), n)
cov = np.asarray(np.load('./tmp/v6_kek/x2/val_x2_i8.npy', mmap_mode='r')[:, 36]) > 0
fc = fsum(cov.astype(np.float64)) / cl
day = (ts + 10800) // 86400
d0 = int(day.min())
SEG = [
    ('весь val', np.ones(nf, bool)),
    ('22.09', day == d0),
    ('24.09', day > d0),
    ('покрытие < 20 %', fc < 0.2),
    ('покрытие >= 20 %', fc >= 0.2),
    ('лента >= 80 кандидатов', cl >= 80),
    ('лента < 40', cl < 40),
]
zc, z2, z3 = table('val (ленты полные, как test)', S, zf, nd, SEG, pick=(('22.09', day == d0), ('24.09', day > d0)))
c23 = spear(S[:, 1], S[:, 2])
cc2 = spear(S[:, 0], S[:, 1])
P(
    f'  ранговая корреляция внутри ленты: голова общего порядка с головой порядка в категории {np.nanmean(c23):+.3f}; скор кликов с головой общего порядка {np.nanmean(cc2):+.3f}'
)
# отложенные ленты train (первые NH лент с 3 000 000)
if NH > 0 and os.path.exists(f'{A}/hold_aux.npy'):
    cla = np.load(f'{D}/train/c_len.npy').astype(np.int64)
    offa = np.concatenate([[0], np.cumsum(cla)])
    LO = 3000000
    a_, b_ = int(offa[LO]), int(offa[LO + NH])
    cl = cla[LO : LO + NH]
    y = np.asarray(np.load(f'{D}/train/c_y.npy', mmap_mode='r')[a_:b_]).astype(np.float64)
    pos = np.asarray(np.load(f'{D}/train/c_pos.npy', mmap_mode='r')[a_:b_]).astype(np.float64)
    off, nf, n, fid, fsum, zf, nd, rk, spear = prep(cl, y)
    S = np.load(f'{A}/hold_aux.npy').astype(np.float64)
    assert len(S) == n, (len(S), n)
    SEGH = [('все отложенные', np.ones(nf, bool)), ('лента >= 80', cl >= 80), ('лента < 40', cl < 40)]
    table('отложенные ленты train (только просмотренные кандидаты) — контроль', S, zf, nd, SEGH)
    for lab, j in (('голова общего порядка', 1), ('голова порядка в категории', 2), ('скор кликов', 0)):
        c = spear(S[:, j], -pos)
        P(
            f'  ранговая корреляция с местом в выдаче (−pos) внутри ленты, {lab}: все {np.nanmean(c):+.3f}; ленты >= 80 {np.nanmean(c[cl >= 80]):+.3f}; ленты < 40 {np.nanmean(c[cl < 40]):+.3f}'
        )
P('P120_DONE')
