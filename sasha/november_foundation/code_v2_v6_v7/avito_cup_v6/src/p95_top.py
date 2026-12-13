"""v6 21.11 p95 (голова — как у p84): группа из лучших сетей с нуля (отбор по поздним 70 % отложенных лент, p93) вместо всех подряд — к лучшему файлу и к файлу 6.
На отложенных лентах семейство из 4 лучших сетей выше семейства из 10 на +3,5 | +5,0 (слабые сети разбавляют). Аргументы: U17 и вес группы базы, затем лучшие сети через пробел, затем -- и все сети с нуля.
Исходное описание p84: сетка «вес семейства без признаков × вес общей группы с признаками» и состав группы — оба прибора, с разрезом по покрытию будущими показами.
База — лучший файл 21.11 (public 0,3992853): состав файла 13, где G6 заменена общей группой (G6 + сети K), U17 0,8, группа 2,5.
Зачем разрез: в public лент с покрытием >= 20 % строк — 66,6 %, в private — 27,8 %. Перенос веса на сети с признаками на public работает сильнее, чем обещал val;
на лентах с малым покрытием (72 % private) он не должен вредить — это и проверяется.
python p84_grid_cov.py <U17 в базе> <вес группы в базе> <сети K ...>
Строка 1: ΔLL на клик и ΔNDCG ×1e-4, весь | поздняя вперёд. Строка 2: по покрытию — LL и NDCG для < 20 % и >= 20 %."""

import sys, os

D4 = './tmp/v6_kek/recheck/V4_closures'
sys.path.insert(0, D4)
ARGS = [a for a in sys.argv[1:]]
sys.argv = sys.argv[:1]
L0 = float(ARGS[0])
W0 = float(ARGS[1])
ARGS = ARGS[2:]
_i = ARGS.index('--')
TOP = ARGS[:_i]
ARGS = ARGS[_i + 1 :]
src = (
    open(f'{D4}/b2_loglik.py')
    .read()
    .split('Fz, Fo, Fu, Fp = fam(')[0]
    .replace('os.path.dirname(os.path.abspath(__file__))', repr(D4))
)
exec(src)
KEYS = ['S', 'A', 'lgb', 'U', 'VC', 'V6', 'm1', 'covl', 'ho']
kap = 3.351
MA = np.stack([np.asarray(CA[k], np.float64) for k in KEYS], 1)
MF = np.stack([np.asarray(CF[k], np.float64) for k in KEYS], 1)
PB = dict(
    S=0.56, A=0.0, lgb=0.0, U=0.20, VC=0.3, V6=0.0, m1=0.1 * kap * 2.0, covl=0.5 * kap, ho=0.3 * kap, lam=L0, wg=W0
)
G6 = 'v6x_ssl_pd045_s74_x2g v6x_ssl_pd045_s75_x2g v6x_ssl_pd045_drop00_s74_x2g v6x_ssl_pd045_s76_x2g v6x_ssl_pd045_s73_x2g v6xg_pd045_drop00_s74_x2g'.split()
K4 = 'v6k_x2_pd045_drop00_s74 v6k_x2_pd045_drop00_s75 v6k_x2_pd045_drop00_s71 v6k_x2_ssl_pd045_drop00_s74'.split()
have = lambda n: os.path.exists(f'{RUNS}/{n}/val_zs.npy')
K = [n for n in ARGS if have(n)]
assert K
P(f'сети K ({len(K)}):', ' '.join(K), f'| база: U17 {L0}, группа {W0}')
cov = np.load('./tmp/v6_kek/x2/val_x2.npy', mmap_mode='r')[:, -1].astype(np.float64)[ix]
fv = fsum(V, cov) / V.sizes
LO = fv < 0.2
HI = ~LO
ALL = np.ones(V.nF, bool)
fu = fam(U17)
fg = fam(G6 + K)
fg10 = fam(G6 + K4)
fk = fam(K)
f6 = fam(G6)


def u17_of(n):
    s = n.rsplit('_s', 1)[1]
    return f'v6_pop_ssl_pd045_s{s}' if '_ssl_' in n else f'v6g_pop_pd045_s{s}'


rep = {u17_of(n): n for n in K}
u_rep = [rep.get(n, n) for n in U17]
nrep = sum(a != b_ for a, b_ in zip(u_rep, U17))
fur = fam(u_rep)


def ev(Fm=None, Fg=None, **kw):
    p = dict(PB)
    p.update(kw)
    w = np.array([p[k] for k in KEYS])
    Fm = fu if Fm is None else Fm
    Fg = fg if Fg is None else Fg
    add = p['lam'] * Fm + p['wg'] * Fg
    sA, sF = MA @ w + add, MF @ w + add
    return LL(sA, sF), (ndcg(V, sA + rule + eps), ndcg(V, sF + rule + eps))


b = ev()
P(
    f'база на val: NDCG {b[1][0].mean():.5f} | {b[1][1][late].mean():.5f}; < 20 % {b[1][0][LO].mean():.5f}, >= 20 % {b[1][0][HI].mean():.5f}'
)
b10 = ev(Fg=fg10)
P(
    f'та же база с прежней группой из 10 сетей (файл public 0,3992853): NDCG {b10[1][0].mean():.5f} | {b10[1][1][late].mean():.5f}'
)


def fl(d, m):
    x = bootr(d, V.nclk, m)
    return f'{x[0]:+6.1f}±{x[1]:4.1f} (z {x[0] / max(x[1], 1e-9):+4.1f})'


def fn(d, m):
    x = ms(d[m], 1000)
    return f'{x[0]:+6.1f}±{x[1]:4.1f}'


def show(nm, ref=None, **kw):
    r = b if ref is None else ref
    x = ev(**kw)
    cmp(nm, x[0], r[0], x[1], r[1])
    dA = x[0][0] - r[0][0]
    nA = x[1][0] - r[1][0]
    P(
        f'      по покрытию: LL < 20 % {fl(dA, LO)} | >= 20 % {fl(dA, HI)};  NDCG < 20 % {fn(nA, LO)} | >= 20 % {fn(nA, HI)}'
    )


P('-- новые сети в группе (к файлу public 0,3992853 с группой из 10 сетей)')
NOW = SSL6 + ['v6_pop_ssl_pd045_s72']
U10 = [n for n in U17 if n not in NOW]
assert len(U10) == 10
K7 = 'v6k_x2_pd045_drop00_s74 v6k_x2_pd045_drop00_s75 v6k_x2_pd045_drop00_s71 v6k_x2_ssl_pd045_drop00_s74 v6k_x2_pd045_drop00_s72 v6k_x2_pd045_drop00_s73 v6k_x2_pd045_drop00_s76'.split()
TOP = [n for n in TOP if have(n)]
P('лучшие сети:', ' '.join(TOP))
fu10k7 = fam(U10 + K7)
fu10k = fam(U10 + K)
fgk = fam(G6 + K)
ft = fam(TOP)
fg6t = fam(G6 + TOP)
b6 = ev(Fm=fu10k7, Fg=fg10)


def ev3(Fm, Fg, Fx, wx, **kw):
    p = dict(PB)
    p.update(kw)
    w = np.array([p[k] for k in KEYS])
    add = p['lam'] * Fm + p['wg'] * Fg + wx * Fx
    sA, sF = MA @ w + add, MF @ w + add
    return LL(sA, sF), (ndcg(V, sA + rule + eps), ndcg(V, sF + rule + eps))


def show3(nm, ref, Fm, Fg, Fx, wx, **kw):
    x = ev3(Fm, Fg, Fx, wx, **kw)
    cmp(nm, x[0], ref[0], x[1], ref[1])
    dA = x[0][0] - ref[0][0]
    nA = x[1][0] - ref[1][0]
    P(
        f'      по покрытию: LL < 20 % {fl(dA, LO)} | >= 20 % {fl(dA, HI)};  NDCG < 20 % {fn(nA, LO)} | >= 20 % {fn(nA, HI)}'
    )


for nm_ref, ref, Fm0 in (('к лучшему файлу', b10, fu), ('к файлу 6', b6, fu10k7)):
    P(f'-- {nm_ref}')
    show(f'группа G6 + лучшие {len(TOP)} вместо GK10', ref=ref, Fm=Fm0, Fg=fg6t)
    show(f'группа только лучшие {len(TOP)} вместо GK10', ref=ref, Fm=Fm0, Fg=ft)
    for wx in (0.5, 1.0, 1.5):
        show3(f'+ лучшие {len(TOP)} отдельной группой {wx}', ref, Fm0, fg10, ft, wx)
    show3(f'семейство U10 + все {len(K)}, группа G6 + все, + лучшие 1,0', ref, fu10k, fgk, ft, 1.0)
    show3(f'семейство U10 + все {len(K)} 1,0, группа G6 + все, + лучшие 1,0', ref, fu10k, fgk, ft, 1.0, lam=1.0)
P('P95_DONE')
