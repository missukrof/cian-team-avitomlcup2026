"""v6 22.11 p106: состав группы сетей с признаками будущих показов на val — от «только доученные G6» до «только сети с нуля K16» при том же весе группы 2,5.
Зачем: проверка «вперёд по времени» (p104, 144 тыс. лент блока 17–19.09) показала, что сеть с нуля сильнее доученной на 14e-4 поодиночке, а состав «G 0,6 + K 0,4»
(как в лучшем файле) хуже одной сети с нуля на 4,7 ± 2,0 в смеси — в том числе на поздней части. Public давал обратное (перенос веса на сети с нуля −1,0e-4), но это
внутри его шума (≈ ± 2,6e-4 на 8,6 тыс. лент). Здесь — тот же вопрос на val, варианты объявлены заранее.
Голова — из p94 (строки 9–41). python p106_group_mix.py 0.8 2.5 <K16 ...>"""

import sys, os

D4 = './tmp/v6_kek/recheck/V4_closures'
sys.path.insert(0, D4)
ARGS = [a for a in sys.argv[1:]]
sys.argv = sys.argv[:1]
L0 = float(ARGS[0])
W0 = float(ARGS[1])
ARGS = ARGS[2:]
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


K16 = K[:16]
assert len(K16) == 16
fk4 = fam(K4)
fk16 = fam(K16)
f6 = fam(G6)
P(
    '-- состав группы с X2 при весе 2,5; опора — лучший файл (G6 + K4 поровну: доля доученных 0,6). Строки: ΔLL и ΔNDCG ×1e-4, весь val | поздняя половина; затем по покрытию'
)
show('только G6 (доля доученных 1,0)', ref=b10, Fg=f6)
show('G6 1,5 + K16 1,0 (0,6; проба A2)', ref=b10, Fg=(1.5 * f6 + 1.0 * fk16) / 2.5)
show('G6 1,0 + K16 1,5 (0,4)', ref=b10, Fg=(1.0 * f6 + 1.5 * fk16) / 2.5)
show('GK22 поровну (0,27; public −1,0)', ref=b10, Fg=fam(G6 + K16))
show('G6 0,5 + K16 2,0 (0,2)', ref=b10, Fg=(0.5 * f6 + 2.0 * fk16) / 2.5)
show('только K16 (0)', ref=b10, Fg=fk16)
show('только K4 (0)', ref=b10, Fg=fk4)
P('-- только K16, другой вес группы')
for wg in (2.0, 3.0):
    show(f'только K16, вес группы {wg}', ref=b10, Fg=fk16, wg=wg)
P('P106_DONE')
