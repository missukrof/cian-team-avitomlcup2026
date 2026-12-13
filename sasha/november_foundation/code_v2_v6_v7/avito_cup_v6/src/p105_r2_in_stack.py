"""v6 22.11 p105: сеть соседней сессии R2 (arch_esr_p29_x2pop14_h_s102: рецепт pop14 + признаки будущих показов + журнал событий на пуле X2) в стаке на val.
Вопрос: добавляет ли она что-то поверх группы из десяти сетей с признаками (лучший файл: U17 0,8, GK10 2,5) и больше ли, чем обычная сеть pop14 без журнала.
Варианты объявлены заранее и одинаковы для R2 и для контрольных сетей pop14 (s96, s92, cat5pop14 s96): одиннадцатой в группу; вместо K4; добавкой 0,25/0,5/1,0 поверх
группы; долей 0,5/1,0 внутри веса 2,5; вместо всей группы. В конце — прямой контраст «R2 − контрольная» при добавке 0,5.
Оговорки: (1) на val прибор для сетей с признаками с нуля врал 4 раза из 4 (X2 у val распределены не как у test); (2) у поздних лент val окно журнала заходит в test,
у поздних лент test оно обрезано — плюс на val завышает private. Поэтому плюс здесь — верхняя граница, минус — приговор.
Голова — из p94 (строки 9–41). python p105_r2_in_stack.py 0.8 2.5 arch_esr_p29_x2pop14_h_s102"""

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


R = K[0]
fR = fam([R])
f6 = fam(G6)
fk4 = fam(K4)
PEER = [
    (n, t)
    for n, t in (
        ('v6k_x2_pop14_pd045_drop00_h_s96', 'pop14 s96'),
        ('v6k_x2_pop14_pd045_drop00_h_s92', 'pop14 s92'),
        ('v6k_x2_cat5pop14_pd045_drop00_h_s96', 'cat5pop14 s96'),
    )
    if have(n)
]


def solo(n, t):
    nd = ndcg(V, znet(n) + eps)
    P(
        f'   {t:<16} одна на val: NDCG {nd.mean():.5f} | поздняя половина {nd[late].mean():.5f}; < 20 % {nd[LO].mean():.5f}, >= 20 % {nd[HI].mean():.5f};'
        f' корр. z с GK10 {np.corrcoef(znet(n), fg10)[0, 1]:.3f}, с U17 {np.corrcoef(znet(n), fu)[0, 1]:.3f}'
    )


P(f'-- сеть {R} и контрольные сети по одной (лент val {V.nF}, из них с покрытием < 20 %: {int(LO.sum())})')
solo(R, 'R2')
for n, t in PEER:
    solo(n, t)
P(
    '-- в стаке; опора — лучший файл (U17 0,8, GK10 2,5). Строки: ΔLL и ΔNDCG ×1e-4, весь val | поздняя половина; затем по покрытию'
)


def block(n, t):
    f = fam([n])
    show(f'{t}: одиннадцатой в группу', ref=b10, Fg=fam(G6 + K4 + [n]))
    show(f'{t}: вместо K4 (G6 1,5 + сеть 1,0)', ref=b10, Fg=(1.5 * f6 + 1.0 * f) / 2.5)
    for w in (0.25, 0.5, 1.0):
        show(f'{t}: добавкой {w} поверх группы 2,5', ref=b10, Fg=(2.5 * fg10 + w * f) / 2.5)
    for w in (0.5, 1.0):
        show(f'{t}: долей {w} внутри веса 2,5', ref=b10, Fg=((2.5 - w) * fg10 + w * f) / 2.5)
    show(f'{t}: вместо всей группы', ref=b10, Fg=f)


block(R, 'R2')
for n, t in PEER:
    P(f'-- контроль: {t}')
    block(n, t)
P('-- прямой контраст: R2 против контрольной сети при добавке 0,5 поверх группы')
for n, t in PEER:
    show(
        f'R2 − {t} (обе добавкой 0,5)', ref=ev(Fg=(2.5 * fg10 + 0.5 * fam([n])) / 2.5), Fg=(2.5 * fg10 + 0.5 * fR) / 2.5
    )
P('P105_DONE')
