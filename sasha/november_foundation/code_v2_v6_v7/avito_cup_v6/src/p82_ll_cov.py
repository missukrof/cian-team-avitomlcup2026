"""v6 20.11 p82: второй прибор (правдоподобие клика в ленте) по покрытию будущими показами — для вариантов с группой K и для правок с известным результатом на public.
Зачем: NDCG на лентах val с покрытием >= 20 % меряет с sd 7–12e-4 и для группы K даёт минус (−9 ± 9). Правдоподобие втрое чувствительнее;
если и оно на покрытых лентах против K — минус настоящий, если за — это шум NDCG. Калибровка на известном: убрать G6 (public −2,0), m1 ×1 вместо ×2 (public −4,9),
«S пополам и без U» (public −17,9 в паре файлов 10 и 8).
python p82_ll_cov.py <сети K ...>      ΔLL на клик ×1e-4 ± sd (z): весь | < 20 % | >= 20 %; затем поздняя половина вперёд: < 20 % | >= 20 %; рядом ΔNDCG для сверки."""

import sys, os

D4 = './tmp/v6_kek/recheck/V4_closures'
sys.path.insert(0, D4)
ARGS = [a for a in sys.argv[1:]]
sys.argv = sys.argv[:1]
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
P13 = dict(
    S=0.56,
    A=0.0,
    lgb=0.0,
    U=0.20,
    VC=0.3,
    V6=0.0,
    m1=0.1 * kap * 2.0,
    covl=0.5 * kap,
    ho=0.3 * kap,
    lam=1.6,
    wx=1.0,
    wk=0.0,
)
G6 = 'v6x_ssl_pd045_s74_x2g v6x_ssl_pd045_s75_x2g v6x_ssl_pd045_drop00_s74_x2g v6x_ssl_pd045_s76_x2g v6x_ssl_pd045_s73_x2g v6xg_pd045_drop00_s74_x2g'.split()
have = lambda n: os.path.exists(f'{RUNS}/{n}/val_zs.npy')
K = [n for n in ARGS if have(n)]
assert K, 'нет готовых сетей K'
P('сети K:', ' '.join(K))
cov = np.load('./tmp/v6_kek/x2/val_x2.npy', mmap_mode='r')[:, -1].astype(np.float64)[ix]
fv = fsum(V, cov) / V.sizes
LO = fv < 0.2
HI = ~LO
ALL = np.ones(V.nF, bool)
P(
    f'лент val {V.nF}: покрытие < 20 % — {LO.sum()} (кликов {int(V.nclk[LO].sum())}), >= 20 % — {HI.sum()} (кликов {int(V.nclk[HI].sum())})'
)
fu = fam(U17)
f6 = fam(G6)
fk = fam(K)
f10 = fam(G6 + K)


def ev(Fx=None, Fk=None, **kw):
    p = dict(P13)
    p.update(kw)
    w = np.array([p[k] for k in KEYS])
    Fx = f6 if Fx is None else Fx
    Fk = fk if Fk is None else Fk
    sA, sF = MA @ w + p['lam'] * fu + p['wx'] * Fx + p['wk'] * Fk, MF @ w + p['lam'] * fu + p['wx'] * Fx + p['wk'] * Fk
    return LL(sA, sF), (ndcg(V, sA + rule + eps), ndcg(V, sF + rule + eps))


b = ev()


def fl(d, m):
    x = bootr(d, V.nclk, m)
    return f'{x[0]:+6.1f}±{x[1]:4.1f} (z {x[0] / max(x[1], 1e-9):+4.1f})'


def fn(d, m):
    x = ms(d[m], 1000)
    return f'{x[0]:+6.1f}±{x[1]:4.1f}'


def show(nm, **kw):
    x = ev(**kw)
    dA = x[0][0] - b[0][0]
    dF = x[0][1] - b[0][1]
    nA = x[1][0] - b[1][0]
    P(
        f'  {nm:<40} LL: весь {fl(dA, ALL)} | < 20 % {fl(dA, LO)} | >= 20 % {fl(dA, HI)}   поздняя вперёд: < 20 % {fl(dF, late & LO)} | >= 20 % {fl(dF, late & HI)}'
    )
    P(f'  {"":<40} NDCG: весь {fn(nA, ALL)} | < 20 % {fn(nA, LO)} | >= 20 % {fn(nA, HI)}')


P('-- калибровка: правки с известным результатом на public (к составу файла 13)')
show('убрать G6 (public −2,0)', wx=0.0)
show('m1 ×1 вместо ×2 (public −4,9)', m1=P13['m1'] * 0.5)
show('S 0,28 и U 0 (public −17,9)', S=0.28, U=0.0)
show('убрать U', U=0.0)
show('S 0,28', S=0.28)
P('-- варианты с группой K')
show('G6 1,0 + K 0,5', wk=0.5)
show('G6 1,0 + K 1,0', wk=1.0)
show('G6 и K одной группой, вес 1,5', wx=0.0, wk=1.5, Fk=f10)
show('G6 и K одной группой, вес 2,0', wx=0.0, wk=2.0, Fk=f10)
show('K 1,3 вместо G6', wx=0.0, wk=1.3)
show('K 1,6 вместо G6', wx=0.0, wk=1.6)
P('-- без K')
show('G6 1,3', wx=1.3)
show('G6 1,6', wx=1.6)
P('P82_DONE')
