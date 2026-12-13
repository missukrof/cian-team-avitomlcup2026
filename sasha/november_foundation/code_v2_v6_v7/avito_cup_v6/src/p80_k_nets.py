"""v6 20.11 p80: сети, обученные с нуля с признаками будущих показов на входе (cup3_v6k.py --x2 37: счётчики, dropout 0, [самообучение]) — одиночные и в стаке поверх файла 13.
python p80_k_nets.py <сети K ...>      (берутся те, у которых на шаре есть val_zs.npy)
1) одиночные zs: весь val | ленты с покрытием < 20 % строк | с покрытием >= 20 %; пара к сети того же сида без X2 (…drop00_s<сид>), Δ ×1e-4 ± sd по лентам;
2) в стаке, база — файл 13 (S 0,56, U 0,20, v2_08 0,3, U17 1,6, G6 1,0, m1 ×2): K вместо G6, K рядом с G6, K вместо сетей семейства тех же сидов, K вместо старых U, веса.
   Оба прибора (ΔLL на клик и ΔNDCG: весь | поздняя вперёд) и отдельной строкой ΔNDCG по покрытию: < 20 % | >= 20 %.
Лент с покрытием >= 20 %: val 13,8 %, public 66,6 %, private 27,8 % — на них val меряет с sd 5–12, решение по ним даёт только пара сабмитов."""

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
P('сети K:', ' '.join(K), '| не найдены:', ' '.join(n for n in ARGS if not have(n)) or '—')
cov = np.load('./tmp/v6_kek/x2/val_x2.npy', mmap_mode='r')[:, -1].astype(np.float64)[ix]
fv = fsum(V, cov) / V.sizes
LO = fv < 0.2
HI = ~LO
ALL = np.ones(V.nF, bool)
P(f'лент val {V.nF}: покрытие < 20 % строк — {LO.mean():.3f}, >= 20 % — {HI.mean():.3f}')
f1 = lambda d, m: '{0:+6.1f}±{1:4.1f}'.format(*ms(d[m], 1000)[:2])

P('\n== 1. одиночные сети (zs): весь | < 20 % | >= 20 % | поздняя половина')


def pair_of(n):  # сеть того же рецепта и сида без X2
    s = n.rsplit('_s', 1)[1]
    return f'v6_pop_ssl_pd045_drop00_s{s}' if '_ssl_' in n else f'v6g_pop_pd045_drop00_s{s}'


SN = {}


def single(n):
    if n not in SN:
        SN[n] = ndcg(V, znet(n))
    return SN[n]


for n in K:
    a = single(n)
    s = f'  {n:<32} {a.mean():.5f} | {a[LO].mean():.5f} | {a[HI].mean():.5f} | {a[late].mean():.5f}'
    p = pair_of(n)
    if have(p):
        b_ = single(p)
        d = a - b_
        s += f'   к {p} ({b_.mean():.5f}): весь {f1(d, ALL)} | < 20 % {f1(d, LO)} | >= 20 % {f1(d, HI)} | поздняя {f1(d, late)}'
    P(s)
for nm, grp in (('семейство K', K), ('G6 (доученные с X2)', G6), ('U17 (без X2)', U17)):
    a = ndcg(V, fam(grp))
    P(
        f'  среднее z {nm:<22} ({len(grp):2d} сетей): {a.mean():.5f} | {a[LO].mean():.5f} | {a[HI].mean():.5f} | {a[late].mean():.5f}'
    )
pk = [pair_of(n) for n in K if have(pair_of(n))]
if len(pk) >= 2:
    kk = [n for n in K if have(pair_of(n))]
    d = ndcg(V, fam(kk)) - ndcg(V, fam(pk))
    P(
        f'  среднее z K ({len(kk)}) − среднее z тех же сидов без X2: весь {f1(d, ALL)} | < 20 % {f1(d, LO)} | >= 20 % {f1(d, HI)} | поздняя {f1(d, late)}'
    )

P('\n== 2. в стаке, база — файл 13')
fu = fam(U17)
f6 = fam(G6)
fk = fam(K)


def ev(Fm=None, Fx=None, Fk=None, **kw):
    p = dict(P13)
    p.update(kw)
    w = np.array([p[k] for k in KEYS])
    Fm = fu if Fm is None else Fm
    Fx = f6 if Fx is None else Fx
    Fk = fk if Fk is None else Fk
    sA, sF = MA @ w + p['lam'] * Fm + p['wx'] * Fx + p['wk'] * Fk, MF @ w + p['lam'] * Fm + p['wx'] * Fx + p['wk'] * Fk
    return LL(sA, sF), (ndcg(V, sA + rule + eps), ndcg(V, sF + rule + eps))


b = ev()
P(
    f'файл 13 на val: NDCG {b[1][0].mean():.5f} | {b[1][1][late].mean():.5f};  < 20 % {b[1][0][LO].mean():.5f}, >= 20 % {b[1][0][HI].mean():.5f}'
)


def show(nm, **kw):
    x = ev(**kw)
    cmp(nm, x[0], b[0], x[1], b[1])
    d = x[1][0] - b[1][0]
    dF = x[1][1] - b[1][1]
    P(
        f'      по покрытию: < 20 % {f1(d, LO)} | >= 20 % {f1(d, HI)};  поздняя вперёд: < 20 % {f1(dF, late & LO)} | >= 20 % {f1(dF, late & HI)}'
    )


P('-- K вместо G6')
for w in (0.7, 1.0, 1.3, 1.6, 2.0):
    show(f'K {w} вместо G6', wx=0.0, wk=w)
P('-- K рядом с G6 (G6 1,0)')
for w in (0.3, 0.5, 0.8, 1.0, 1.5):
    show(f'G6 1,0 + K {w}', wk=w)
show('G6 0,5 + K 0,5', wx=0.5, wk=0.5)
show('G6 0,7 + K 0,7', wx=0.7, wk=0.7)
show('G6 и K одной группой, вес 1,0', wx=0.0, wk=1.0, Fk=fam(G6 + K))
show('G6 и K одной группой, вес 1,5', wx=0.0, wk=1.5, Fk=fam(G6 + K))
P('-- K и семейство без X2')


def u17_of(n):  # сеть семейства U17 того же рецепта и сида (в U17 стоят версии с dropout 0,1)
    s = n.rsplit('_s', 1)[1]
    return f'v6_pop_ssl_pd045_s{s}' if '_ssl_' in n else f'v6g_pop_pd045_s{s}'


rep = {u17_of(n): n for n in K}
u_rep = [rep.get(n, n) for n in U17]
nrep = sum(a != b_ for a, b_ in zip(u_rep, U17))
show(f'в U17 {nrep} сетей заменены на K (G6 1,0)', Fm=fam(u_rep))
show(f'в U17 {nrep} сетей заменены на K, G6 0', Fm=fam(u_rep), wx=0.0)
for lam, w in ((1.2, 1.0), (1.2, 1.5), (1.0, 1.5), (0.8, 2.0)):
    show(f'U17 {lam} + K {w} вместо G6', lam=lam, wx=0.0, wk=w)
    show(f'U17 {lam} + G6 1,0 + K {w}', lam=lam, wk=w)
P('-- K вместо старых сетей с X2 (U — без дообучения на val, S — с дообучением)')
show('U 0 + K 1,0 рядом с G6', U=0.0, wk=1.0)
show('U 0, K 1,0 вместо G6', U=0.0, wx=0.0, wk=1.0)
show('U 0,10 + K 1,0 рядом с G6', U=0.10, wk=1.0)
show('S 0,42 + K 1,0 рядом с G6', S=0.42, wk=1.0)
show('S 0,28 + K 1,5 рядом с G6', S=0.28, wk=1.5)
show('S 0 и U 0 + K 2,0 рядом с G6', S=0.0, U=0.0, wk=2.0)
P('-- поправка m1 при K (сети сами видят признаки M1)')
show('K 1,0 рядом с G6, m1 ×1,5', wk=1.0, m1=P13['m1'] * 0.75)
show('K 1,0 рядом с G6, m1 ×1', wk=1.0, m1=P13['m1'] * 0.5)
show('K 1,0 рядом с G6, m1 ×2,5', wk=1.0, m1=P13['m1'] * 1.25)
P('P80_DONE')
