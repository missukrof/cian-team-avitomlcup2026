"""v6 22.11 p109: кандидат во вторые финальные — все сети с сохранёнными весами и больше сетей с нуля в группе: семейство U10 0,8 + группа GK22 (G6 + K16 поровну) 2,5.
Зачем: проверка «вперёд по времени» и val согласны, что сети с нуля не хуже доученных (сдвиг веса +1…+3 ± 3), а доля сетей с X2 0,76 оптимальна; нынешний второй
финальный (U10 + K7 в семействе, GK10; public 0,3991378) держит долю сетей с X2 0,86 — дальше оптимума. Варианты объявлены заранее; опора — лучший файл (U17 0,8, GK10 2,5).
Голова — из p94 (строки 9–41). python p109_final2.py 0.8 2.5 <K16 ...>"""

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
f6 = fam(G6)
fk16 = fam(K16)
fg22 = fam(G6 + K16)
NOW = SSL6 + ['v6_pop_ssl_pd045_s72']
U10 = [n for n in U17 if n not in NOW]
assert len(U10) == 10
fu10 = fam(U10)
K7 = 'v6k_x2_pd045_drop00_s74 v6k_x2_pd045_drop00_s75 v6k_x2_pd045_drop00_s71 v6k_x2_ssl_pd045_drop00_s74 v6k_x2_pd045_drop00_s72 v6k_x2_pd045_drop00_s73 v6k_x2_pd045_drop00_s76'.split()
P(
    '-- к лучшему файлу (U17 0,8, GK10 2,5; public 0,3992853). Строки: ΔLL и ΔNDCG ×1e-4, весь val | поздняя половина; затем по покрытию'
)
show('нынешний второй финальный: (U10 + K7) 0,8 + GK10 2,5', ref=b10, Fm=fam(U10 + K7), Fg=fg10)
show('проба A: U17 0,8 + GK22 2,5 (public −1,0)', ref=b10, Fg=fg22)
show('кандидат C: U10 0,8 + GK22 2,5', ref=b10, Fm=fu10, Fg=fg22)
show('C с G6 1,0 + K16 1,5', ref=b10, Fm=fu10, Fg=(1.0 * f6 + 1.5 * fk16) / 2.5)
show('C с весом семейства 0,6', ref=b10, Fm=fu10, Fg=fg22, lam=0.6)
show('C с весом семейства 1,0', ref=b10, Fm=fu10, Fg=fg22, lam=1.0)
show('C с весом группы 2,2', ref=b10, Fm=fu10, Fg=fg22, wg=2.2)
show('C с весом группы 2,8', ref=b10, Fm=fu10, Fg=fg22, wg=2.8)
P('-- кандидат C к нынешнему второму финальному')
show('C − нынешний второй финальный', ref=ev(Fm=fam(U10 + K7), Fg=fg10), Fm=fu10, Fg=fg22)
P('P109_DONE')
