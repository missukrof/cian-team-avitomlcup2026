"""v6 22.11 p103: семейство сетей без признаков будущих показов — вес и состав, к лучшему файлу (U17 0,8, GK10 2,5; public 0,3992853).
Повод: две пробы на public показали, что минус ночного файла — в основном от замены этого семейства (≈ −5e-4 на единицу снятого веса). Вопрос: что будет, если вес поднять,
и какие сети семейства его держат (U10 — десять сетей с весами; SSL6 + s72 — семь сетей без весов, обученных на H100).
Варианты объявлены заранее. Голова — из p94. python p103_family.py 0.8 2.5 <K7 ...>"""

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


NOW = SSL6 + ['v6_pop_ssl_pd045_s72']
U10 = [n for n in U17 if n not in NOW]
assert len(U10) == 10 and len(NOW) == 7
K7 = K[:7]
f10 = fam(U10)
f7 = fam(NOW)
fssl6 = fam(SSL6)
fu24 = fam(U17 + K7)
P(f'U17: {" ".join(U17)}')
P(f'без весов (7): {" ".join(NOW)}')
P('-- вес семейства U17 (группа GK10 2,5), к лучшему файлу')
for lam in (0.6, 1.0, 1.2, 1.6):
    show(f'U17 {lam}', ref=b10, Fg=fg10, lam=lam)
P('-- вес группы при семействе 1,2')
for w in (2.0, 3.0):
    show(f'U17 1,2, GK10 {w}', ref=b10, Fg=fg10, lam=1.2, wg=w)
P('-- состав семейства при весе 0,8 (группа GK10 2,5)')
show('U10 (десять сетей с весами)', ref=b10, Fm=f10, Fg=fg10)
show('SSL6 + s72 (семь сетей без весов)', ref=b10, Fm=f7, Fg=fg10)
show('SSL6', ref=b10, Fm=fssl6, Fg=fg10)
show('U17 + K7 поровну, вес 0,8 (файл 6 наоборот: сети с X2 добавлены, а не заменяют)', ref=b10, Fm=fu24, Fg=fg10)
show('U17 + K7 поровну, вес 1,13 (на сети без X2 остаётся 0,8)', ref=b10, Fm=fu24, Fg=fg10, lam=1.13)
P('P103_DONE')
