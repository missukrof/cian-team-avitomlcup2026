"""v6 21.11 p96: прямое сравнение с полуночным кандидатом (семейство U10 + 16 сетей K весом 0,8, общая группа G6 + 16 весом 2,8; файл b64afbf1).
Добавки: K17 = K16 + сеть с L4 v6k_x2_cat5pop14_pd045_drop00_h_s94 (сочетание головы категории и признаков совместных просмотров);
K19 = K17 + две сети с отложенными лентами (h_s84, cat5_h_s85); K17 с двойным весом сетей pop14; K17 при весах группы 2,5 и 3,0.
Голова (загрузка val, ev, show) — из p94. python p96_vs_cand.py 0.8 2.5 <K16 ...> <новые ...>"""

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


NOW = SSL6 + ['v6_pop_ssl_pd045_s72']
U10 = [n for n in U17 if n not in NOW]
assert len(U10) == 10
K16 = K[:16]
NEW = K[16:]
S94 = 'v6k_x2_cat5pop14_pd045_drop00_h_s94'
assert S94 in NEW
fc_m = fam(U10 + K16)
fc_g = fam(G6 + K16)
c = ev(Fm=fc_m, Fg=fc_g, lam=0.8, wg=2.8)
P(
    f'кандидат (U10 + 16 0,8, G6 + 16 2,8) на val: NDCG {c[1][0].mean():.5f} | {c[1][1][late].mean():.5f}; лучший файл: {b10[1][0].mean():.5f} | {b10[1][1][late].mean():.5f}'
)
show('кандидат к лучшему', ref=b10, Fm=fc_m, Fg=fc_g, lam=0.8, wg=2.8)
P('-- к кандидату (строки: ΔLL и ΔNDCG ×1e-4, весь val | поздняя половина)')
K17 = K16 + [S94]
f17m = fam(U10 + K17)
f17g = fam(G6 + K17)
show('K17 (+ s94) 0,8 / 2,8', ref=c, Fm=f17m, Fg=f17g, lam=0.8, wg=2.8)
show('K17 к лучшему файлу', ref=b10, Fm=f17m, Fg=f17g, lam=0.8, wg=2.8)
if len(K) > 17:
    show(f'K{len(K)} (+ {" ".join(NEW)}) 0,8 / 2,8', ref=c, Fm=fam(U10 + K), Fg=fam(G6 + K), lam=0.8, wg=2.8)
KP = K17 + [n for n in K17 if 'pop14' in n]
P(f'сети pop14: {[n for n in K17 if "pop14" in n]}')
show('K17, сети pop14 с двойным весом 0,8 / 2,8', ref=c, Fm=fam(U10 + KP), Fg=fam(G6 + KP), lam=0.8, wg=2.8)
for lam, w in ((0.8, 3.0), (0.8, 2.5)):
    show(f'K17 {lam} / {w}', ref=c, Fm=f17m, Fg=f17g, lam=lam, wg=w)
P('P96_DONE')
