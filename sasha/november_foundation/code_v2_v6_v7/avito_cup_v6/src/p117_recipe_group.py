"""v6 22.11 p117: сети рецепта с X2 в группе стака на val — заменой состава, а не добавкой (смешанная группа на отложенных лентах насыщена).
Опора — лучший файл (U17 0,8, GK10 2,5). Варианты группы при том же весе 2,5: G6 + три сети рецепта; G6 + рецепт + сети с самообучением с нуля;
рецепт + самообучение без доученных; GK22; GK22 + рецепт. Сети рецепта — переменная RX. Val различает NDCG на ± 2…3e-4; решение — по отложенным лентам, val — «не хуже».
Голова — из p94 (строки 9–41). RX="<сети рецепта с X2>" python p117_recipe_group.py 0.8 2.5 <K16 ...>"""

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
fg22 = fam(G6 + K16)
RX = [n for n in os.environ.get('RX', '').split() if have(n)]
assert RX
SSLK = [n for n in K16 if '_ssl_' in n]
P(f'сети рецепта с X2 ({len(RX)}):', ' '.join(RX))
P(f'сети с нуля с самообучением ({len(SSLK)}):', ' '.join(SSLK))
P('-- к лучшему файлу (U17 0,8, GK10 2,5). Строки: ΔLL и ΔNDCG ×1e-4, весь val | поздняя половина; затем по покрытию')
show('проба A: GK22', ref=b10, Fg=fg22)
show(f'G6 + рецепт ({6 + len(RX)} сет.)', ref=b10, Fg=fam(G6 + RX))
show(f'G6 + рецепт + самообучение ({6 + len(RX) + len(SSLK)})', ref=b10, Fg=fam(G6 + RX + SSLK))
show(f'рецепт + самообучение без доученных ({len(RX) + len(SSLK)})', ref=b10, Fg=fam(RX + SSLK))
show(f'только рецепт ({len(RX)})', ref=b10, Fg=fam(RX))
show(f'GK22 + рецепт ({22 + len(RX)})', ref=b10, Fg=fam(G6 + K16 + RX))
show(
    'GK22, где три опорные сети с нуля заменены сетями рецепта',
    ref=b10,
    Fg=fam(
        G6
        + [
            n for n in K16 if n not in ('v6k_x2_pd045_drop00_s71', 'v6k_x2_pd045_drop00_s72', 'v6k_x2_pd045_drop00_s73')
        ][:16]
        + RX
    ),
)
P('P117_DONE')
