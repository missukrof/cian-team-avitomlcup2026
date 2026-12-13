"""v6 21.11 p83: одиночные правки вокруг нового лучшего файла (public 0,3983350: состав файла 13, где группа G6 заменена общей группой сетей с признаками будущих показов).
python p83_around_gk.py <вес группы в базе> <сети K ...>      (группа = шесть сетей G6 + перечисленные сети K; база по умолчанию — вес 1,5)
Δ к базе: ΔLL на клик и ΔNDCG ×1e-4, весь val | поздняя половина вперёд. Знак LL совпал с public на четырёх проверенных правках из четырёх, NDCG на val — шумнее."""

import sys, os

D4 = './tmp/v6_kek/recheck/V4_closures'
sys.path.insert(0, D4)
ARGS = [a for a in sys.argv[1:]]
sys.argv = sys.argv[:1]
W0 = float(ARGS[0])
ARGS = ARGS[1:]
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
    wg=W0,
    wx=0.0,
    wk=0.0,
)
G6 = 'v6x_ssl_pd045_s74_x2g v6x_ssl_pd045_s75_x2g v6x_ssl_pd045_drop00_s74_x2g v6x_ssl_pd045_s76_x2g v6x_ssl_pd045_s73_x2g v6xg_pd045_drop00_s74_x2g'.split()
have = lambda n: os.path.exists(f'{RUNS}/{n}/val_zs.npy')
K = [n for n in ARGS if have(n)]
assert K
P(f'сети K ({len(K)}):', ' '.join(K), '| вес группы в базе', W0)
fu = fam(U17)
f6 = fam(G6)
fk = fam(K)
fg = fam(G6 + K)


def u17_of(n):
    s = n.rsplit('_s', 1)[1]
    return f'v6_pop_ssl_pd045_s{s}' if '_ssl_' in n else f'v6g_pop_pd045_s{s}'


rep = {u17_of(n): n for n in K}
u_rep = [rep.get(n, n) for n in U17]
nrep = sum(a != b_ for a, b_ in zip(u_rep, U17))
fur = fam(u_rep)


def ev(Fm=None, **kw):
    p = dict(PB)
    p.update(kw)
    w = np.array([p[k] for k in KEYS])
    Fm = fu if Fm is None else Fm
    add = p['lam'] * Fm + p['wg'] * fg + p['wx'] * f6 + p['wk'] * fk
    sA, sF = MA @ w + add, MF @ w + add
    return LL(sA, sF), (ndcg(V, sA + rule + eps), ndcg(V, sF + rule + eps))


b = ev()
P(f'база на val: NDCG {b[1][0].mean():.5f} | {b[1][1][late].mean():.5f}')


def show(nm, **kw):
    x = ev(**kw)
    cmp(nm, x[0], b[0], x[1], b[1])


P('-- вес общей группы')
for w in (1.0, 2.0, 2.5, 3.0):
    show(f'группа {w}', wg=w)
P('-- перенос веса с семейства без признаков на группу')
for lam, w in ((1.2, 1.5), (1.2, 2.0), (1.0, 2.0), (1.0, 2.5), (0.8, 2.5), (0.6, 3.0), (2.0, 1.5), (2.0, 2.0)):
    show(f'U17 {lam} + группа {w}', lam=lam, wg=w)
P('-- две группы вместо одной')
show('G6 1,0 + K 1,0', wg=0.0, wx=1.0, wk=1.0)
show('G6 1,0 + K 1,5', wg=0.0, wx=1.0, wk=1.5)
show('G6 0,7 + K 1,5', wg=0.0, wx=0.7, wk=1.5)
show('G6 0,5 + K 2,0', wg=0.0, wx=0.5, wk=2.0)
show('только K 2,0', wg=0.0, wk=2.0)
show('U17 1,2 + G6 1,0 + K 1,5', lam=1.2, wg=0.0, wx=1.0, wk=1.5)
show('U17 1,0 + G6 1,0 + K 2,0', lam=1.0, wg=0.0, wx=1.0, wk=2.0)
P('-- сети K ещё и внутри семейства')
show(f'в U17 {nrep} сетей заменены на K', Fm=fur)
show(f'то же + группа 2,0', Fm=fur, wg=2.0)
P('-- старые части и поправки')
for nm, kw in (
    ('U 0,10', dict(U=0.10)),
    ('U 0', dict(U=0.0)),
    ('U 0,30', dict(U=0.30)),
    ('S 0,42', dict(S=0.42)),
    ('S 0,70', dict(S=0.70)),
    ('v2_08 0,15', dict(VC=0.15)),
    ('v2_08 0,45', dict(VC=0.45)),
    ('m1 ×1,5', dict(m1=PB['m1'] * 0.75)),
    ('m1 ×2,5', dict(m1=PB['m1'] * 1.25)),
    ('m1 ×3', dict(m1=PB['m1'] * 1.5)),
    ('covl ×1,25', dict(covl=PB['covl'] * 1.25)),
    ('ho ×1,25', dict(ho=PB['ho'] * 1.25)),
):
    show(nm, **kw)
P('P83_DONE')
