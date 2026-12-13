"""v6 22.11 p100: выигрыш кандидата (U10 + K16 0,8, G6 + K16 2,8; public 0,3989183) к лучшему файлу (public 0,3992853) на val — по горизонту будущих показов ленты
(среднее tte_h по покрытым строкам ленты; у public оно +1,25 sd val, у val +0,44, у private −0,23, у train −0,06 — p99). Плюс чистая проверка механизма:
лучший файл с весом группы GK10 3,5 вместо 2,5. Затем перевзвешивание корзин под состав public и private (доли корзин по test_x2).
Голова — из p94. python p100_by_horizon.py 0.8 2.5 <K16 ...>"""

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
c = ev(Fm=fam(U10 + K16), Fg=fam(G6 + K16), lam=0.8, wg=2.8)
w35 = ev(Fg=fg10, wg=3.5)
xv = np.load('./tmp/v6_kek/x2/val_x2.npy', mmap_mode='r')
tte = np.asarray(xv[:, 0], np.float64)[ix]
cr = (np.asarray(xv[:, 36], np.float64)[ix] > 0).astype(np.float64)
sc = fsum(V, cr)
ft = np.where(sc > 0, fsum(V, tte * cr) / np.maximum(sc, 1), np.nan)
cv = ~np.isnan(ft)
qs = np.nanquantile(ft, [0.25, 0.5, 0.75])
E = [-np.inf, *qs, np.inf]
B = [('без покрытия', ~cv)] + [
    (f'tte_h {E[i]:+.2f}..{E[i + 1]:+.2f}', cv & (ft >= E[i]) & (ft < E[i + 1])) for i in range(4)
]
P(f'лент val {V.nF}: без покрытия {(~cv).mean():.3f}; границы квартилей tte_h среди покрытых: {qs.round(3)}')


def by(nm, x, r):
    dA = x[0][0] - r[0][0]
    nA = x[1][0] - r[1][0]
    out = []
    P(f'-- {nm}')
    for bn, m in B:
        P(f'   {bn:<22} лент {int(m.sum()):5d}  LL {fl(dA, m)}  NDCG {fn(nA, m)}')
        out.append((nA[m].mean(), dA[m].sum() / max(V.nclk[m].sum(), 1)))
    return out


oc = by('кандидат к лучшему', c, b10)
ow = by('лучший файл, группа 3,5 вместо 2,5', w35, b10)
D = os.path.expanduser('./cup3/data')
tx = np.load('./tmp/v6_kek/x2/test_x2.npy', mmap_mode='r')
tcl = np.load(f'{D}/test/c_len.npy').astype(np.int64)
tts = np.load(f'{D}/test/ts.npy').astype(np.int64)
toff = np.concatenate([[0], np.cumsum(tcl)])
tc = np.asarray(tx[:, 36], np.float64) > 0
tt = np.asarray(tx[:, 0], np.float64)
tsc = np.add.reduceat(tc.astype(np.float64), toff[:-1])
tft = np.where(tsc > 0, np.add.reduceat(tt * tc, toff[:-1]) / np.maximum(tsc, 1), np.nan)
o = np.argsort(tts, kind='stable')
pub = np.zeros(len(tcl), bool)
pub[o[: int(round(0.3 * len(tcl)))]] = True
for nm, msk in (('public', pub), ('private', ~pub)):
    f = tft[msk]
    sh = [np.isnan(f).mean()] + [((f >= E[i]) & (f < E[i + 1])).mean() for i in range(4)]
    P(
        f'{nm}: доли корзин '
        + ', '.join(f'{s:.3f}' for s in sh)
        + f' | ожидаемое ΔNDCG кандидата {sum(s * v[0] for s, v in zip(sh, oc)) * 1e4:+.1f}, группы 3,5 {sum(s * v[0] for s, v in zip(sh, ow)) * 1e4:+.1f} (×1e-4)'
    )
P(f'val: доли корзин ' + ', '.join(f'{m.mean():.3f}' for _, m in B))
P('P100_DONE')
