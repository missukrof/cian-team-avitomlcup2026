"""v6 20.11 p79: различается ли оптимум весов стака для лент с покрытием «будущими показами» и без него.
Зачем: лент, где покрыто >= 20 % строк, — 13,7 % в val, 66,6 % в public и 27,8 % в private (p74). Public на две трети состоит из покрытых лент, private — на 72 % из непокрытых.
Если оптимум весов на двух частях разный, один общий вес — компромисс, смещённый public в сторону покрытых лент.
База — файл 13 (S 0,56, U 0,20, v2_08 0,3, U17 1,6, G6 1,0, m1 ×2, covl, ho). Одиночные правки; Δ NDCG ×1e-4 ± sd бутстрепа по лентам своей части:
весь val | ленты без покрытых строк (N) | ленты с покрытыми строками (C) — на частях «весь val»; затем то же на поздней половине вперёд."""

import sys, os

D4 = './tmp/v6_kek/recheck/V4_closures'
sys.path.insert(0, D4)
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
    S=0.56, A=0.0, lgb=0.0, U=0.20, VC=0.3, V6=0.0, m1=0.1 * kap * 2.0, covl=0.5 * kap, ho=0.3 * kap, lam=1.6, wx=1.0
)
G6 = 'v6x_ssl_pd045_s74_x2g v6x_ssl_pd045_s75_x2g v6x_ssl_pd045_drop00_s74_x2g v6x_ssl_pd045_s76_x2g v6x_ssl_pd045_s73_x2g v6xg_pd045_drop00_s74_x2g'.split()
fu = fam(U17)
f6 = fam(G6)
cov = np.load('./tmp/v6_kek/x2/val_x2.npy', mmap_mode='r')[:, -1].astype(np.float64)[ix]
fv = fsum(V, cov) / V.sizes
N = fv <= 0
C = fv > 0
C2 = fv >= 0.2
P(
    f'лент val {V.nF}: без покрытых строк {N.mean():.3f}, с покрытыми {C.mean():.3f} (из них >= 20 % строк: {C2.mean():.3f}); поздняя половина: N {(N & late).sum()}, C {(C & late).sum()}'
)


def nd(**kw):
    p = dict(P13)
    p.update(kw)
    w = np.array([p[k] for k in KEYS])
    sA, sF = MA @ w + p['lam'] * fu + p['wx'] * f6, MF @ w + p['lam'] * fu + p['wx'] * f6
    return ndcg(V, sA + rule + eps), ndcg(V, sF + rule + eps)


b = nd()
P(
    f'файл 13: весь {b[0].mean():.5f} | N {b[0][N].mean():.5f} | C {b[0][C].mean():.5f} | C>=20% {b[0][C2].mean():.5f};  поздняя вперёд: весь {b[1][late].mean():.5f} | N {b[1][late & N].mean():.5f} | C {b[1][late & C].mean():.5f}'
)


def f1(d, m):
    x = ms(d[m], 1000)
    return f'{x[0]:+6.1f}±{x[1]:4.1f}'


RES = {}


def show(nm, **kw):
    x = nd(**kw)
    dA = x[0] - b[0]
    dF = x[1] - b[1]
    RES[nm] = (dA, dF)
    P(
        f'  {nm:<22} весь {f1(dA, np.ones(V.nF, bool))} | N {f1(dA, N)} | C {f1(dA, C)} | C>=20% {f1(dA, C2)}   поздняя вперёд: N {f1(dF, late & N)} | C {f1(dF, late & C)}'
    )


G = [
    (
        '-- старые сети (с признаками X2 на входе)',
        [
            ('S 0', dict(S=0.0)),
            ('S 0,28', dict(S=0.28)),
            ('S 0,42', dict(S=0.42)),
            ('S 0,84', dict(S=0.84)),
            ('S 1,12', dict(S=1.12)),
            ('U 0', dict(U=0.0)),
            ('U 0,40', dict(U=0.40)),
            ('U 0,60', dict(U=0.60)),
            ('S 0 и U 0', dict(S=0.0, U=0.0)),
        ],
    ),
    ('-- внешняя часть', [('v2_08 0', dict(VC=0.0)), ('v2_08 0,6', dict(VC=0.6))]),
    (
        '-- семейство v6 (без X2) и группа G6 (с X2)',
        [
            ('U17 0,8', dict(lam=0.8)),
            ('U17 1,2', dict(lam=1.2)),
            ('U17 2,0', dict(lam=2.0)),
            ('U17 2,4', dict(lam=2.4)),
            ('U17 3,0', dict(lam=3.0)),
            ('G6 0', dict(wx=0.0)),
            ('G6 0,5', dict(wx=0.5)),
            ('G6 1,5', dict(wx=1.5)),
            ('G6 2,0', dict(wx=2.0)),
            ('G6 3,0', dict(wx=3.0)),
        ],
    ),
    (
        '-- поправки',
        [
            ('m1 ×0', dict(m1=0.0)),
            ('m1 ×1', dict(m1=P13['m1'] * 0.5)),
            ('m1 ×3', dict(m1=P13['m1'] * 1.5)),
            ('m1 ×4', dict(m1=P13['m1'] * 2.0)),
            ('covl ×0', dict(covl=0.0)),
            ('covl ×0,5', dict(covl=P13['covl'] * 0.5)),
            ('covl ×1,5', dict(covl=P13['covl'] * 1.5)),
            ('ho ×0', dict(ho=0.0)),
            ('ho ×0,5', dict(ho=P13['ho'] * 0.5)),
            ('ho ×1,5', dict(ho=P13['ho'] * 1.5)),
        ],
    ),
]
for title, items in G:
    P(title)
    for nm, kw in items:
        show(nm, **kw)
P('P79_DONE')
