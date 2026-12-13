"""v6 p5: что сортирует прод и как это связано с кликом при случайном показе.
A) train: средние f1..f5 по рангу прода (что прод ставит наверх); связь f с кликом внутри ленты train (до последнего клика);
B) val: связь f1..f5 с кликом внутри ленты, NDCG каждого признака (+/-), случайный уровень.
python p5_prod_vs_click.py"""

import os, sys, numpy as np, resource

resource.setrlimit(resource.RLIMIT_AS, (50 << 30, 50 << 30))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6lib import *  # noqa

P = lambda *a: print(*a, flush=True)
NF = 600000
cl = np.asarray(LD('train', 'c_len')[:NF]).astype(np.int64)
off = np.concatenate([[0], np.cumsum(cl)])
m = int(off[-1])
pos = np.asarray(LD('train', 'c_pos')[:m]).astype(np.int64)
y = np.asarray(LD('train', 'c_y')[:m]).astype(np.float64)
f = np.asarray(LD('train', 'c_f')[:m]).astype(np.float64)
fid = np.repeat(np.arange(NF), cl)
o = np.lexsort((pos, fid))
rk = np.empty(m, np.int64)
rk[o] = np.arange(m) - off[fid]
bk = [0, 1, 2, 3, 5, 8, 13, 20, 30, 50, 80, 130, 200, 400]
b = np.digitize(rk, bk) - 1
P('A. train (первые 600 тыс. лент): средние f1..f5 по рангу прода')
for j in range(len(bk) - 1):
    mm = b == j
    P(
        f'   ранг {bk[j]:>3}-{bk[j + 1] - 1:<3}: ' + ' '.join(f'{f[mm, k].mean():.3f}' for k in range(5)),
        f'| CTR {y[mm].mean():.4f}',
    )
long = cl[fid] >= 100
P('   то же только в лентах длиной >= 100 (состав лент один и тот же по всем рангам до 100):')
for j in range(len(bk) - 1):
    mm = (b == j) & long
    P(
        f'   ранг {bk[j]:>3}-{bk[j + 1] - 1:<3}: ' + ' '.join(f'{f[mm, k].mean():.3f}' for k in range(5)),
        f'| CTR {y[mm].mean():.4f}',
    )
lastc = np.full(NF, -1, np.int64)
w = np.flatnonzero(y > 0)
oo = np.argsort(rk[w], kind='stable')
lastc[fid[w][oo]] = rk[w][oo]
bef = rk < lastc[fid]


def infeed_corr(x, yy, g, msk):
    """корреляция внутри ленты: центрируем по ленте (только строки msk), общий Пирсон"""
    n = np.bincount(g[msk])
    n = np.maximum(n, 1)
    xc = x[msk] - (np.bincount(g[msk], weights=x[msk]) / n)[g[msk]]
    yc = yy[msk] - (np.bincount(g[msk], weights=yy[msk]) / n)[g[msk]]
    return float((xc * yc).sum() / np.sqrt((xc * xc).sum() * (yc * yc).sum() + 1e-12))


P('   корреляция внутри ленты train (кандидаты до последнего клика): с кликом / с рангом прода (минус = выше в выдаче)')
for k in range(5):
    P(
        f'   f{k + 1}: клик {infeed_corr(f[:, k], y, fid, bef):+.4f} | ранг {infeed_corr(f[:, k], np.log1p(rk.astype(float)), fid, np.ones(m, bool)):+.4f}'
    )
P(
    f'   ранг прода ~ клик (до последнего клика): {infeed_corr(np.log1p(rk.astype(float)), y, fid, bef):+.4f}; только ленты >= 100: {infeed_corr(np.log1p(rk.astype(float)), y, fid, bef & long):+.4f}'
)
B = K3()
V = B.V
R = V.raw
rnd = ndcg(V, B.eps).mean()
P(f'B. val: случайный порядок NDCG {rnd:.4f}; K3 {B.n_all.mean():.4f}')
g = V.gi
allm = np.ones(V.n, bool)
for k in range(5):
    x = R[f'f{k + 1}'].astype(np.float64)
    z = zfeed(V, x)
    P(
        f'   f{k + 1}: корр. с кликом внутри ленты {infeed_corr(x, V.y, g, allm):+.4f}; NDCG по +f {ndcg(V, z + B.eps).mean():.4f}, по −f {ndcg(V, -z + B.eps).mean():.4f}; среднее в val {x.mean():.3f}'
    )
for nm in ('k7_cup3_naux', 'k7_cup3_nbase', 'VC', 'V6'):
    z = zfeed(V, R[nm])
    P(f'   {nm}: NDCG {ndcg(V, z + B.eps).mean():.4f}')
P('DONE')
