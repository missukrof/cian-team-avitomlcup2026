"""v6 p2 (H1): места товара в выдаче прода у других людей (train) как признак кандидата val — добавкой к K3.
python p2_item_prodpos.py"""

import os, sys, numpy as np, resource

resource.setrlimit(resource.RLIMIT_AS, (50 << 30, 50 << 30))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6lib import *  # noqa

P = lambda *a: print(*a, flush=True)
cl = np.asarray(LD('train', 'c_len')).astype(np.int64)
n = len(cl)
off = np.concatenate([[0], np.cumsum(cl)])
it = np.asarray(LD('train', 'c_item')).astype(np.int64)
pos = np.asarray(LD('train', 'c_pos')).astype(np.int32)
y = np.asarray(LD('train', 'c_y')).astype(np.float64)
fid = np.repeat(np.arange(n), cl)
o = np.lexsort((pos, fid))
rk = np.empty(len(pos), np.int32)
rk[o] = (np.arange(len(pos)) - off[fid]).astype(np.int32)
del o  # ранг в ленте по pos
# выживание: доля лент длиннее r
mx = int(cl.max())
surv = 1.0 - np.cumsum(np.bincount(cl, minlength=mx + 2))[: mx + 1] / n  # surv[r] = P(len > r)
surv = np.maximum(surv, 1e-3)
# чистая кривая CTR по рангу (без последнего клика ленты), сглаженная корзинами
lastc = np.full(n, -1, np.int64)
w = np.flatnonzero(y > 0)
oo = np.argsort(rk[w], kind='stable')
lastc[fid[w][oo]] = rk[w][oo]
bef = rk < lastc[fid]
bk = np.unique(np.round(np.geomspace(1, mx + 1, 40)).astype(int))
b = np.digitize(rk, bk)
cc = np.bincount(b[bef], minlength=len(bk) + 1).astype(float)
ck = np.bincount(b[bef], weights=y[bef], minlength=len(bk) + 1)
ctr_b = ck / np.maximum(cc, 1)
P(
    'чистый CTR по корзинам ранга:',
    [round(float(x), 4) for x in ctr_b[:12]],
    '…',
    [round(float(x), 4) for x in ctr_b[-4:]],
)
ectr = ctr_b[b]  # ожидаемый CTR места
iu, inv = np.unique(it, return_inverse=True)
m = len(iu)
cnt = np.bincount(inv, minlength=m).astype(float)
S = {
    'cnt': np.log1p(cnt),
    'mlr': np.bincount(inv, weights=np.log1p(rk), minlength=m) / cnt,
    'top10': np.bincount(inv, weights=(rk < 10).astype(float), minlength=m) / cnt,
    'top30': np.bincount(inv, weights=(rk < 30).astype(float), minlength=m) / cnt,
    'ipw': np.log1p(np.bincount(inv, weights=1.0 / surv[rk], minlength=m)),
    'ipwtop': np.log1p(np.bincount(inv, weights=(rk < 10) / surv[rk], minlength=m)),
    'ectr': np.bincount(inv, weights=ectr, minlength=m) / cnt,
    'minr': np.log1p(
        np.minimum.reduceat(rk[np.argsort(inv, kind='stable')], np.r_[0, np.cumsum(cnt.astype(np.int64))[:-1]])
    ),
    'clk': np.log1p(np.bincount(inv, weights=y, minlength=m)),
    'lift': (np.bincount(inv, weights=y, minlength=m) + 0.02 * 5) / (np.bincount(inv, weights=ectr, minlength=m) + 5),
}
S['share_top'] = S['ipwtop'] - S['ipw']
P('товаров-кандидатов train', m, 'среднее показов', round(float(cnt.mean()), 2), 'медиана', float(np.median(cnt)))
del it, pos, y, fid, rk, b, bef, inv, ectr
B = K3()
V = B.V
P(f'K3 val: весь {B.n_all.mean():.6f} поздняя вперёд {B.n_fwd[B.late].mean():.6f}')
j = np.searchsorted(iu, B.item)
j[j >= m] = 0
ok = iu[j] == B.item
P(
    'покрытие кандидатов val товарами-кандидатами train:',
    round(float(ok.mean()), 4),
    '| CTR покрытых',
    round(float(V.y[ok].mean()), 4),
    'непокрытых',
    round(float(V.y[~ok].mean()), 4),
)
zb = zfeed(V, B.base_all)
P('формат: β: Δ весь val ×1e-4 ± sd | Δ поздняя вперёд ×1e-4 ± sd')
for k, t in S.items():
    x = t[j].astype(np.float64)
    z = zcov(V, x, ok)
    cy = float(np.corrcoef(z[ok], V.y[ok])[0, 1])
    cb = float(np.corrcoef(z[ok], zb[ok])[0, 1])
    P(f'-- {k}: корр. с кликом {cy:+.4f}, с K3 {cb:+.3f}, одна NDCG {ndcg(V, z + B.eps).mean():.4f}')
    B.show(k, z)
np.savez('./tmp/v6_kek/out/p2_item_tab.npz', iu=iu, **{k: v.astype(np.float32) for k, v in S.items()})
P('DONE')
