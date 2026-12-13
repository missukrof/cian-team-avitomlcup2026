"""v6 p12: признаки f1..f5 — товарные или персональные, и что даёт их динамика в более поздних лентах (val + test вместе).
A) одинаковы ли f у одного товара в двух лентах, близких по времени;
B) для кандидата val, у которого есть более поздний показ (val/test): прирост f_k к следующему показу ~ клик; добавкой к K3.
python p12_f_dynamics.py"""

import os, sys, numpy as np, resource

resource.setrlimit(resource.RLIMIT_AS, (50 << 30, 50 << 30))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6lib import *  # noqa

P = lambda *a: print(*a, flush=True)


def part(p):
    cl = np.asarray(LD(p, 'c_len')).astype(np.int64)
    return dict(
        cl=cl,
        item=np.asarray(LD(p, 'c_item')).astype(np.int64),
        f=np.asarray(LD(p, 'c_f')).astype(np.float64),
        ts=np.repeat(np.asarray(LD(p, 'ts')).astype(np.int64), cl),
        feed=np.repeat(np.asarray(LD(p, 'feed_id')).astype(np.int64), cl),
        user=np.repeat(np.asarray(LD(p, 'user_id')).astype(np.int64), cl),
    )


va, te = part('val'), part('test')
nv = len(va['item'])
item = np.concatenate([va['item'], te['item']])
f = np.concatenate([va['f'], te['f']])
ts = np.concatenate([va['ts'], te['ts']])
feed = np.concatenate([va['feed'], te['feed']])
o = np.lexsort((ts, item))
same = item[o][1:] == item[o][:-1]
i0, i1 = o[:-1][same], o[1:][same]
dt = ts[i1] - ts[i0]
P(
    f'A. пар соседних показов одного товара (val+test): {len(i0)}; доля кандидатов val с более поздним показом: {np.isin(np.arange(nv), i0).mean():.3f}'
)
for lo, hi in ((0, 60), (60, 600), (600, 3600), (3600, 6 * 3600), (6 * 3600, 86400), (86400, 10**9)):
    m = (dt >= lo) & (dt < hi)
    P(
        f'   Δt {lo}-{hi} с: пар {int(m.sum())}; доля точных совпадений f1..f5: '
        + ' '.join(f'{(f[i1[m], k] == f[i0[m], k]).mean():.3f}' for k in range(5))
        + ' | средний |Δ|: '
        + ' '.join(f'{np.abs(f[i1[m], k] - f[i0[m], k]).mean():.4f}' for k in range(5))
    )
# B. прирост к следующему показу для кандидатов val
nxt = np.full(len(item), -1, np.int64)
nxt[i0] = i1
B = K3()
V = B.V
key = va['feed'] * (1 << 32) + va['item']
ko = np.argsort(key)
kc = B.feed * (1 << 32) + B.item
ix = ko[np.searchsorted(key[ko], kc)]
assert np.array_equal(key[ix], kc)
has = nxt[:nv] >= 0
j = np.maximum(nxt[:nv], 0)
dfv = (f[j] - f[:nv]) * has[:, None]
dtv = (ts[j] - ts[:nv]) * has
zb = zfeed(V, B.base_all)
okr = has[ix]
P(
    f'B. кандидатов val с более поздним показом: {okr.mean():.4f}; CTR у них {V.y[okr].mean():.4f}, у остальных {V.y[~okr].mean():.4f}'
)
P('формат: β: Δ весь val ×1e-4 ± sd | Δ поздняя вперёд ×1e-4 ± sd')
for k in range(5):
    x = dfv[ix, k]
    for nm, m in (('все Δt', okr), ('Δt < 6 ч', okr & (dtv[ix] < 6 * 3600)), ('Δt < 1 сут', okr & (dtv[ix] < 86400))):
        z = zcov(V, x, m)
        cy = float(np.corrcoef(x[m], V.y[m])[0, 1])
        cb = float(np.corrcoef(z[m], zb[m])[0, 1])
        up = m & (x > 1e-9)
        dn = m & (x < -1e-9)
        eq = m & (np.abs(x) <= 1e-9)
        P(
            f'-- Δf{k + 1} ({nm}, покрытие {m.mean():.3f}): корр. с кликом {cy:+.4f}, с K3 {cb:+.3f}; CTR при росте {V.y[up].mean():.4f} ({up.mean():.3f}), без изменения {V.y[eq].mean() if eq.any() else float("nan"):.4f} ({eq.mean():.3f}), при падении {V.y[dn].mean() if dn.any() else float("nan"):.4f} ({dn.mean():.3f})'
        )
        if nm == 'все Δt':
            B.show(f'Δf{k + 1}', z, betas=(-0.2, -0.1, 0.1, 0.2, 0.4))
P('DONE')
