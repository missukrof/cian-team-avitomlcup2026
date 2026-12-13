"""v6 p14: на что опирается голова порядка прода на val: корреляции её z со z признаков внутри ленты и то же для головы клика.
python p14_head2_anatomy.py <val_aux.npy> <val_zs.npy>   (порядок данных cup3)"""

import os, sys, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6lib import *  # noqa

V = load('val')
R = V.raw
cl = np.asarray(LD('val', 'c_len')).astype(np.int64)
key = np.repeat(np.asarray(LD('val', 'feed_id')).astype(np.int64), cl) * (1 << 32) + np.asarray(
    LD('val', 'c_item')
).astype(np.int64)
ko = np.argsort(key)
kc = R['feed_id'].astype(np.int64) * (1 << 32) + R['item_id'].astype(np.int64)
ix = ko[np.searchsorted(key[ko], kc)]
a = zfeed(V, np.load(sys.argv[1]).astype(np.float64)[ix])
c = zfeed(V, np.load(sys.argv[2]).astype(np.float64)[ix])
F = np.load('./tmp/v6_kek/out/p3_feats.npz')
nr = V.sizes >= 8
fc = lambda x, y_: float(fcorr(V, x, y_)[nr].mean())
print(
    f'голова порядка ~ голова клика: {fc(a, c):+.3f}; с кликом: порядок {fc(a, zfeed(V, V.y)):+.4f}, клик-голова {fc(c, zfeed(V, V.y)):+.4f}'
)
for k in ('f1', 'f2', 'f3', 'f4', 'f5', 'cold', 'in_hist', 'cat_cnt'):
    z = zfeed(V, R[k].astype(np.float64))
    print(f'  {k:>8}: порядок {fc(a, z):+.3f} | клик-голова {fc(c, z):+.3f} | сам клик {fc(z, zfeed(V, V.y)):+.4f}')
# остаток: связь головы порядка с кликом при фиксированной голове клика (регрессия по z в ленте)
res = a - fc(a, c) * c
print(f'остаток головы порядка после вычета головы клика ~ клик: {fc(zfeed(V, res), zfeed(V, V.y)):+.4f}')
