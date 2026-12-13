# Cross-feed item f-statistics over val ∪ test (labels not used):
#  for row r (item X in feed A at t): n_other, mean f1/f2/f3/f5 of X in OTHER feeds, own - mean (personal residual),
#  next-appearance delta f5 (future), previous-appearance delta f5 (past), hours to next / since previous appearance.
# Output ./tmp/cup7/feat/{val,test}_fx.npy + fx_names.json
import numpy as np, sys, json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

P = {p: load(p, ['c_off', 'c_item', 'c_f', 'ts'], mmap=False) for p in ['val', 'test']}
items = np.concatenate([P[p]['c_item'] for p in ['val', 'test']]).astype(np.int64)
f = np.concatenate([P[p]['c_f'] for p in ['val', 'test']]).astype(np.float64)
t = np.concatenate([np.repeat(P[p]['ts'].astype(np.int64), np.diff(P[p]['c_off'])) for p in ['val', 'test']])
Nv = len(P['val']['c_item'])
uk, inv, cnt = np.unique(items, return_inverse=True, return_counts=True)
names = ['fx_n']
cols = [np.maximum(cnt[inv] - 1, 0).astype(np.float32)]
for j, nm in [(0, 'f1'), (1, 'f2'), (2, 'f3'), (4, 'f5')]:
    s = np.bincount(inv, weights=f[:, j])
    mo = (s[inv] - f[:, j]) / np.maximum(cnt[inv] - 1, 1)
    mo = np.where(cnt[inv] > 1, mo, np.nan)
    names += [f'fx_{nm}_mean', f'fx_{nm}_res']
    cols += [mo.astype(np.float32), (f[:, j] - mo).astype(np.float32)]
o = np.lexsort((t, items))
its = items[o]
nx = np.full(len(items), -1, np.int64)
pv = np.full(len(items), -1, np.int64)
sn = np.r_[its[1:] == its[:-1], False]
nx[o[sn]] = o[np.flatnonzero(sn) + 1]
sp_ = np.r_[False, its[1:] == its[:-1]]
pv[o[sp_]] = o[np.flatnonzero(sp_) - 1]
d5n = np.where(nx >= 0, f[np.maximum(nx, 0), 4] - f[:, 4], np.nan)
d5p = np.where(pv >= 0, f[:, 4] - f[np.maximum(pv, 0), 4], np.nan)
hn = np.where(nx >= 0, (t[np.maximum(nx, 0)] - t) / 3600.0, np.nan)
hp = np.where(pv >= 0, (t - t[np.maximum(pv, 0)]) / 3600.0, np.nan)
names += ['fx_d5_next', 'fx_d5_prev', 'fx_h_next', 'fx_h_prev']
cols += [d5n.astype(np.float32), d5p.astype(np.float32), hn.astype(np.float32), hp.astype(np.float32)]
M = np.stack(cols, 1)
np.save('./tmp/cup7/feat/val_fx.npy', M[:Nv])
np.save('./tmp/cup7/feat/test_fx.npy', M[Nv:])
json.dump(names, open('./tmp/cup7/feat/fx_names.json', 'w'))
v = load('val', ['c_off', 'c_tgt', 'c_f'], mmap=False)
y = v['c_tgt']
off = v['c_off']
tie = 1e-7 * v['c_f'][:, 0]
for i, n in enumerate(names):
    x = np.nan_to_num(M[:Nv, i].astype(np.float64), nan=-1e9 if 'res' not in n else 0.0)
    a = ndcg_feeds(x + tie, y, off)
    b = ndcg_feeds(-x + tie, y, off)
    print(f'{n:14s} single NDCG +{a:.4f} / -{b:.4f}  coverage {np.mean(~np.isnan(M[:Nv, i])):.3f}')
