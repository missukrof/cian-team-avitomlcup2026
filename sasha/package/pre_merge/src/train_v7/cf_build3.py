# Train IMPRESSIONS and CLICKS as user x item incidence (for "what was shown to / clicked by similar users" features).
#   pairs (user code, item) from train candidates with the first MSK day shown, and clicked pairs with the first click day.
#   item codes are over all candidate items of train ∪ val ∪ test (own code space: cand_items.npy).
# Output ./tmp/cup7/cf/: cand_items.npy, IT_indptr/IT_idx/IT_day (item -> users shown), CT_indptr/CT_idx/CT_day (item -> users clicked),
#   IU_key.npy (sorted user*NI+item keys of impressions, for own-user lookup) + IU_day.npy, CU_key.npy + CU_day.npy
import numpy as np, sys, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = './tmp/cup7/cf'
t0 = time.time()
tr = load('train', ['c_off', 'c_item', 'c_tgt'])
coff = np.asarray(tr['c_off'])
L = np.diff(coff)
uc = np.load(f'{OUT}/ucode_train.npy')
fd = np.load(f'{OUT}/fday_train.npy').astype(np.int8)
items_all = [np.unique(np.asarray(load(p, ['c_item'])['c_item'])) for p in ['train', 'val', 'test']]
items = np.unique(np.concatenate(items_all)).astype(np.int64)
NI = len(items)
np.save(f'{OUT}/cand_items.npy', items)
print('candidate items', NI, [len(x) for x in items_all], round(time.time() - t0, 1), flush=True)
ci = np.searchsorted(items, np.asarray(tr['c_item']).astype(np.int64)).astype(np.int64)
u = np.repeat(uc, L)
d = np.repeat(fd, L)
y = np.asarray(tr['c_tgt']) > 0
NU = int(np.load(f'{OUT}/X_indptr.npy').shape[0] - 1)


def build(mask, pref):
    k = (u[mask] * NI + ci[mask]) if mask is not None else (u * NI + ci)
    dd = d[mask] if mask is not None else d
    o = np.argsort(k, kind='stable')
    k = k[o]
    dd = dd[o]
    del o  # rows are in time order -> first of equal keys = earliest day
    keep = np.r_[True, k[1:] != k[:-1]]
    k = k[keep]
    dd = dd[keep]
    np.save(f'{OUT}/{pref}U_key.npy', k)
    np.save(f'{OUT}/{pref}U_day.npy', dd)
    it = (k % NI).astype(np.int64)
    us = (k // NI).astype(np.int32)
    oi = np.argsort(it, kind='stable')
    np.save(f'{OUT}/{pref}T_idx.npy', us[oi])
    np.save(f'{OUT}/{pref}T_day.npy', dd[oi])
    np.save(f'{OUT}/{pref}T_indptr.npy', np.r_[0, np.cumsum(np.bincount(it, minlength=NI))].astype(np.int64))
    print(
        pref,
        'pairs',
        len(k),
        '| by day',
        np.bincount(dd.astype(np.int64)).tolist(),
        round(time.time() - t0, 1),
        flush=True,
    )


build(None, 'I')
build(y, 'C')
print('done', round(time.time() - t0, 1), flush=True)
