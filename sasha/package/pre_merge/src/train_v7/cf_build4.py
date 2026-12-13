# Event-type masks for the (user, item) pairs of cf_build2.py (same pair order): bit g set if the user has an event of group g on the item.
#   groups: 0 type1/source1 | 1 type1/source2 | 2 type1/other source | 3 type2 | 4 type3 | 5 type4 | 6 type5 | 7 type6 | 8 type7 | 9 type8 | 10 type9+
# Output ./tmp/cup7/cf/X_mask.npy (user-major, aligned with X_idx) and XT_mask.npy (item-major, aligned with XT_idx), uint16.
import numpy as np, sys, os, time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = './tmp/cup7/cf'
t0 = time.time()
PARTS = ['train', 'val', 'test']
UC = {p: np.load(f'{OUT}/ucode_{p}.npy') for p in PARTS}


def grp(et, es):
    g = np.where(et == 1, np.where(es == 1, 0, np.where(es == 2, 1, 2)), np.minimum(et + 1, 10))
    return g


def work(a):
    p, lo, hi, k = a
    d = load(p, ['h_off', 'h_item', 'h_et', 'h_es'])
    hoff = np.asarray(d['h_off'])
    H = np.diff(hoff[lo : hi + 1])
    sl = slice(hoff[lo], hoff[hi])
    it = np.asarray(d['h_item'][sl]).astype(np.int64)
    et = np.asarray(d['h_et'][sl]).astype(np.int64)
    es = np.asarray(d['h_es'][sl]).astype(np.int64)
    key = (np.repeat(UC[p][lo:hi], H) << 27) | it
    bit = (1 << grp(et, es)).astype(np.uint16)
    o = np.argsort(key, kind='stable')
    key = key[o]
    bit = bit[o]
    st = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    np.save(f'{OUT}/_mk_{k}.npy', key[st])
    np.save(f'{OUT}/_mm_{k}.npy', np.bitwise_or.reduceat(bit, st))
    return k


jobs = []
k = 0
for p in PARTS:
    F = len(UC[p])
    step = 150_000
    for lo in range(0, F, step):
        jobs.append((p, lo, min(lo + step, F), k))
        k += 1
with Pool(10) as pool:
    for _ in pool.imap_unordered(work, jobs):
        pass
key = np.concatenate([np.load(f'{OUT}/_mk_{j}.npy') for j in range(len(jobs))])
msk = np.concatenate([np.load(f'{OUT}/_mm_{j}.npy') for j in range(len(jobs))])
for j in range(len(jobs)):
    os.remove(f'{OUT}/_mk_{j}.npy')
    os.remove(f'{OUT}/_mm_{j}.npy')
o = np.argsort(key, kind='stable')
key = key[o]
msk = msk[o]
del o
st = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
msk = np.bitwise_or.reduceat(msk, st)
key = key[st]
indptr = np.load(f'{OUT}/X_indptr.npy')
idx = np.load(f'{OUT}/X_idx.npy')
items = np.load(f'{OUT}/items.npy')
assert len(key) == len(idx), (len(key), len(idx))
assert np.array_equal(np.searchsorted(items, key[:1000000] & ((1 << 27) - 1)), idx[:1000000])
np.save(f'{OUT}/X_mask.npy', msk)
oi = np.argsort(idx, kind='stable')
np.save(f'{OUT}/XT_mask.npy', msk[oi])
print(
    'pairs',
    len(msk),
    '| share of pairs with each group bit:',
    [round(float(((msk >> g) & 1).mean()), 4) for g in range(11)],
    'done',
    round(time.time() - t0, 1),
    flush=True,
)
