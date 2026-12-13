# User x item incidence from ALL histories (train + val + test) for collaborative features.
#   users: user_id>0 -> one user across all parts; user_id==0 -> every feed is its own user.
# Output ./tmp/cup7/cf/: ucode_{part}.npy (user code per feed), items.npy (item code -> item id),
#   X_indptr.npy / X_idx.npy (CSR user -> sorted item codes), XT_indptr.npy / XT_idx.npy (CSC item -> user codes), df.npy
import numpy as np, sys, os, time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = './tmp/cup7/cf'
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
PARTS = ['train', 'val', 'test']
uids = {p: np.asarray(load(p, ['user_id'])['user_id']).astype(np.int64) for p in PARTS}
alluid = np.concatenate([uids[p] for p in PARTS])
pos = alluid > 0
uu = np.unique(alluid[pos])
NU0 = len(uu)
code = np.empty(len(alluid), np.int64)
code[pos] = np.searchsorted(uu, alluid[pos])
code[~pos] = NU0 + np.arange(int((~pos).sum()))
NU = NU0 + int((~pos).sum())
o = 0
UC = {}
for p in PARTS:
    UC[p] = code[o : o + len(uids[p])]
    o += len(uids[p])
    np.save(f'{OUT}/ucode_{p}.npy', UC[p])
print(
    'users',
    NU,
    'of them with uid',
    NU0,
    '| feeds',
    {p: len(UC[p]) for p in PARTS},
    round(time.time() - t0, 1),
    flush=True,
)


def work(a):
    p, lo, hi, k = a
    d = load(p, ['h_off', 'h_item'])
    hoff = np.asarray(d['h_off'])
    H = np.diff(hoff[lo : hi + 1])
    it = np.asarray(d['h_item'][hoff[lo] : hoff[hi]]).astype(np.int64)
    key = np.unique((np.repeat(UC[p][lo:hi], H) << 27) | it)
    np.save(f'{OUT}/_pairs_{k}.npy', key)
    return k, len(key)


jobs = []
k = 0
for p in PARTS:
    F = len(UC[p])
    step = 150_000
    for lo in range(0, F, step):
        jobs.append((p, lo, min(lo + step, F), k))
        k += 1
with Pool(14) as pool:
    tot = 0
    for kk, n in pool.imap_unordered(work, jobs):
        tot += n
print('chunk-unique pairs', tot, round(time.time() - t0, 1), flush=True)
key = np.concatenate([np.load(f'{OUT}/_pairs_{j}.npy') for j in range(len(jobs))])
key.sort()
keep = np.r_[True, key[1:] != key[:-1]]
key = key[keep]
del keep
for j in range(len(jobs)):
    os.remove(f'{OUT}/_pairs_{j}.npy')
print('distinct (user, item) pairs', len(key), round(time.time() - t0, 1), flush=True)
u = (key >> 27).astype(np.int64)
it = key & ((1 << 27) - 1)
del key
items, icode = np.unique(it, return_inverse=True)
del it
icode = icode.astype(np.int32)
NI = len(items)
indptr = np.r_[0, np.cumsum(np.bincount(u, minlength=NU))].astype(np.int64)
np.save(f'{OUT}/items.npy', items)
np.save(f'{OUT}/X_indptr.npy', indptr)
np.save(f'{OUT}/X_idx.npy', icode)
df = np.bincount(icode, minlength=NI).astype(np.int32)
np.save(f'{OUT}/df.npy', df)
print(
    'items',
    NI,
    '| df quantiles 50/90/99/99.9/max',
    np.quantile(df, [0.5, 0.9, 0.99, 0.999, 1]).tolist(),
    '| user degree quantiles 50/90/99/max',
    np.quantile(np.diff(indptr), [0.5, 0.9, 0.99, 1]).tolist(),
    round(time.time() - t0, 1),
    flush=True,
)
oi = np.argsort(icode, kind='stable')
np.save(f'{OUT}/XT_idx.npy', u[oi].astype(np.int32))
np.save(f'{OUT}/XT_indptr.npy', np.r_[0, np.cumsum(df.astype(np.int64))])
print(
    'popularity-weighted mean df (cost of user-kNN per history item):',
    round(float((df.astype(np.float64) ** 2).sum() / df.sum()), 1),
)
print('done', round(time.time() - t0, 1), flush=True)
