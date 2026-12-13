# User x item incidence from ALL histories (train + val + test) with the FIRST DAY each (user, item) pair is observed
# (MSK day of the earliest feed of that user whose history contains the item; train days 0..13, val/test later).
#   users: user_id>0 -> one user across all parts; user_id==0 -> every feed is its own user.
# Output ./tmp/cup7/cf/: ucode_{part}.npy, fday_{part}.npy (day per feed), items.npy (code -> item id), df.npy,
#   X_indptr / X_idx / X_day   (user-major: item codes + first day),  XT_indptr / XT_idx / XT_day (item-major: user codes + first day)
import numpy as np, sys, os, time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = './tmp/cup7/cf'
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
PARTS = ['train', 'val', 'test']
uids = {p: np.asarray(load(p, ['user_id'])['user_id']).astype(np.int64) for p in PARTS}
tss = {p: np.asarray(load(p, ['ts'])['ts']).astype(np.int64) for p in PARTS}
d0 = (tss['train'].min() + 3 * 3600) // 86400
FD = {p: ((tss[p] + 3 * 3600) // 86400 - d0).astype(np.int64) for p in PARTS}
for p in PARTS:
    np.save(f'{OUT}/fday_{p}.npy', FD[p].astype(np.int16))
    print(p, 'days', np.unique(FD[p]).tolist(), flush=True)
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
print('users', NU, 'with uid', NU0, round(time.time() - t0, 1), flush=True)


def work(a):
    p, lo, hi, k = a
    d = load(p, ['h_off', 'h_item'])
    hoff = np.asarray(d['h_off'])
    H = np.diff(hoff[lo : hi + 1])
    it = np.asarray(d['h_item'][hoff[lo] : hoff[hi]]).astype(np.int64)
    key = (np.repeat(UC[p][lo:hi], H) << 27) | it
    ku, idx = np.unique(key, return_index=True)  # first occurrence = earliest feed (feeds are in time order)
    np.save(f'{OUT}/_pk_{k}.npy', ku)
    np.save(f'{OUT}/_pd_{k}.npy', np.repeat(FD[p][lo:hi], H)[idx].astype(np.int8))
    return k, len(ku)


jobs = []
k = 0
for p in PARTS:
    F = len(UC[p])
    step = 150_000
    for lo in range(0, F, step):
        jobs.append((p, lo, min(lo + step, F), k))
        k += 1
with Pool(14) as pool:
    tot = sum(n for _, n in pool.imap_unordered(work, jobs))
key = np.concatenate([np.load(f'{OUT}/_pk_{j}.npy') for j in range(len(jobs))])
day = np.concatenate([np.load(f'{OUT}/_pd_{j}.npy') for j in range(len(jobs))])
for j in range(len(jobs)):
    os.remove(f'{OUT}/_pk_{j}.npy')
    os.remove(f'{OUT}/_pd_{j}.npy')
o = np.argsort(key, kind='stable')
key = key[o]
day = day[o]
del o  # chunks are in time order -> first of equal keys = earliest day
keep = np.r_[True, key[1:] != key[:-1]]
key = key[keep]
day = day[keep]
del keep
print(
    'distinct (user, item) pairs',
    len(key),
    '| by first day:',
    np.bincount(day.astype(np.int64)).tolist(),
    round(time.time() - t0, 1),
    flush=True,
)
u = (key >> 27).astype(np.int64)
it = key & ((1 << 27) - 1)
del key
items, icode = np.unique(it, return_inverse=True)
del it
icode = icode.astype(np.int32)
NI = len(items)
np.save(f'{OUT}/items.npy', items)
np.save(f'{OUT}/X_indptr.npy', np.r_[0, np.cumsum(np.bincount(u, minlength=NU))].astype(np.int64))
np.save(f'{OUT}/X_idx.npy', icode)
np.save(f'{OUT}/X_day.npy', day)
df = np.bincount(icode, minlength=NI).astype(np.int32)
np.save(f'{OUT}/df.npy', df)
oi = np.argsort(icode, kind='stable')
np.save(f'{OUT}/XT_idx.npy', u[oi].astype(np.int32))
np.save(f'{OUT}/XT_day.npy', day[oi])
np.save(f'{OUT}/XT_indptr.npy', np.r_[0, np.cumsum(df.astype(np.int64))])
print('items', NI, 'done', round(time.time() - t0, 1), flush=True)
