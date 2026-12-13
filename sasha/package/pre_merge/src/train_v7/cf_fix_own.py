# Make the "own" column (13) of val/test collaborative features causal, as in train: the (own user, item) pair counts only if it was
# first observed in a feed of a STRICTLY EARLIER MSK day than this feed (otherwise it flags the future-history "link" rows).
# Old files are kept as {part}_cf_ownleak.npy.  Usage: python cf_fix_own.py
import numpy as np, sys, os, hashlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = './tmp/cup7/cf'
items = np.load(f'{OUT}/items.npy')
indptr = np.load(f'{OUT}/X_indptr.npy')
idx = np.load(f'{OUT}/X_idx.npy')
xday = np.load(f'{OUT}/X_day.npy')
NU = len(indptr) - 1
NI = len(items)
pairkey = np.repeat(np.arange(NU, dtype=np.int64), np.diff(indptr)) * NI + idx
for part in ['val', 'test']:
    d = load(part, ['c_off', 'c_item'], mmap=False)
    off = d['c_off']
    L = np.diff(off)
    uc = np.load(f'{OUT}/ucode_{part}.npy')
    fd = np.load(f'{OUT}/fday_{part}.npy').astype(np.int64)
    M = np.load(f'{OUT}/{part}_cf.npy')
    if not os.path.exists(f'{OUT}/{part}_cf_ownleak.npy'):
        np.save(f'{OUT}/{part}_cf_ownleak.npy', M)
    it = d['c_item'].astype(np.int64)
    p = np.clip(np.searchsorted(items, it), 0, NI - 1)
    ok = items[p] == it
    q = np.repeat(uc, L) * NI + p
    pp = np.clip(np.searchsorted(pairkey, q), 0, len(pairkey) - 1)
    hit = ok & (pairkey[pp] == q)
    own_c = hit & (xday[pp] < np.repeat(fd, L))
    print(
        part,
        'own (any day)',
        int(hit.sum()),
        '-> causal own',
        int(own_c.sum()),
        '| old col sum',
        int((M[:, 13] > 0).sum()),
    )
    M[:, 13] = own_c.astype(np.float16)
    np.save(f'{OUT}/{part}_cf.tmp.npy', M)
    os.replace(f'{OUT}/{part}_cf.tmp.npy', f'{OUT}/{part}_cf.npy')
os.system(f'cd {OUT} && md5sum train_cf.npy val_cf.npy test_cf.npy > MD5.txt && cat MD5.txt')
