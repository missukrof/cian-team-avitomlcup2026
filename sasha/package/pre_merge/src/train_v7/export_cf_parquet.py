# Export collaborative features keyed by feed_id, item_id to parquet on the share (parts of ~20M rows), with md5 check of every part.
# Rows keep the organisers' order of candidates inside a feed; feeds go in (timestamp, feed_id) order.
# Usage: python export_cf_parquet.py
import numpy as np, sys, os, hashlib
import pyarrow as pa, pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

S = os.path.expanduser(os.path.expandvars('$SASHA_STORE/avito_cup_v7/feat_cf/parquet'))
os.makedirs(S, exist_ok=True)
names = [
    's_all',
    'n_all',
    's100',
    'n100',
    's_f20',
    'n_f20',
    's_f5',
    'n_f5',
    'ss_all',
    'ss_f20',
    'ss_f5',
    'ldf',
    'seen',
    'own',
    'lbase',
    'mx_all',
    'mx_f20',
    'nl_all',
]


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


lines = []
for part, step in [('val', 10**9), ('test', 10**9), ('train', 20_000_000)]:
    d = load(part, ['feed_id', 'c_off', 'c_item'])
    off = np.asarray(d['c_off'])
    L = np.diff(off)
    fid = np.asarray(d['feed_id'])
    N = int(off[-1])
    X = np.load(f'./tmp/cup7/cf/{part}_cf.npy', mmap_mode='r')
    assert len(X) == N
    bounds = [0]
    while bounds[-1] < len(L):
        nxt = int(np.searchsorted(off, off[bounds[-1]] + step, 'right')) - 1
        bounds.append(min(max(nxt, bounds[-1] + 1), len(L)))
    for k in range(len(bounds) - 1):
        a, b = bounds[k], bounds[k + 1]
        r0, r1 = int(off[a]), int(off[b])
        cols = {
            'feed_id': np.repeat(fid[a:b], L[a:b]).astype(np.int32),
            'item_id': np.asarray(d['c_item'][r0:r1]).astype(np.int32),
        }
        blk = np.asarray(X[r0:r1]).astype(np.float32)
        for j, n in enumerate(names):
            cols['cf_' + n] = blk[:, j]
        fn = f'{part}.parquet' if len(bounds) == 2 else f'{part}_part{k:02d}.parquet'
        tmp = f'./tmp/cup7/_exp_{fn}'
        pq.write_table(pa.table(cols), tmp, compression='zstd')
        os.system(f'cp {tmp} {S}/{fn}')
        m1 = md5(tmp)
        m2 = md5(f'{S}/{fn}')
        os.remove(tmp)
        status = 'OK' if m1 == m2 else 'MD5 MISMATCH'
        lines.append(f'{m1}  {fn}  rows={r1 - r0}  {status}')
        print(lines[-1], flush=True)
open(f'{S}/MD5.txt', 'w').write('\n'.join(lines) + '\n')
os.system(f'cp ./tmp/cup7/README_feat_cf.md {S}/README.md')
print('export done')
