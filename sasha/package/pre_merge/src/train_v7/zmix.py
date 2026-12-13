# z-score blend of ready score files: out = sum_i w_i * z_feed(score_i), for val and test.  Usage: python zmix.py <out_dir> <w1>:<dir1>[:<suffix>] <w2>:<dir2>[:<suffix>] ...
# <dir> holds val<suffix>.npy / test<suffix>.npy (suffix "" or "_ema").  Prints val NDCG raw / with the link rule.
import numpy as np, sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
res = {}
for part in ('val', 'test'):
    d = load(part, ['c_off'] + (['c_tgt'] if part == 'val' else []), mmap=False)
    off = d['c_off']
    L = np.diff(off)
    F = len(L)
    fi = feed_index(off)

    def zf(x):
        x = x.astype(np.float64)
        mu = np.bincount(fi, weights=x, minlength=F) / L
        sd = np.sqrt(np.maximum(np.bincount(fi, weights=x * x, minlength=F) / L - mu**2, 1e-12))
        return (x - mu[fi]) / sd[fi]

    s = 0
    for a in sys.argv[2:]:
        q = a.split(':')
        w = float(q[0])
        sfx = q[2] if len(q) > 2 else ''
        s = s + w * zf(np.load(f'{q[1]}/{part}{sfx}.npy'))
    np.save(f'{out}/{part}.npy', s.astype(np.float32))
    if part == 'val':
        lk = np.load('./tmp/cup7/feat/val_link.npy')[:, 0] > 0
        print(
            f'{os.path.basename(out)}: val NDCG raw {ndcg_feeds(s, d["c_tgt"], off):.5f}, with link {ndcg_feeds(zf(s) + 10.0 * lk, d["c_tgt"], off):.5f}'
        )
