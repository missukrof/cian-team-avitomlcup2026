"""Teacher soft labels for self-training: per-feed softmax of the mean (z-normalised * scale) score of the given runs.

usage: python make_soft.py <out_prefix> <temperature_scale> run1 run2 ...
writes <out_prefix>_val.npy (from val_oof.npy: every feed predicted by a model that did not see its labels)
       <out_prefix>_test.npy (from test_ft.npy)
"""

import sys, numpy as np
from cup import load_part
from blend import znorm

ROOT = './tmp/cup2/data'
RUNS = './tmp/cup2/runs'
out, scale, runs = sys.argv[1], float(sys.argv[2]), sys.argv[3:]


def soft(part, fname):
    d = load_part(ROOT, part)
    off = d['c_off']
    n = len(off) - 1
    M = np.diff(off)
    fid = np.repeat(np.arange(n), M)
    z = np.mean([znorm(np.load(f'{RUNS}/{r}/{fname}'), off) for r in runs], 0).astype(np.float64) * scale
    mx = np.maximum.reduceat(z, off[:-1])
    e = np.exp(z - mx[fid])
    p = e / np.bincount(fid, e, n)[fid]
    return p.astype(np.float32), d


pv, d = soft('val', 'val_oof.npy')
np.save(out + '_val.npy', pv)
y = np.asarray(d['c_target'])
off = d['c_off']
fid = np.repeat(np.arange(len(off) - 1), np.diff(off))
print(
    'val: mean teacher prob on true positives',
    pv[y == 1].mean(),
    'mean max prob',
    np.maximum.reduceat(pv, off[:-1]).mean(),
    'CE',
    -(np.log(pv[y == 1] + 1e-12)).mean(),
)
pt, _ = soft('test', 'test_ft.npy')
np.save(out + '_test.npy', pt)
print('saved', out)
