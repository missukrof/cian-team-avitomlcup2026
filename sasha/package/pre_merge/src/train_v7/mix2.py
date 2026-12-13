# fixed-weight mix of two groups of nets (feed-z averages): out = mean_z(A) + w * mean_z(D) ; saves val/test to ./tmp/cup7/nn/<name>/
import numpy as np, sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

name, A, D, w = sys.argv[1], sys.argv[2].split(','), sys.argv[3].split(','), float(sys.argv[4])
ROOT = os.environ.get(
    'MIX_ROOT', 'out'
)  # directory with nn_<tag>/{val,test}.npy (out_x = re-inference with other features)
v = load('val', ['c_off', 'c_tgt'], mmap=False)
t = load('test', ['c_off'], mmap=False)


def zf(x, off):
    fi = feed_index(off)
    n = len(off) - 1
    c = np.diff(off).astype(np.float64)
    x = x.astype(np.float64)
    mu = np.bincount(fi, weights=x, minlength=n) / c
    sd = np.sqrt(np.maximum(np.bincount(fi, weights=x * x, minlength=n) / c - mu**2, 1e-12))
    return (x - mu[fi]) / sd[fi]


os.makedirs(f'./tmp/cup7/nn/{name}', exist_ok=True)
for part, off in [('val', v['c_off']), ('test', t['c_off'])]:
    a = sum(zf(np.load(f'{ROOT}/nn_{m}/{part}.npy'), off) for m in A) / len(A)
    d = sum(zf(np.load(f'{ROOT}/nn_{m}/{part}.npy'), off) for m in D) / len(D)
    np.save(f'./tmp/cup7/nn/{name}/{part}.npy', (a + w * d).astype(np.float32))
lk = np.load('./tmp/cup7/feat/val_link.npy')[:, 0] > 0
s = np.load(f'./tmp/cup7/nn/{name}/val.npy').astype(np.float64)
per = ndcg_feeds(zf(s, v['c_off']) + 10.0 * lk, v['c_tgt'], v['c_off'], return_per_feed=True)
print(name, 'val', round(float(ndcg_feeds(s, v['c_tgt'], v['c_off'])), 5), 'with link', round(float(per.mean()), 5))
