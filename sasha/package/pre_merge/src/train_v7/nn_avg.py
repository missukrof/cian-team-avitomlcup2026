# feed-standardized average of NN scores -> ./tmp/cup7/nn/<name>/{val,test}.npy ; prints NDCG of members and average
import numpy as np, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

name = sys.argv[1]
members = sys.argv[2].split(',')


def zfeed(x, off):
    fi = feed_index(off)
    n = len(off) - 1
    c = np.diff(off).astype(np.float64)
    mu = np.bincount(fi, weights=x, minlength=n) / c
    sd = np.sqrt(np.maximum(np.bincount(fi, weights=x * x, minlength=n) / c - mu**2, 1e-12))
    return (x - mu[fi]) / sd[fi]


v = load('val', ['c_off', 'c_tgt'], mmap=False)
t = load('test', ['c_off'], mmap=False)
acc = {'val': 0, 'test': 0}
for m in members:
    for part, off in [('val', v['c_off']), ('test', t['c_off'])]:
        x = np.load(f'./tmp/cup7/nn/{m}/{part}.npy').astype(np.float64)
        acc[part] = acc[part] + zfeed(x, off)
    print(m, round(ndcg_feeds(np.load(f'./tmp/cup7/nn/{m}/val.npy'), v['c_tgt'], v['c_off']), 5))
import os

os.makedirs(f'./tmp/cup7/nn/{name}', exist_ok=True)
for part in ['val', 'test']:
    np.save(f'./tmp/cup7/nn/{name}/{part}.npy', (acc[part] / len(members)).astype(np.float32))
print(name, 'avg NDCG', round(ndcg_feeds(acc['val'], v['c_tgt'], v['c_off']), 5))
