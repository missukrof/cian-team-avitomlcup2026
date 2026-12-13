# Popularity of HISTORY items as an input of history tokens (the nets see only the content embedding, category and event type of a history event;
# in the collaborative features the idf weight of a history item matters a lot).
# One table per part, row = embedding index of that part's table (+ a zero row at the end), 3 cols, float16:
#   log1p(#users with the item in their histories, whole base) / 10, log1p(train impressions of the item) / 10, log1p(train clicks) / 10
# Usage: python feat_hpop.py  -> ./tmp/cup7/hpop/{part}_hpop.npy
import numpy as np, sys, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = './tmp/cup7/hpop'
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
MAXI = 111_400_000
items = np.load('./tmp/cup7/cf/items.npy')
df = np.load('./tmp/cup7/cf/df.npy')
assert items[-1] < MAXI
dfi = np.zeros(MAXI, np.float32)
dfi[items] = df
dfi[0] = 0
tr = load('train', ['c_item', 'c_tgt'])
ci = np.asarray(tr['c_item']).astype(np.int64)
imp = np.bincount(ci, minlength=MAXI).astype(np.float32)
clk = np.bincount(ci, weights=np.asarray(tr['c_tgt']).astype(np.float64), minlength=MAXI).astype(np.float32)
imp[0] = 0
clk[0] = 0
print('item tables', round(time.time() - t0, 1), flush=True)
for part in ['val', 'test', 'train']:
    d = load(part, ['c_eidx', 'c_item', 'h_eidx', 'h_item'])
    NE = EMB_N[part]
    ti = np.full(NE + 1, -1, np.int64)
    for ke, ki in [('h_eidx', 'h_item'), ('c_eidx', 'c_item')]:
        n = len(d[ke])
        for s in range(0, n, 50_000_000):
            e = np.asarray(d[ke][s : s + 50_000_000]).astype(np.int64)
            it = np.asarray(d[ki][s : s + 50_000_000]).astype(np.int64)
            ok = e >= 0
            ti[e[ok]] = it[ok]
    m = ti > 0
    X = np.zeros((NE + 1, 3), np.float16)
    X[m, 0] = np.log1p(dfi[ti[m]]) / 10
    X[m, 1] = np.log1p(imp[ti[m]]) / 10
    X[m, 2] = np.log1p(clk[ti[m]]) / 10
    np.save(f'{OUT}/{part}_hpop.npy', X)
    he = np.asarray(d['h_eidx'][:20_000_000]).astype(np.int64)
    hv = X[np.where(he < 0, NE, he)].astype(np.float32)
    print(
        f'{part}: table rows {NE + 1}, with an item {m.mean():.4f}; history events (first 20M): df>0 {float((hv[:, 0] > 0).mean()):.4f}, train impressions>0 {float((hv[:, 1] > 0).mean()):.4f}, clicks>0 {float((hv[:, 2] > 0).mean()):.4f}; '
        f'mean values {hv.mean(0).round(3).tolist()}',
        flush=True,
    )
os.system(f'cd {OUT} && md5sum *_hpop.npy > MD5.txt && cat MD5.txt')
print('done', round(time.time() - t0, 1))
