# Causal item statistics as NN inputs (float16, 6 cols):
#   [log1p imp, log1p clk, smoothed CTR*40, log1p days since first seen, log1p days since last seen (99 if none), seen flag]
#   train rows: from train candidate rows of STRICTLY EARLIER days (MSK); val/test rows: from all train.
# Output ./tmp/cup7/istat/{train,val,test}_istat.npy
import numpy as np, sys, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = os.environ.get('CUP7_IS', './data/cup7/istat')
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
tr = load('train', ['c_off', 'c_item', 'c_tgt', 'ts'])
off = np.asarray(tr['c_off'])
L = np.diff(off)
N = int(off[-1])
ts_row = np.repeat(np.asarray(tr['ts']).astype(np.int64), L)
day = (ts_row + 3 * 3600) // 86400
day -= day.min()
item = np.asarray(tr['c_item']).astype(np.int64)
y = np.asarray(tr['c_tgt']).astype(np.float64)
ND = int(day.max()) + 1
# per (item, day) aggregates
key = item * 32 + day
o = np.argsort(key, kind='stable')
ks = key[o]
newk = np.r_[True, ks[1:] != ks[:-1]]
gid = np.cumsum(newk) - 1
uk = ks[newk]
g_imp = np.bincount(gid).astype(np.float64)
g_clk = np.bincount(gid, weights=y[o])
g_first = np.full(len(uk), np.iinfo(np.int64).max)
np.minimum.at(g_first, gid, ts_row[o])
g_last = np.full(len(uk), -1)
np.maximum.at(g_last, gid, ts_row[o])
g_item = uk // 32
# cumulative over days within item, EXCLUSIVE (strictly earlier days)
newi = np.r_[True, g_item[1:] != g_item[:-1]]
iid = np.cumsum(newi) - 1
cimp = np.cumsum(g_imp)
cclk = np.cumsum(g_clk)
start = np.flatnonzero(newi)
base_imp = np.r_[0, cimp][start][iid]
base_clk = np.r_[0, cclk][start][iid]
excl_imp = cimp - g_imp - base_imp
excl_clk = cclk - g_clk - base_clk
# first seen (min over earlier days) and last seen (max over earlier days)
first_seen = np.full(len(uk), np.iinfo(np.int64).max)
last_seen = np.full(len(uk), -1)
run_first = np.minimum.accumulate  # computed per item group via loop over groups would be slow -> use segment trick
# segment-wise cumulative min/max: reset at item starts
f_cum = g_first.copy()
l_cum = g_last.copy()
for arr, fn in [(f_cum, np.minimum), (l_cum, np.maximum)]:
    # prefix within segments using ufunc.accumulate on segments via reduceat-free loop over lengths (vectorized by offsets)
    seg_len = np.diff(np.r_[start, len(uk)])
    pos_in = np.arange(len(uk)) - np.repeat(start, seg_len)
    step = 1
    while step < seg_len.max():
        m = pos_in >= step
        idx = np.flatnonzero(m)
        arr[idx] = fn(arr[idx], arr[idx - step])
        step *= 2
# exclusive: value from previous day-group within item
prev_ok = ~newi
first_seen[prev_ok] = f_cum[np.flatnonzero(prev_ok) - 1]
last_seen[prev_ok] = l_cum[np.flatnonzero(prev_ok) - 1]
print('groups', len(uk), round(time.time() - t0, 1), flush=True)


def pack(imp, clk, first, last, t):
    seen = imp > 0
    X = np.zeros((len(imp), 6), np.float16)
    X[:, 0] = np.log1p(imp)
    X[:, 1] = np.log1p(clk)
    X[:, 2] = (clk + 0.025 * 20) / (imp + 20) * 40
    X[:, 3] = np.where(seen, np.log1p(np.maximum(t - first, 0) / 86400.0), -1)
    X[:, 4] = np.where(seen, np.log1p(np.maximum(t - last, 0) / 86400.0), -1)
    X[:, 5] = seen
    return X


Xtr = np.zeros((N, 6), np.float16)
Xtr[o] = pack(excl_imp[gid], excl_clk[gid], first_seen[gid], last_seen[gid], ts_row[o])
np.save(f'{OUT}/train_istat.npy', Xtr)
del Xtr
print('train done', round(time.time() - t0, 1), flush=True)
# all-train stats for val/test
NI = int(item.max()) + 1
imp_all = np.bincount(item, minlength=NI).astype(np.float64)
clk_all = np.bincount(item, weights=y, minlength=NI)
fst = np.full(NI, np.iinfo(np.int64).max)
np.minimum.at(fst, item, ts_row)
lst = np.full(NI, -1)
np.maximum.at(lst, item, ts_row)
for part in ['val', 'test']:
    d = load(part, ['c_off', 'c_item', 'ts'], mmap=False)
    it = d['c_item'].astype(np.int64)
    t = np.repeat(d['ts'].astype(np.int64), np.diff(d['c_off']))
    ok = it < NI
    itc = np.where(ok, it, 0)
    imp = np.where(ok, imp_all[itc], 0)
    clk = np.where(ok, clk_all[itc], 0)
    np.save(f'{OUT}/{part}_istat.npy', pack(imp, clk, np.where(ok, fst[itc], 0), np.where(ok, lst[itc], 0), t))
    print(part, 'done; seen share', round(float(np.mean(imp > 0)), 3), flush=True)
