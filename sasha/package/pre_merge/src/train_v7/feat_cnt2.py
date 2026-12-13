# Item counters by USER HALVES (float16, 6 cols, all log1p):
#   0 times the item was a candidate in train feeds    1 times it was clicked there
#   2 occurrences in user histories (one history per user: that of the user's last train feed)    3 of them type-1 events (views)    4 types 2-4    5 types >= 5
# Train users are split by a hash of user_id into halves 0 and 1; each half gives its own tables over the WHOLE train period.
#   train row of a user from half h  -> counters from the tables of the other half (no own events, no own clicks);
#   val / test rows                  -> two sets, from half 0 and from half 1 (the net is scored with each and the scores are averaged).
# Why: the stored istat / hstat blocks are causal by day for train (sparse on the early days, 1-day lag) but use the whole train for val / test (dense, 3-10 days lag) -
# the input distribution shifts exactly on the items known from train.  With halves the density and the period are the same for train and for val / test.
# Output: ./tmp/cup7/cnt2/{train_cnt2,val_cnt2a,val_cnt2b,test_cnt2a,test_cnt2b}.npy     Usage: python feat_cnt2.py
import numpy as np, sys, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = './tmp/cup7/cnt2'
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
tr = load('train', ['c_off', 'c_item', 'c_tgt', 'user_id', 'ts', 'h_off', 'h_item', 'h_et'])
coff = np.asarray(tr['c_off'])
L = np.diff(coff)
F = len(L)
uid = np.asarray(tr['user_id']).astype(np.int64)
ts = np.asarray(tr['ts']).astype(np.int64)
ukey = np.where(uid > 0, uid, -(np.arange(F, dtype=np.int64) + 1))  # an anonymous feed is its own user
half = (((ukey.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)) & np.uint64(1)).astype(np.int8)
item = np.asarray(tr['c_item']).astype(np.int64)
tgt = np.asarray(tr['c_tgt']).astype(np.float64)
VT = {p: load(p, ['c_item'], mmap=False)['c_item'].astype(np.int64) for p in ('val', 'test')}
hitem_all = tr['h_item']
NI = int(max(item.max(), VT['val'].max(), VT['test'].max(), int(np.asarray(hitem_all).max()))) + 1
print(
    'feeds',
    F,
    'rows',
    len(item),
    'item id space',
    NI,
    'share of feeds in half 1',
    round(float(half.mean()), 4),
    round(time.time() - t0, 1),
    flush=True,
)
rowhalf = np.repeat(half, L)
order = np.lexsort((ts, ukey))
uo = ukey[order]
last = order[np.r_[uo[1:] != uo[:-1], True]]  # the last train feed of every user
hoff = np.asarray(tr['h_off']).astype(np.int64)
het_all = tr['h_et']
T = []
for h in (0, 1):
    m = rowhalf == h
    cand = np.bincount(item[m], minlength=NI)
    clk = np.bincount(item[m], weights=tgt[m], minlength=NI)
    feeds = np.sort(last[half[last] == h])
    lens = hoff[feeds + 1] - hoff[feeds]
    idx = np.repeat(hoff[feeds] - np.r_[0, np.cumsum(lens)[:-1]], lens) + np.arange(int(lens.sum()), dtype=np.int64)
    it = np.asarray(hitem_all)[idx].astype(np.int64)
    et = np.asarray(het_all)[idx]
    cols = [
        cand,
        clk,
        np.bincount(it, minlength=NI),
        np.bincount(it[et == 1], minlength=NI),
        np.bincount(it[(et >= 2) & (et <= 4)], minlength=NI),
        np.bincount(it[et >= 5], minlength=NI),
    ]
    T.append(np.log1p(np.stack(cols, 1).astype(np.float32)).astype(np.float16))
    del cand, clk, it, et, idx, cols
    print(
        f'half {h}: users {len(feeds)}, history events {int(lens.sum())}, items with any counter {int((T[-1].max(1) > 0).sum())}',
        round(time.time() - t0, 1),
        flush=True,
    )
out = np.lib.format.open_memmap(f'{OUT}/train_cnt2.npy', mode='w+', dtype=np.float16, shape=(len(item), 6))
for s in range(0, len(item), 20_000_000):
    e = min(s + 20_000_000, len(item))
    it = item[s:e]
    rh = rowhalf[s:e]
    blk = np.empty((e - s, 6), np.float16)
    for h in (0, 1):
        blk[rh == h] = T[1 - h][it[rh == h]]
    out[s:e] = blk
out.flush()
print(
    'train done',
    round(time.time() - t0, 1),
    '| share of rows with a candidate counter > 0:',
    round(float((np.asarray(out[::50, 0]) > 0).mean()), 3),
    'history counter > 0:',
    round(float((np.asarray(out[::50, 2]) > 0).mean()), 3),
    flush=True,
)
for p in ('val', 'test'):
    for h, nm in ((0, 'a'), (1, 'b')):
        X = T[h][VT[p]]
        np.save(f'{OUT}/{p}_cnt2{nm}.npy', X)
    print(
        f'{p}: share of rows with a candidate counter > 0: set a {float((T[0][VT[p]][:, 0] > 0).mean()):.3f}, set b {float((T[1][VT[p]][:, 0] > 0).mean()):.3f}; history counter > 0: {float((T[0][VT[p]][:, 2] > 0).mean()):.3f}',
        flush=True,
    )
q = lambda a: np.quantile(a[::97].astype(np.float32), [0.5, 0.9, 0.99]).round(2).tolist()
tx = np.asarray(out[::50])
print(
    'log1p candidate counter quantiles 50/90/99: train',
    q(tx[:, 0]),
    'val a',
    q(np.load(f'{OUT}/val_cnt2a.npy')[:, 0]),
    'test a',
    q(np.load(f'{OUT}/test_cnt2a.npy')[:, 0]),
)
os.system(f'cd {OUT} && md5sum *.npy > MD5.txt && cat MD5.txt')
print('done', round(time.time() - t0, 1))
