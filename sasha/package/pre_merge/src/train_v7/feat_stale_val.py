# Item statistics for VAL rows from a truncated train base (days <= MAXD), to simulate the staleness of test (gap from the end of the
# base to the feed: val 3-5 days, public 7-8, private 8-10).  Writes istat (6 cols), hstat (3 cols), hstat2 (8 cols) for val into
# ./tmp/cup7/stale_d<MAXD>/{istat,hstat,hstat2}/val_*.npy.  hstat/hstat2 are rebuilt from the user x item incidence of cf_build2/4
# (pair first day; anonymous feeds count as users) - an approximation, so MAXD=14 gives the "fresh" reference built the same way.
# Usage: python feat_stale_val.py <MAXD>
import numpy as np, sys, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

MAXD = int(sys.argv[1])
OUT = f'./tmp/cup7/stale_d{MAXD}'
t0 = time.time()
for s in ['istat', 'hstat', 'hstat2']:
    os.makedirs(f'{OUT}/{s}', exist_ok=True)
v = load('val', ['c_item', 'c_off', 'ts'], mmap=False)
vi = v['c_item'].astype(np.int64)
tv = np.repeat(v['ts'].astype(np.int64), np.diff(v['c_off']))
# ---- istat from train rows of days <= MAXD
tr = load('train', ['c_off', 'c_item', 'c_tgt', 'ts'])
off = np.asarray(tr['c_off'])
L = np.diff(off)
ts = np.asarray(tr['ts']).astype(np.int64)
day = (ts + 3 * 3600) // 86400
day -= day.min()
fm = day <= MAXD
hi = int(off[np.flatnonzero(fm)[-1] + 1])  # feeds are time-sorted -> a prefix of rows
item = np.asarray(tr['c_item'][:hi]).astype(np.int64)
y = np.asarray(tr['c_tgt'][:hi]).astype(np.float64)
tsr = np.repeat(ts[fm], L[fm])
NI = int(max(item.max(), vi.max())) + 1
imp = np.bincount(item, minlength=NI).astype(np.float64)
clk = np.bincount(item, weights=y, minlength=NI)
fst = np.full(NI, np.iinfo(np.int64).max)
np.minimum.at(fst, item, tsr)
lst = np.full(NI, -1)
np.maximum.at(lst, item, tsr)
i_, c_, f_, l_ = imp[vi], clk[vi], fst[vi], lst[vi]
seen = i_ > 0
X = np.zeros((len(vi), 6), np.float16)
X[:, 0] = np.log1p(i_)
X[:, 1] = np.log1p(c_)
X[:, 2] = (c_ + 0.025 * 20) / (i_ + 20) * 40
X[:, 3] = np.where(seen, np.log1p(np.maximum(tv - f_, 0) / 86400.0), -1)
X[:, 4] = np.where(seen, np.log1p(np.maximum(tv - l_, 0) / 86400.0), -1)
X[:, 5] = seen
np.save(f'{OUT}/istat/val_istat.npy', X)
print('istat: seen share', round(float(seen.mean()), 4), round(time.time() - t0, 1), flush=True)
# ---- hstat / hstat2 from the incidence (pairs with first day <= MAXD)
C = './tmp/cup7/cf'
items = np.load(f'{C}/items.npy')
idx = np.load(f'{C}/X_idx.npy')
xday = np.load(f'{C}/X_day.npy')
msk = np.load(f'{C}/X_mask.npy')
ok = xday <= MAXD
NIc = len(items)


def cnt(bits):
    m = ok & ((msk & bits) > 0)
    return np.bincount(idx[m], minlength=NIc).astype(np.float64)


ALL = (1 << 11) - 1
p = np.clip(np.searchsorted(items, vi), 0, NIc - 1)
hit = items[p] == vi


def look(c):
    return np.where(hit, c[p], 0.0)


a_all = look(cnt(ALL))
a_nv = look(cnt(ALL & ~0b111))
np.save(
    f'{OUT}/hstat/val_hstat.npy',
    np.stack([np.log1p(a_all), np.log1p(a_nv), (a_all > 0).astype(np.float64)], 1).astype(np.float16),
)
groups = [ALL, 1 << 0, 1 << 1, 1 << 2, 1 << 3, 1 << 4, ALL & ~0b11111]
H2 = np.zeros((len(vi), 8), np.float16)
for g, bits in enumerate(groups):
    H2[:, g] = np.log1p(look(cnt(bits)))
H2[:, 7] = H2[:, 0] > 0
np.save(f'{OUT}/hstat2/val_hstat.npy', H2)
print(f'hstat: seen share {(a_all > 0).mean():.4f}; done', round(time.time() - t0, 1), flush=True)
