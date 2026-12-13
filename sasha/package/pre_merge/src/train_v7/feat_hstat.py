# Item popularity in user histories as NN input (float16, 3 cols):
#   [log1p(#distinct users with the item in history), log1p(#distinct users with a NON-view event on it), seen flag]
#   train rows: only users whose first history occurrence of the item is on a STRICTLY EARLIER MSK day than the feed;
#   val/test rows: all train histories.  Anonymous users (uid 0) are skipped.
# Output ./tmp/cup7/hstat/{train,val,test}_hstat.npy
import numpy as np, sys, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = os.environ.get('CUP7_HS', './data/cup7/hstat')
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
tr = load('train', ['h_off', 'h_item', 'h_et', 'user_id', 'ts', 'c_off', 'c_item'])
hoff = np.asarray(tr['h_off'])
H = np.diff(hoff)
uid = np.asarray(tr['user_id']).astype(np.int64)
ts = np.asarray(tr['ts']).astype(np.int64)
fday = (ts + 3 * 3600) // 86400
fday -= fday.min()
ND = int(fday.max()) + 1


def first_days(mask_fn):
    """returns (item, first_day) for distinct (user, item) pairs among events selected by mask_fn(chunk slice)"""
    items_l, days_l = [], []
    F = len(H)
    step = 400_000
    keys_all = []
    for a in range(0, F, step):
        b = min(a + step, F)
        ea, eb = hoff[a], hoff[b]
        it = np.asarray(tr['h_item'][ea:eb]).astype(np.int64)
        u = np.repeat(uid[a:b], H[a:b])
        d = np.repeat(fday[a:b], H[a:b])
        m = (u > 0) & mask_fn(ea, eb)
        k = (u[m] << 27) | it[m]
        # within-chunk dedup keeping the earliest day (events are in non-decreasing feed time)
        ku, idx = np.unique(k, return_index=True)
        keys_all.append((ku, d[m][idx]))
    k = np.concatenate([x[0] for x in keys_all])
    d = np.concatenate([x[1] for x in keys_all])
    o = np.argsort(k, kind='stable')  # chunks are in time order -> first occurrence = earliest day
    k = k[o]
    d = d[o]
    first = np.r_[True, k[1:] != k[:-1]]
    return (k[first] & ((1 << 27) - 1)), d[first]


it_all, d_all = first_days(lambda ea, eb: np.ones(eb - ea, bool))
print('distinct (user,item) pairs', len(it_all), round(time.time() - t0, 1), flush=True)
it_nv, d_nv = first_days(lambda ea, eb: np.asarray(tr['h_et'][ea:eb]) != 1)
print('distinct non-view pairs', len(it_nv), round(time.time() - t0, 1), flush=True)
NI = int(max(it_all.max(), np.asarray(tr['c_item']).max())) + 2
for p in ['val', 'test']:
    NI = max(NI, int(np.load(f'{DATA}/{p}/c_item.npy', mmap_mode='r').max()) + 2)


def per_day_cum(it, d):
    # cnt[item, day] cumulative exclusive -> stored sparse: sort by (item, day)
    key = it * 32 + d
    uk, c = np.unique(key, return_counts=True)
    ui = uk // 32
    ud = uk % 32
    cs = np.cumsum(c)
    start = np.r_[True, ui[1:] != ui[:-1]]
    base = np.r_[0, cs][np.flatnonzero(start)][np.cumsum(start) - 1]
    cum_incl = cs - base  # inclusive cumulative count within item up to that day
    return uk, cum_incl


uk_a, cum_a = per_day_cum(it_all, d_all)
uk_n, cum_n = per_day_cum(it_nv, d_nv)
tot_a = np.bincount(it_all, minlength=NI).astype(np.float64)
tot_n = np.bincount(it_nv, minlength=NI).astype(np.float64)


def lookup_excl(uk, cum, items, days):
    # count of pairs with first_day < day  => inclusive cumulative at the last key <= item*32 + (day-1)
    q = items * 32 + (days - 1)
    pos = np.searchsorted(uk, q, 'right') - 1
    ok = (pos >= 0) & ((uk[np.maximum(pos, 0)] // 32) == items) & (days > 0)
    return np.where(ok, cum[np.maximum(pos, 0)], 0).astype(np.float64)


# train rows
coff = np.asarray(tr['c_off'])
L = np.diff(coff)
N = int(coff[-1])
X = np.zeros((N, 3), np.float16)
CH = 20_000_000
citem = tr['c_item']
drow = np.repeat(fday, L)
for s in range(0, N, CH):
    e = min(s + CH, N)
    it = np.asarray(citem[s:e]).astype(np.int64)
    dd = drow[s:e]
    a = lookup_excl(uk_a, cum_a, it, dd)
    n = lookup_excl(uk_n, cum_n, it, dd)
    X[s:e, 0] = np.log1p(a)
    X[s:e, 1] = np.log1p(n)
    X[s:e, 2] = a > 0
np.save(f'{OUT}/train_hstat.npy', X)
print('train done', round(time.time() - t0, 1), 'seen share', round(float((X[:, 2] > 0).mean()), 3), flush=True)
for p in ['val', 'test']:
    it = np.load(f'{DATA}/{p}/c_item.npy').astype(np.int64)
    a = tot_a[it]
    n = tot_n[it]
    Xp = np.stack([np.log1p(a), np.log1p(n), (a > 0).astype(np.float64)], 1).astype(np.float16)
    np.save(f'{OUT}/{p}_hstat.npy', Xp)
    print(p, 'seen share', round(float((a > 0).mean()), 3), flush=True)
os.system(f'cd {OUT} && md5sum train_hstat.npy val_hstat.npy test_hstat.npy > MD5.txt')
print('done', round(time.time() - t0, 1))
