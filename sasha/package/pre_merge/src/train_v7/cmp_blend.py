# Compare a new blend with a reference blend: paired val NDCG (with the link rule), by day, test agreement.
import numpy as np, sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

new, ref = sys.argv[1], sys.argv[2]
N = './tmp/cup7/nn'
v = load('val', ['c_off', 'c_tgt', 'ts'], mmap=False)
off = v['c_off']
y = v['c_tgt']
L = np.diff(off)
F = len(L)
fi = np.repeat(np.arange(F), L)
lk = np.load('./tmp/cup7/feat/val_link.npy')[:, 0] > 0


def zf(x, fi_, F_, L_):
    x = x.astype(np.float64)
    mu = np.bincount(fi_, weights=x, minlength=F_) / L_
    sd = np.sqrt(np.maximum(np.bincount(fi_, weights=x * x, minlength=F_) / L_ - mu**2, 1e-12))
    return (x - mu[fi_]) / sd[fi_]


a = np.load(f'{N}/{new}/val.npy')
b = np.load(f'{N}/{ref}/val.npy')
pa_ = ndcg_feeds(zf(a, fi, F, L) + 10.0 * lk, y, off, return_per_feed=True)
pb = ndcg_feeds(zf(b, fi, F, L) + 10.0 * lk, y, off, return_per_feed=True)
day = (v['ts'].astype(np.int64) + 3 * 3600) // 86400
d1 = day == day.min()
o = np.argsort(v['ts'], kind='stable')
late = np.zeros(F, bool)
late[o[F // 2 :]] = True
print(
    f'{new}: val raw {ndcg_feeds(a, y, off):.5f}, with link {pa_.mean():.5f} (day 1 {pa_[d1].mean():.5f}, day 2 {pa_[~d1].mean():.5f}; se {pa_.std() / np.sqrt(F):.5f})'
)
print(
    f'{new} - {ref}: {np.mean(pa_ - pb):+.5f} +- {np.std(pa_ - pb) / np.sqrt(F):.5f}; day 1 {np.mean((pa_ - pb)[d1]):+.5f}, day 2 {np.mean((pa_ - pb)[~d1]):+.5f}; late half of each... all-late {np.mean((pa_ - pb)[late]):+.5f}'
)
t = load('test', ['c_off', 'ts'], mmap=False)
to = t['c_off']
TL = np.diff(to)
TF = len(TL)
tfi = np.repeat(np.arange(TF), TL)
tl = np.load('./tmp/cup7/feat/test_link.npy')[:, 0] > 0
ta = zf(np.load(f'{N}/{new}/test.npy'), tfi, TF, TL) + 10.0 * tl
tb = zf(np.load(f'{N}/{ref}/test.npy'), tfi, TF, TL) + 10.0 * tl
oa = np.lexsort((-ta, tfi))[to[:-1]]
ob = np.lexsort((-tb, tfi))[to[:-1]]
order = np.argsort(t['ts'], kind='stable')
pub = np.zeros(TF, bool)
pub[order[: int(0.3 * TF)]] = True
print(
    f'test: correlation of in-feed z-scores {np.corrcoef(ta[~tl], tb[~tl])[0, 1]:.4f}; top-1 differs in {float((oa != ob)[pub].mean()):.4f} of the first 30% of feeds, {float((oa != ob)[~pub].mean()):.4f} of the rest'
)
