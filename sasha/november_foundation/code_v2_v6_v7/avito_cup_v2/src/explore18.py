"""Two kinds of feeds: what is the shown order related to? Per-feed rank correlation of the shown position with item_id,
f1..f5, category; its distribution over train feeds (bimodal = two kinds of feeds). kek, numpy only."""

import sys, numpy as np

D = './tmp/cup2/data'
np.set_printoptions(linewidth=250, precision=3, suppress=True)
NF = int(sys.argv[1]) if len(sys.argv) > 1 else 600000
co = np.load(f'{D}/train/c_off.npy')
n = len(co) - 1
lo = n - NF
a, b = int(co[lo]), int(co[n])
off = co[lo:] - co[lo]
M = np.diff(off)
fe = np.repeat(np.arange(NF), M)
Mc = np.repeat(M, M)
pos = np.load(f'{D}/train/c_pos.npy', mmap_mode='r')[a:b].astype(np.int64)
item = np.load(f'{D}/train/c_item.npy', mmap_mode='r')[a:b].astype(np.int64)
F = np.load(f'{D}/train/c_f.npy', mmap_mode='r')[a:b].astype(np.float64)
cat = np.load(f'{D}/train/c_cat.npy', mmap_mode='r')[a:b].astype(np.int64)
y = np.load(f'{D}/train/c_target.npy', mmap_mode='r')[a:b].astype(np.float64)
ts = np.load(f'{D}/train/ts.npy')[lo:].astype(np.int64)


def rank(v):
    o = np.lexsort((v, fe))
    r = np.empty(len(v), np.float64)
    r[o] = np.arange(len(v)) - np.repeat(off[:-1], M)
    return r


def pcorr(rx, ry):
    mx = (Mc - 1) / 2.0
    num = np.bincount(fe, (rx - mx) * (ry - mx), NF)
    den = M * (M.astype(np.float64) ** 2 - 1) / 12.0
    return num / np.maximum(den, 1e-9)


rk = rank(pos)
ok = M >= 30
print('feeds', NF, 'with M>=30:', int(ok.sum()), '| item_id min/max', item.min(), item.max(), '| pos max', pos.max())
P = [1, 5, 10, 25, 50, 75, 90, 95, 99]
C = {}
for nm, v in [('item_id', item)] + [(f'f{j + 1}', F[:, j]) for j in range(5)] + [('category id', cat)]:
    c = pcorr(rank(v), rk)
    C[nm] = c
    print(
        f'{nm:12s} per-feed rank corr with shown position: pct {P} = {np.percentile(c[ok], P)} | share |corr|>0.5: {np.mean(np.abs(c[ok]) > 0.5):.4f} >0.8: {np.mean(np.abs(c[ok]) > 0.8):.4f}'
    )
# head block: mean f of the first 20 shown minus mean f of the rest
head = rk < 20
for j in (0, 2, 3):
    v = F[:, j]
    mh = np.bincount(fe, v * head, NF) / np.maximum(np.bincount(fe, head, NF), 1)
    mr = np.bincount(fe, v * ~head, NF) / np.maximum(np.bincount(fe, ~head, NF), 1)
    d = (mh - mr)[M >= 60]
    print(f'f{j + 1}: mean of the first 20 shown minus mean of the rest (M>=60): pct {P} = {np.percentile(d, P)}')
# gaps in pos: share of missing positions, first pos
pmin = np.minimum.reduceat(pos, off[:-1])
pmax = np.maximum.reduceat(pos, off[:-1])
dens = M / (pmax - pmin + 1)
print(
    'density of shown positions M/(maxpos-minpos+1): pct',
    P,
    np.percentile(dens, P),
    '| share first pos = 0:',
    np.mean(pmin == 0),
)
# is the feed sorted by something exactly? share of feeds where item_id is monotone in position
np.save(
    './tmp/cup2/train_tail_corr.npy',
    np.stack([C[k] for k in ('item_id', 'f1', 'f2', 'f3', 'f4', 'f5')], 1).astype(np.float32),
)
# two-dimensional view: joint behaviour of the f1 and f4 correlations
c1 = C['f1'][ok]
c4 = C['f4'][ok]
c3 = C['f3'][ok]
H, xe, ye = np.histogram2d(c1, c4, bins=[np.linspace(-1, 1, 11), np.linspace(-1, 1, 11)])
print('2d histogram of per-feed corr(f1, pos) [rows, -1..1] vs corr(f4, pos) [cols], share x1000:')
print(np.round(H / H.sum() * 1000).astype(int))
sc = (-c1 - c3 + c4) / 3
print('score = (-corr f1 - corr f3 + corr f4)/3: pct', P, np.percentile(sc, P))
h, e = np.histogram(sc, bins=np.linspace(-0.6, 0.9, 31))
print('histogram of the score (x1000):', np.round(h / h.sum() * 1000).astype(int))
print('bin edges', np.round(e, 2))
