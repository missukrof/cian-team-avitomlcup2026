# Blend of the new family (nets with similarity projections) with a previous blend: z-scores per feed, new nets averaged, grid over the weight of the new family.
# Prints every new net alone, their mean, the old blend and the grid (val NDCG raw / with the link rule, difference to the old blend with its standard error over feeds);
# saves val/test of the chosen weight (argument W, or the best of the grid when W = auto) to ./tmp/cup7/nn/<name>/.
# Usage: python blend_new.py <name> <W|auto> <old_blend_dir> <new_dir1>[:<suffix>] <new_dir2>[:<suffix>] ...     (suffix "" or "_ema")
import numpy as np, sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

name, W, old = sys.argv[1], sys.argv[2], sys.argv[3]
news = [(a.split(':') + [''])[:2] for a in sys.argv[4:]]
R = {}
for part in ('val', 'test'):
    d = load(part, ['c_off'] + (['c_tgt'] if part == 'val' else []), mmap=False)
    off = d['c_off']
    L = np.diff(off)
    F = len(L)
    fi = feed_index(off)

    def zf(x, fi=fi, L=L, F=F):
        x = x.astype(np.float64)
        mu = np.bincount(fi, weights=x, minlength=F) / L
        sd = np.sqrt(np.maximum(np.bincount(fi, weights=x * x, minlength=F) / L - mu**2, 1e-12))
        return (x - mu[fi]) / sd[fi]

    zo = zf(np.load(f'{old}/{part}.npy'))
    zn = [zf(np.load(f'{p}/{part}{sfx}.npy')) for p, sfx in news]
    R[part] = dict(zo=zo, zn=zn, znm=zf(sum(zn) / len(zn)), off=off, zf=zf, y=d.get('c_tgt'))
v = R['val']
y = v['y']
off = v['off']
lk = np.load('./tmp/cup7/feat/val_link.npy')[:, 0] > 0
F = len(off) - 1
pf = lambda s: ndcg_feeds(v['zf'](s) + 10.0 * lk, y, off, return_per_feed=True)
base = pf(v['zo'])
for (p, sfx), z in zip(news, v['zn']):
    print(
        f'  {os.path.basename(p) + sfx:16s} raw {ndcg_feeds(z, y, off):.5f}  with link {np.nanmean(pf(z)):.5f}  corr with the old blend {np.corrcoef(z, v["zo"])[0, 1]:.4f}'
    )
print(f'  mean of the new   raw {ndcg_feeds(v["znm"], y, off):.5f}  with link {np.nanmean(pf(v["znm"])):.5f}')
print(f'  old blend         raw {ndcg_feeds(v["zo"], y, off):.5f}  with link {np.nanmean(base):.5f}')
best = (None, -1)
for w in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0):
    per = pf(v['zo'] + w * v['znm'])
    dlt = per - base
    m = np.nanmean(per)
    print(
        f'  old + {w:4.2f} * new: with link {m:.5f}  ({np.nanmean(dlt):+.5f} ± {np.nanstd(dlt) / np.sqrt(np.isfinite(dlt).sum()):.5f})'
    )
    if m > best[1]:
        best = (w, m)
w = best[0] if W == 'auto' else float(W)
out = f'./tmp/cup7/nn/{name}'
os.makedirs(out, exist_ok=True)
for part in ('val', 'test'):
    r = R[part]
    np.save(f'{out}/{part}.npy', (r['zo'] + w * r['znm']).astype(np.float32))
s = np.load(f'{out}/val.npy').astype(np.float64)
print(
    f'saved {out}: weight of the new family {w}; val raw {ndcg_feeds(s, y, off):.5f}, with link {np.nanmean(pf(s)):.5f}'
)
