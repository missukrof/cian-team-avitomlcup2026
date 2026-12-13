import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl

from lib import load, report

V = load('val')
T = load('test')
z = np.load(os.path.join(os.environ.get('LEAK_CACHE', 'cache'), 'f4_age_map.npz'))
knots, g = z['knots'], z['g']


def age_of(f4):
    j = np.clip(np.searchsorted(knots, f4) - 1, 0, len(knots) - 2)
    t = np.clip((f4 - knots[j]) / (knots[j + 1] - knots[j]), 0, 1)
    return g[j] * (1 - t) + g[j + 1] * t


offT = len(V['M'])
cr = np.r_[np.repeat(V['ts'], V['M']), np.repeat(T['ts'], T['M'])] - age_of(
    np.r_[V['f'][:, 3], T['f'][:, 3]].astype(np.float64)
)
known = (
    pl.DataFrame({'it': np.r_[V['item'], T['item']].astype(np.int64), 'cr': cr}).group_by('it').agg(pl.col('cr').max())
)
ki, kc = known['it'].to_numpy(), known['cr'].to_numpy()
o = np.argsort(ki)
ki, kc = ki[o], kc[o]

D = V
nf = len(D['M'])
p = np.clip(np.searchsorted(ki, D['h_item']), 0, len(ki) - 1)
hcr = np.where(ki[p] == D['h_item'], kc[p], np.nan)
hts = D['ts'][D['hcode']].astype(np.float64)
since = hts - hcr
print('negative bounds share (event before creation!)', np.nanmean(since < -600))
hpos = np.arange(len(D['h_item'])) - np.repeat(D['hoff'][:-1], D['H'])
df = pl.DataFrame({'f': D['hcode'], 's': since, 'pos': hpos}).filter(pl.col('s').is_not_nan() & (pl.col('s') > -600))
ub = df.group_by('f').agg(pl.col('s').min().alias('ub'), pl.col('pos').sort_by('s').first().alias('upos'))
UB = np.full(nf, np.inf)
UP = np.full(nf, -1)
UB[ub['f'].to_numpy()] = ub['ub'].to_numpy()
UP[ub['f'].to_numpy()] = ub['upos'].to_numpy()
tiers = [(-1e9, 3600), (3600, 6 * 3600), (6 * 3600, 86400), (86400, 3 * 86400), (3 * 86400, 1e12), (np.inf, np.inf)]
names = ['<1h', '1-6h', '6-24h', '1-3d', '>3d', 'unknown']
tier = np.full(nf, 5)
for k, (lo, hi) in enumerate(tiers[:5]):
    tier[(UB >= lo) & (UB < hi)] = k
print('feed share per tier', {names[k]: round(float(np.mean(tier == k)), 3) for k in range(6)})
print(
    'median position of the bounding event per tier',
    {names[k]: float(np.median(UP[tier == k])) if (tier == k).any() else None for k in range(5)},
)


y = D['tgt'].astype(np.int64)
code = D['code']
E = np.memmap('/ephemeral/avito_v3/competition/val/item_embeddings/data.memmap', dtype=np.int8, mode='r').reshape(
    -1, 128
)
first_h = D['hoff'][:-1]
hasH = D['H'] > 0
newest_cat = np.where(hasH, D['h_cat'][np.minimum(first_h, len(D['h_cat']) - 1)], -1)
catm = (D['cat'] == newest_cat[code]).astype(float)
ce = E[np.maximum(D['eidx'], 0)].astype(np.float32)
he_idx = D['h_eidx'][np.minimum(first_h, len(D['h_eidx']) - 1)]
he = E[np.maximum(he_idx, 0)].astype(np.float32)
cos0 = (ce * he[code]).sum(1) / (256.0 * 256.0)
cos0[(D['eidx'] < 0) | (he_idx[code] < 0) | ~hasH[code]] = 0
trow = tier[code]
for k in range(6):
    m = trow == k
    if m.sum() < 1000:
        continue
    fm = np.isin(np.arange(nf), np.unique(code[m]))
    lift = y[m & (catm > 0)].mean() / max(y[m & (catm == 0)].mean(), 1e-9)
    print(f'tier {names[k]:>8s}: feeds {fm.sum():5d} CTR {y[m].mean():.4f}  cat==newest lift {lift:.2f}')
    sub = np.isin(code, np.flatnonzero(tier == k))
    cc = np.unique(code[sub], return_inverse=True)[1]
    report(f'  cos(newest) in tier {names[k]}', cc, y[sub], cos0[sub])
np.savez(
    os.path.join(os.environ.get('LEAK_CACHE', 'cache'), 'l7_val_session.npz'),
    UB=UB,
    UP=UP,
    tier=tier,
    cos0=cos0,
    catm=catm,
)
