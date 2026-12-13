import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import l5_incr as L5
from lib import load, rank_in_group
from l19_helpers import logit_t

V, y, code = L5.V, L5.y, L5.code
T = load('test')
offT = len(V['M'])
f2 = np.r_[V['f'][:, 1], T['f'][:, 1]]
g = np.r_[code, T['code'] + offT]
it = np.r_[V['item'], T['item']].astype(np.int64)
vals, cnts = np.unique(f2, return_counts=True)
print(
    'f2 distinct',
    len(vals),
    'top values',
    [(float(v), int(c)) for v, c in sorted(zip(vals, cnts), key=lambda t: -t[1])[:8]],
)

df = pl.DataFrame({'g': g, 'f2': f2, 'it': it})
pf = df.group_by('g').agg(pl.col('f2').n_unique().alias('nu'), pl.len().alias('M'), pl.col('f2').min().alias('mn'))
print(
    'distinct f2 per feed / M: median',
    float((pf['nu'] / pf['M']).median()),
    ' share of feeds whose min f2 is the global min:',
    float((pf['mn'] == vals[0]).mean()),
)

EDGE = [0.0, 0.015625, 0.984375]
grp = df.with_columns(pl.len().over(['g', 'f2']).alias('gs')).filter(
    (pl.col('gs') > 1) & (pl.col('gs') <= 200) & ~pl.col('f2').is_in(EDGE)
)
ui, inv = np.unique(it, return_inverse=True)
df = df.with_columns(pl.Series('u', inv))
grp = df.join(grp.select('g', 'f2').unique(), on=['g', 'f2']).sort(['g', 'f2'])
uu = grp['u'].to_numpy()
key = grp['g'].to_numpy() * 10_000_000 + np.round(grp['f2'].to_numpy() * 1e6).astype(np.int64)
same = key[1:] == key[:-1]
A = coo_matrix((np.ones(same.sum()), (uu[:-1][same], uu[1:][same])), shape=(len(ui), len(ui)))
ncomp, lab = connected_components(A, directed=False)
loc = lab
sizes = np.bincount(lab)
print(
    f'location components {ncomp}, items {len(ui)}, largest {sizes.max()}, items in comps >1: {np.mean(sizes[lab] > 1):.3f}'
)

dl = pl.DataFrame({'g': g, 'f2': f2, 'loc': loc[inv]})
pur = dl.group_by(['g', 'loc']).agg(pl.col('f2').n_unique().alias('nu'), pl.len().alias('n')).filter(pl.col('n') > 1)
print('purity: share of (feed, location) groups with a single f2 value', float((pur['nu'] == 1).mean()))

locmap = pl.DataFrame({'it': ui, 'loc': loc, 'sz': sizes[loc]}).filter(pl.col('sz') > 1)
hpos = np.arange(len(V['h_item'])) - np.repeat(V['hoff'][:-1], V['H'])
Hd = pl.DataFrame({'gg': V['hcode'], 'it': V['h_item'].astype(np.int64), 'pos': hpos}).join(
    locmap.select('it', 'loc'), on='it'
)
print('val history events with a location:', Hd.height / len(V['h_item']))
hl = Hd.group_by(['gg', 'loc']).agg(pl.len().alias('c'), pl.col('pos').min().alias('pmin'))
tot = hl.group_by('gg').agg(pl.col('c').sum().alias('t'), pl.col('c').max().alias('cmax'))
hl = hl.join(tot, on='gg').with_columns(
    (pl.col('c') / pl.col('t')).alias('s'), (pl.col('c') == pl.col('cmax')).alias('modal')
)
cand = pl.DataFrame({'r': np.arange(len(y)), 'gg': code, 'it': V['item'].astype(np.int64)}).join(
    locmap.select('it', 'loc'), on='it', how='left'
)
cand = cand.join(hl.select('gg', 'loc', 's', 'modal', 'pmin'), on=['gg', 'loc'], how='left').sort('r')
s = np.nan_to_num(cand['s'].to_numpy().astype(float))
modal = cand['modal'].fill_null(False).to_numpy()
hasloc = cand['loc'].is_not_null().to_numpy()
userloc = np.isin(code, tot['gg'].to_numpy())
pmin = cand['pmin'].fill_null(999).to_numpy()
print(
    f'cand with location {hasloc.mean():.3f}; feeds with located history {np.mean(np.isin(np.arange(len(V["M"])), tot["gg"].to_numpy())):.3f}'
)
for nm, m in (
    ('cand loc in history (any)', hasloc & userloc & (s > 0)),
    ('cand loc modal', hasloc & userloc & modal),
    ('cand loc NOT in located history', hasloc & userloc & (s == 0)),
    ('no info', ~(hasloc & userloc)),
):
    print(f'   {nm}: rows {m.sum()} CTR {y[m].mean():.4f}')
f2v = V['f'][:, 1].astype(float)
f2r = rank_in_group(code, f2v) / np.maximum(V['M'][code] - 1, 1)
for q in ((0, 0.1), (0.1, 0.3), (0.3, 0.7), (0.7, 1.01)):
    m = (f2r >= q[0]) & (f2r < q[1])
    print(f'   f2 rank in feed {q}: CTR {y[m].mean():.4f}')
feats = {
    'loc share in history': s,
    'loc is modal history loc': modal.astype(float),
    'loc seen in newest-20 hist': ((pmin < 20) & (s > 0)).astype(float),
    'f2 rank in feed': f2r,
    'f2 == feed min': (
        f2v == pl.DataFrame({'g': code, 'x': f2v}).with_columns(pl.col('x').min().over('g'))['x'].to_numpy()
    ).astype(float),
}
L5.W = (-0.1, -0.05, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.05, 0.1)
for k, x in feats.items():
    t, c = logit_t(L5.base['k7'], y, L5.zfeed(x))
    print(f'{k:>28s} residual t {t:+6.2f}', flush=True)
    if abs(t) > 3:
        L5.honest(k, L5.zfeed(x))
