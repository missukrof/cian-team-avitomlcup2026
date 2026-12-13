import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl

import l5_incr as L5
from lib import load

V, y, code = L5.V, L5.y, L5.code
T = load('test')
nV = len(y)
nf = len(V['M'])


for nm, D, n_rows in (('val', V, 2516711), ('test', T, 4710948)):
    ref = np.unique(np.r_[D['eidx'], D['h_eidx']])
    ref = ref[ref >= 0]
    print(f'{nm} table rows {n_rows}, referenced {len(ref)} ({len(ref) / n_rows:.4f}); max ref {ref.max()}')

    t_c = np.repeat(D['ts'], D['M'])
    t_h = D['ts'][D['hcode']]
    df = (
        pl.DataFrame({'e': np.r_[D['eidx'], D['h_eidx']], 't': np.r_[t_c, t_h].astype(np.int64)})
        .filter(pl.col('e') >= 0)
        .group_by('e')
        .agg(pl.col('t').min())
    )
    from scipy.stats import spearmanr

    s = df.sample(200000, seed=0)
    print(f'   spearman(eidx, first ts) {spearmanr(s["e"], s["t"])[0]:+.4f}')
    item_of = (
        pl.DataFrame({'e': np.r_[D['eidx'], D['h_eidx']], 'it': np.r_[D['item'], D['h_item']]})
        .filter(pl.col('e') >= 0)
        .unique('e')
        .sample(200000, seed=1)
    )
    print(f'   spearman(eidx, item_id) {spearmanr(item_of["e"], item_of["it"])[0]:+.4f}')


print('type distribution', dict(zip(*np.unique(V['h_type'], return_counts=True))))
ts_ = pl.DataFrame({'t': V['h_type'], 's': V['h_src']}).group_by(['t', 's']).len().sort('len', descending=True).head(25)
print(ts_)

hpos = np.arange(len(V['h_item'])) - np.repeat(V['hoff'][:-1], V['H'])
Hd = pl.DataFrame(
    {'g': V['hcode'], 'cat': V['h_cat'], 'ty': V['h_type'], 'src': V['h_src'], 'pos': hpos, 'miss': V['h_eidx'] < 0}
)

last = (
    Hd.sort('pos')
    .group_by(['g', 'cat'])
    .agg(
        pl.col('ty').first().alias('lty'),
        pl.col('src').first().alias('lsrc'),
        pl.col('pos').first().alias('lpos'),
        pl.len().alias('ncat'),
        pl.col('miss').sum().alias('nmiss'),
        (pl.col('ty') != 1).sum().alias('nnon1'),
    )
)
Cd = pl.DataFrame({'r': np.arange(nV), 'g': code, 'cat': V['cat']}).join(last, on=['g', 'cat'], how='left').sort('r')
lty = Cd['lty'].fill_null(0).to_numpy()
lpos = Cd['lpos'].fill_null(999).to_numpy()
ncat = Cd['ncat'].fill_null(0).to_numpy()
nmiss = Cd['nmiss'].fill_null(0).to_numpy()
lsrc = Cd['lsrc'].fill_null(-1).to_numpy()
nnon1 = Cd['nnon1'].fill_null(0).to_numpy()
print('CTR by type of the most recent same-category event (rows, CTR):')
for t in range(0, 11):
    m = lty == t
    if m.sum() > 2000:
        m2 = m & (lpos < 10)
        print(
            f'  type {t}: rows {m.sum()} CTR {y[m].mean():.4f} | recent(pos<10) rows {m2.sum()} CTR {y[m2].mean():.4f}'
        )
print('CTR by source of the most recent same-category event (top):')
for s_ in np.unique(lsrc):
    m = lsrc == s_
    if m.sum() > 5000:
        print(f'  src {s_}: rows {m.sum()} CTR {y[m].mean():.4f}')
for lo, hi in ((0, 1), (1, 2), (2, 5), (5, 1000)):
    m = (ncat > 0) & (nmiss >= lo) & (nmiss < hi)
    print(f'  removed items in same category {lo}-{hi}: rows {m.sum()} CTR {y[m].mean():.4f}')


E = np.memmap('/ephemeral/avito_v3/competition/val/item_embeddings/data.memmap', dtype=np.int8, mode='r').reshape(
    -1, 128
)
dup_ty = np.zeros(nV, np.int8)
maxcos = np.zeros(nV, np.float32)
dup_pos = np.full(nV, 999)
for i in range(nf):
    a, b = V['coff'][i], V['coff'][i + 1]
    ha, hb = V['hoff'][i], V['hoff'][i + 1]
    if hb == ha:
        continue
    ce = E[np.maximum(V['eidx'][a:b], 0)].astype(np.float32) / 256
    he_i = V['h_eidx'][ha:hb]
    he = E[np.maximum(he_i, 0)].astype(np.float32) / 256
    S = ce @ he.T
    S[:, he_i < 0] = -1
    j = S.argmax(1)
    mc = S[np.arange(b - a), j]
    maxcos[a:b] = mc

    hit = S >= 0.97
    any_ = hit.any(1)
    jj = hit.argmax(1)
    dup_ty[a:b] = np.where(any_, V['h_type'][ha:hb][jj], 0)
    dup_pos[a:b] = np.where(any_, jj, 999)
print(
    'near-identical copy of a history item (cos>=.97):',
    np.mean(dup_ty > 0),
    'CTR',
    y[dup_ty > 0].mean(),
    'vs',
    y[dup_ty == 0].mean(),
)
for t in range(1, 11):
    m = dup_ty == t
    if m.sum() > 300:
        print(f'  copy of type-{t} event: rows {m.sum()} CTR {y[m].mean():.4f}')
for lo, hi in ((0, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 0.97), (0.97, 0.99), (0.99, 1.01)):
    m = (maxcos >= lo) & (maxcos < hi)
    print(f'  max cos to history {lo}-{hi}: rows {m.sum()} CTR {y[m].mean():.4f}')
np.savez(
    os.path.join(os.environ.get('LEAK_CACHE', 'cache'), 'l16_feats.npz'),
    lty=lty,
    lpos=lpos,
    ncat=ncat,
    nmiss=nmiss,
    lsrc=lsrc,
    nnon1=nnon1,
    dup_ty=dup_ty,
    dup_pos=dup_pos,
    maxcos=maxcos,
)

L5.honest('last same-cat event is non-type1', (lty > 1).astype(float))
L5.honest('copy of history item (cos>=.97)', (dup_ty > 0).astype(float))
L5.honest('copy of non-type1 event', (dup_ty > 1).astype(float))
L5.honest('removed items in same cat (log)', np.log1p(nmiss))
L5.honest('share non-type1 in same cat', nnon1 / np.maximum(ncat, 1))
