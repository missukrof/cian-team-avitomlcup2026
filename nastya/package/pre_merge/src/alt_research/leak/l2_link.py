import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl

from lib import load

V = load('val')
T = load('test')


def hist_frame(D, split, off):
    nf = len(D['M'])
    H = D['H']
    fi = np.repeat(np.arange(nf), H)
    pos = np.arange(len(D['h_item'])) - np.repeat(D['hoff'][:-1], H)
    return pl.DataFrame(
        {'g': (fi + off).astype(np.int64), 'pos': pos.astype(np.int32), 'it': D['h_item'].astype(np.int64)}
    )


offT = len(V['M'])
Hf = pl.concat([hist_frame(V, 'val', 0), hist_frame(T, 'test', offT)])
G = pl.DataFrame(
    {
        'g': np.arange(offT + len(T['M']), dtype=np.int64),
        'ts': np.r_[V['ts'], T['ts']].astype(np.int64),
        'uid': np.r_[V['user_id'], T['user_id']].astype(np.int64),
        'split': np.r_[np.zeros(offT, np.int8), np.ones(len(T['M']), np.int8)],
    }
)

Hf = Hf.sort(['g', 'pos'])
B = Hf.with_columns(pl.col('it').shift(-1).over('g').alias('it2')).drop_nulls('it2')
B = (
    B.filter(pl.col('it') != pl.col('it2'))
    .with_columns((pl.col('it') * 200_000_000 + pl.col('it2')).alias('k'))
    .select('g', 'pos', 'k')
)
kc = B.group_by('k').agg(pl.col('g').n_unique().alias('nk'))
B = B.join(kc, on='k').filter((pl.col('nk') >= 2) & (pl.col('nk') <= 20)).drop('nk')
print('bigram rows kept', B.height, flush=True)
P = B.join(B, on='k', suffix='_b').filter(pl.col('g') != pl.col('g_b'))
pairs = P.group_by(['g', 'g_b']).agg(
    pl.len().alias('shared'),
    pl.col('pos').min().alias('pa'),
    pl.col('pos_b').min().alias('pb'),
    (pl.col('pos_b') - pl.col('pos')).median().alias('shift'),
)
pairs = pairs.join(G, on='g').join(G.rename({'g': 'g_b', 'ts': 'ts_b', 'uid': 'uid_b', 'split': 'split_b'}), on='g_b')
print('pairs total', pairs.height)
print(pairs.select(pl.col('shared')).describe())
for thr in (2, 4, 8, 16):
    p = pairs.filter(pl.col('shared') >= thr)
    print(
        f'shared>={thr}: pairs {p.height}, A feeds {p["g"].n_unique()}, later B (ts_b>ts) {p.filter(pl.col("ts_b") > pl.col("ts")).height}, '
        f'same uid {p.filter(pl.col("uid") == pl.col("uid_b")).height}, uid0 involved {p.filter((pl.col("uid") == 0) | (pl.col("uid_b") == 0)).height}'
    )
pairs.write_parquet(os.path.join(os.environ.get('LEAK_CACHE', 'cache'), 'l2_pairs.parquet'))


y = V['tgt'].astype(np.int64)
code = V['code']
L = pairs.filter(
    (pl.col('g') < offT) & (pl.col('shared') >= 3) & (pl.col('ts_b') >= pl.col('ts')) & (pl.col('shift') > 0)
)
print(
    'val A with later linked B:',
    L['g'].n_unique(),
    ' of which uid0 A:',
    L.filter(pl.col('uid') == 0)['g'].n_unique(),
    ' B in test:',
    L.filter(pl.col('split_b') == 1)['g'].n_unique(),
)
hit = np.zeros(len(y), bool)
hitype = np.zeros(len(y), np.int8)
Hall_item = np.r_[V['h_item'], T['h_item']]
Hall_type = np.r_[V['h_type'], T['h_type']]
hoff_all = np.r_[V['hoff'][:-1], T['hoff'] + V['hoff'][-1]]
for g, gb, sh in L.select('g', 'g_b', 'shift').iter_rows():
    a, b = hoff_all[gb], hoff_all[gb + 1]
    newer = Hall_item[a : a + int(sh)]
    ntype = Hall_type[a : a + int(sh)]
    ca, cb = V['coff'][g], V['coff'][g + 1]
    items = V['item'][ca:cb]
    m = np.isin(items, newer)
    hit[ca:cb] |= m
    for j in np.flatnonzero(m):
        hitype[ca + j] = ntype[np.flatnonzero(newer == items[j])[-1]]
fl = np.isin(code, L['g'].unique().to_numpy())
print(
    'rows in linked feeds',
    fl.sum(),
    'hit rows',
    hit.sum(),
    'CTR hit',
    y[hit].mean() if hit.any() else None,
    'CTR non-hit in linked',
    y[fl & ~hit].mean(),
    'positives covered',
    (y[hit] > 0).sum(),
    '/',
    y[fl].sum(),
)
if hit.any():
    for t in np.unique(hitype[hit]):
        m = hit & (hitype == t)
        print('  type', t, 'rows', m.sum(), 'CTR', y[m].mean())

LT = pairs.filter(
    (pl.col('g') >= offT) & (pl.col('shared') >= 3) & (pl.col('ts_b') >= pl.col('ts')) & (pl.col('shift') > 0)
)
print(
    'test A with later linked B:',
    LT['g'].n_unique(),
    ' uid0:',
    LT.filter(pl.col('uid') == 0)['g'].n_unique(),
    ' same uid:',
    LT.filter(pl.col('uid') == pl.col('uid_b'))['g'].n_unique(),
)
