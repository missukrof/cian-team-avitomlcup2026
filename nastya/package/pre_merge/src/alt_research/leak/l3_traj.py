import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl

from lib import load, report

V = load('val')
T = load('test')
y = V['tgt'].astype(np.int64)
code = V['code']
offT = len(V['M'])
nV = len(V['item'])
A = pl.DataFrame(
    {
        'r': np.arange(nV + len(T['item']), dtype=np.int64),
        'g': np.r_[code, T['code'] + offT],
        'it': np.r_[V['item'], T['item']].astype(np.int64),
        'ts': np.r_[np.repeat(V['ts'], V['M']), np.repeat(T['ts'], T['M'])].astype(np.int64),
        **{f'f{j + 1}': np.r_[V['f'][:, j], T['f'][:, j]] for j in range(5)},
    }
).sort(['it', 'ts', 'g'])
cols = ['ts', 'g'] + [f'f{j + 1}' for j in range(5)]
A = A.with_columns(
    [pl.col(c).shift(1).over('it').alias(c + '_p') for c in cols]
    + [pl.col(c).shift(-1).over('it').alias(c + '_n') for c in cols]
)
A = A.sort('r').head(nV)
rng = np.random.default_rng(0)


def arr(c):
    return A[c].to_numpy().astype(np.float64)


has_n = ~np.isnan(arr('ts_n'))
has_p = ~np.isnan(arr('ts_p'))
print(
    f'has next appearance {has_n.mean():.3f} CTR {y[has_n].mean():.4f} vs {y[~has_n].mean():.4f}; has prev {has_p.mean():.3f} CTR {y[has_p].mean():.4f}'
)
for j in range(1, 6):
    fn = f'f{j}'
    dn = np.where(has_n, arr(fn + '_n') - arr(fn), 0.0)
    dp = np.where(has_p, arr(fn) - arr(fn + '_p'), 0.0)
    print(
        f'{fn}: next delta >0 {np.mean(dn[has_n] > 0):.3f} <0 {np.mean(dn[has_n] < 0):.3f}; CTR up {y[has_n & (dn > 0)].mean():.4f} same {y[has_n & (dn == 0)].mean():.4f} down {y[has_n & (dn < 0)].mean():.4f}'
    )
    report(f'{fn} next-delta', code, y, dn + 1e-9 * rng.random(nV))
    report(f'{fn} prev-delta', code, y, dp + 1e-9 * rng.random(nV))
gap = np.where(has_n, arr('ts_n') - arr('ts'), np.inf)
for lo, hi in ((0, 1800), (1800, 6 * 3600), (6 * 3600, 24 * 3600), (24 * 3600, 1e12)):
    m = (gap >= lo) & (gap < hi)
    d5 = arr('f5_n') - arr('f5')
    print(
        f'gap {lo / 3600:.1f}-{hi / 3600:.1f}h rows {m.mean():.3f}  CTR up {y[m & (d5 > 0)].mean():.4f} same {y[m & (d5 == 0)].mean():.4f} down {y[m & (d5 < 0)].mean():.4f}'
    )


Ev = np.memmap('/ephemeral/avito_v3/competition/val/item_embeddings/data.memmap', dtype=np.int8, mode='r').reshape(
    -1, 128
)
Et = np.memmap('/ephemeral/avito_v3/competition/test/item_embeddings/data.memmap', dtype=np.int8, mode='r').reshape(
    -1, 128
)
ti, tpos = np.unique(np.r_[T['item'], T['h_item']], return_index=True)
teidx = np.r_[T['eidx'], T['h_eidx']][tpos]
p = np.clip(np.searchsorted(ti, V['item']), 0, len(ti) - 1)
intest = (ti[p] == V['item']) & (teidx[p] >= 0) & (V['eidx'] >= 0)
rows = np.flatnonzero(intest)
ev = Ev[V['eidx'][rows]].astype(np.int32)
et = Et[teidx[p[rows]]].astype(np.int32)
cos = (ev * et).sum(1) / np.sqrt((ev * ev).sum(1) * (et * et).sum(1))
edited = np.zeros(nV, bool)
edited[rows] = cos < 0.999
print(
    f'items also in test table: {intest.mean():.3f}; edited (cos<0.999) {edited.sum()} rows, CTR edited {y[edited].mean():.4f} vs unedited-in-test {y[intest & ~edited].mean():.4f}'
)
for lo, hi in ((0.999, 1.01), (0.98, 0.999), (0.9, 0.98), (-1, 0.9)):
    m = np.zeros(nV, bool)
    m[rows] = (cos >= lo) & (cos < hi)
    print(f'  cos {lo}-{hi}: rows {m.sum()} CTR {y[m].mean() if m.any() else float("nan"):.4f}')


Hh = pl.DataFrame(
    {
        'g': np.r_[V['hcode'], T['hcode'] + offT],
        'it': np.r_[V['h_item'], T['h_item']].astype(np.int64),
        'ty': np.r_[V['h_type'], T['h_type']],
        'src': np.r_[V['h_src'], T['h_src']],
        'pos': np.r_[
            np.arange(len(V['h_item'])) - np.repeat(V['hoff'][:-1], V['H']),
            np.arange(len(T['h_item'])) - np.repeat(T['hoff'][:-1], T['H']),
        ],
    }
)
gts = np.r_[V['ts'], T['ts']].astype(np.int64)
Hh = Hh.with_columns(pl.Series('hts', gts[Hh['g'].to_numpy()]))
C = pl.DataFrame(
    {'r': np.arange(nV), 'g': code, 'it': V['item'].astype(np.int64), 'ts': np.repeat(V['ts'], V['M']).astype(np.int64)}
)
J = C.join(Hh, on='it').filter(pl.col('g') != pl.col('g_right'))
J = J.with_columns((pl.col('hts') > pl.col('ts')).alias('later'))
print('history matches', J.height)
for later in (False, True):
    for ty in sorted(J['ty'].unique().to_list()):
        rr = J.filter((pl.col('later') == later) & (pl.col('ty') == ty))['r'].unique().to_numpy()
        m = np.zeros(nV, bool)
        m[rr] = True
        if m.sum() >= 200:
            print(f'  later={later} type {ty}: rows {m.sum()} CTR {y[m].mean():.4f}')

J1 = J.filter(pl.col('later') & (pl.col('ty') == 1))
for lo, hi in ((0, 5), (5, 20), (20, 60), (60, 300)):
    rr = J1.filter((pl.col('pos') >= lo) & (pl.col('pos') < hi))['r'].unique().to_numpy()
    m = np.zeros(nV, bool)
    m[rr] = True
    print(f'  later type1 hist pos {lo}-{hi}: rows {m.sum()} CTR {y[m].mean():.4f}')
