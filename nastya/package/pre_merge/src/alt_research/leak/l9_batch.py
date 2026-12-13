import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl

from lib import load
import l5_incr as L5

V = L5.V
y, code = L5.y, L5.code
nV = len(y)


def batch_feats(D, maxfreq):
    C = pl.DataFrame({'r': np.arange(len(D['item'])), 'g': D['code'], 'it': D['item'].astype(np.int64)})
    fr = C.group_by('it').agg(pl.len().alias('freq'))
    C = C.join(fr, on='it')
    R = C.filter(pl.col('freq') <= maxfreq)
    P = R.join(R.select('g', 'it'), on='it', suffix='_b').filter(pl.col('g') != pl.col('g_b'))
    share = P.group_by(['g', 'g_b']).len().rename({'len': 'sh'})
    P = P.join(share, on=['g', 'g_b'])
    bs = P.group_by('r').agg(pl.col('sh').max().alias('bshare'), pl.col('g_b').n_unique().alias('nb'))
    out = C.join(bs, on='r', how='left').sort('r')
    return out['freq'].to_numpy(), np.nan_to_num(out['bshare'].to_numpy().astype(float)), out


freq, bshare, _ = batch_feats(V, 5)
print(
    'freq dist (rows):',
    {k: round(float(np.mean(freq == k)), 3) for k in range(1, 6)},
    '>5',
    round(float(np.mean(freq > 5)), 3),
)
for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 1000)):
    m = (bshare >= lo) & (bshare < hi)
    print(f'bshare {lo}-{hi}: rows {m.mean():.4f} CTR {y[m].mean():.4f}')
for f in (1, 2, 3, 5):
    for b0 in (0, 1, 3):
        m = (freq == f) & (bshare >= b0) if b0 else (freq == f) & (bshare == 0)
        if m.sum() > 500:
            print(f'  freq {f} bshare{">=" if b0 else "=="}{b0}: rows {m.sum()} CTR {y[m].mean():.4f}')
L5.honest('log1p(bshare)', np.log1p(bshare))
L5.honest('bshare>=3', (bshare >= 3).astype(float))
L5.honest('bshare>=5', (bshare >= 5).astype(float))
L5.honest('log freq in split', np.log(freq))
