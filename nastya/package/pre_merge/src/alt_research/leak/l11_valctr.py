import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl

import l5_incr as L5
from lib import load, ndcg_feed

V, y, code = L5.V, L5.y, L5.code
T = load('test')
nf = len(V['M'])
item = V['item'].astype(np.int64)
p0 = y.mean()
print(
    'test rows whose item was shown in val:',
    np.isin(T['item'], item).mean(),
    ' clicked in val:',
    np.isin(T['item'], item[y > 0]).mean(),
)


def stats_from(maskfeeds_rows, target_rows, a):
    src = (
        pl.DataFrame({'it': item[maskfeeds_rows], 'y': y[maskfeeds_rows]})
        .group_by('it')
        .agg(pl.col('y').sum().alias('c'), pl.len().alias('n'))
    )
    q = pl.DataFrame({'it': item[target_rows]}).with_row_index('k').join(src, on='it', how='left').sort('k')
    c = np.nan_to_num(q['c'].to_numpy().astype(float))
    n = np.nan_to_num(q['n'].to_numpy().astype(float))
    return c, n


W = L5.W
feats = {}
for a in (5, 20, 100):
    feats[f'shrunk CTR a={a}'] = a
feats['clicked elsewhere flag'] = None
feats['shown-not-clicked flag'] = 'nc'
pid = L5.pid
scored = L5.scored
for name, a in feats.items():
    res = {'k4': [], 'k7': []}
    for s in range(3):
        h = (np.abs(pid * 2654435761 + s * 97531) // 7) % 2 == 0
        hrow = h[code]
        x = np.zeros(len(y))
        for src_half in (True, False):
            tgt = hrow != src_half
            c, n = stats_from(hrow == src_half, tgt, a)
            if a is None:
                v = (c > 0).astype(float)
            elif a == 'nc':
                v = ((n > 0) & (c == 0)).astype(float)
            else:
                v = np.log((c + a * p0) / (n + a)) - np.log(p0)
            x[tgt] = v
        for r in ('k4', 'k7'):
            tab = np.stack([ndcg_feed(code, y, L5.base[r] + w * x) for w in W])
            for fit, held in ((h & scored, ~h & scored), (~h & scored, h & scored)):
                wi = int(np.argmax(tab[:, fit].mean(1)))
                res[r].append(tab[wi, held].mean() - L5.nd_base[r][held].mean())
    print(
        f'{name:>28s} cov {np.mean(x != 0):.3f} | '
        + ' | '.join(f'{r}: honest {np.mean(v):+.5f} ({int((np.array(v) > 0).sum())}/6)' for r, v in res.items()),
        flush=True,
    )
