import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl

import l5_incr as L5
from lib import ndcg_feed

V, y, code = L5.V, L5.y, L5.code
nf = len(V['M'])
npos = np.bincount(code, weights=y, minlength=nf).astype(int)
cum = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(2, 400)))]
winv = 1.0 / cum[np.maximum(npos, 1)]
print('npos distribution', np.bincount(npos)[:8])
cat = V['cat'].astype(np.int64)
Mb = np.digitize(V['M'], [40, 120])[code]
keys = {'cat': cat, 'cat x Mbucket': cat * 3 + Mb}
for nm, k in keys.items():
    pos = y > 0
    df = pl.DataFrame({'k': k[pos], 'w': winv[code][pos]}).group_by('k').agg(pl.col('w').mean(), pl.len())
    print(f'{nm}: E[1/IDCG|click] by key  sd of log {np.log(df.filter(pl.col("len") > 50)["w"].to_numpy()).std():.3f}')
W = (-1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3)
for nm, k in keys.items():
    res = {'k4': [], 'k7': []}
    for s in range(3):
        h = (np.abs(L5.pid * 2654435761 + s * 97531) // 7) % 2 == 0
        hr = h[code]
        x = np.zeros(len(y))
        for src in (True, False):
            m = (hr == src) & (y > 0)
            df = (
                pl.DataFrame({'k': k[m], 'w': winv[code][m]})
                .group_by('k')
                .agg(pl.col('w').sum().alias('sw'), pl.len().alias('n'))
            )
            g = winv[code][m].mean()
            q = pl.DataFrame({'k': k[hr != src]}).with_row_index('i').join(df, on='k', how='left').sort('i')
            sw = np.nan_to_num(q['sw'].to_numpy())
            n = np.nan_to_num(q['n'].to_numpy().astype(float))
            x[hr != src] = np.log((sw + 30 * g) / (n + 30)) - np.log(g)
        for r in ('k4', 'k7'):
            tab = np.stack([ndcg_feed(code, y, L5.base[r] + w * x) for w in W])
            for fit, held in ((h & L5.scored, ~h & L5.scored), (~h & L5.scored, h & L5.scored)):
                wi = int(np.argmax(tab[:, fit].mean(1)))
                res[r].append(tab[wi, held].mean() - L5.nd_base[r][held].mean())
    print(
        f'{nm:>16s} | '
        + ' | '.join(f'{r}: honest {np.mean(v):+.5f} ({int((np.array(v) > 0).sum())}/6)' for r, v in res.items()),
        flush=True,
    )
