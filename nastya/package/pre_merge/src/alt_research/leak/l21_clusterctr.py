import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl

import l5_incr as L5
from lib import load, ndcg_feed

V, y, code = L5.V, L5.y, L5.code
T = load('test')
Ev = np.memmap('/ephemeral/avito_v3/competition/val/item_embeddings/data.memmap', dtype=np.int8, mode='r').reshape(
    -1, 128
)
Et = np.memmap('/ephemeral/avito_v3/competition/test/item_embeddings/data.memmap', dtype=np.int8, mode='r').reshape(
    -1, 128
)
rng = np.random.default_rng(7)
R = rng.standard_normal((128, 24)).astype(np.float32)


def lsh(E, eidx):
    out = np.zeros(len(eidx), np.int64)
    for a in range(0, len(eidx), 200000):
        X = E[np.maximum(eidx[a : a + 200000], 0)].astype(np.float32)
        bits = (X @ R) > 0
        out[a : a + 200000] = (bits * (1 << np.arange(24))).sum(1)
    return out


hv = lsh(Ev, V['eidx'])
ht = lsh(Et, T['eidx'])
p0 = y.mean()
L5.W = (-0.1, -0.05, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2)
for nb in (12, 16, 20, 24):
    for withcat in (False, True):
        kv = (hv & ((1 << nb) - 1)) * (64 if withcat else 1) + (V['cat'].astype(np.int64) if withcat else 0)
        kt = (ht & ((1 << nb) - 1)) * (64 if withcat else 1) + (T['cat'].astype(np.int64) if withcat else 0)
        cov_t = np.isin(kt, kv).mean()
        sizes = np.bincount(np.unique(kv, return_inverse=True)[1])
        res = {'k4': [], 'k7': []}
        for s in range(3):
            h = (np.abs(L5.pid * 2654435761 + s * 97531) // 7) % 2 == 0
            hr = h[code]
            x = np.zeros(len(y))
            for src in (True, False):
                m = hr == src
                st = (
                    pl.DataFrame({'k': kv[m], 'y': y[m]})
                    .group_by('k')
                    .agg(pl.col('y').sum().alias('c'), pl.len().alias('n'))
                )
                q = pl.DataFrame({'k': kv[~m]}).with_row_index('i').join(st, on='k', how='left').sort('i')
                c = np.nan_to_num(q['c'].to_numpy().astype(float))
                n = np.nan_to_num(q['n'].to_numpy().astype(float))
                x[~m] = np.log((c + 50 * p0) / (n + 50)) - np.log(p0)
            x = L5.zfeed(x)
            for r in ('k4', 'k7'):
                tab = np.stack([ndcg_feed(code, y, L5.base[r] + w * x) for w in L5.W])
                for fit, held in ((h & L5.scored, ~h & L5.scored), (~h & L5.scored, h & L5.scored)):
                    wi = int(np.argmax(tab[:, fit].mean(1)))
                    res[r].append(tab[wi, held].mean() - L5.nd_base[r][held].mean())
        print(
            f'LSH {nb} bits{" x cat" if withcat else ""}: clusters {len(sizes)} median size {np.median(sizes):.0f}, test rows covered {cov_t:.3f} | '
            + ' | '.join(f'{r}: honest {np.mean(v):+.5f} ({int((np.array(v) > 0).sum())}/6)' for r, v in res.items()),
            flush=True,
        )
