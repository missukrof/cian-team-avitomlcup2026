import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, polars as pl
from lib import load

V = load('val')
T = load('test')
offT = len(V['M'])
C = pl.DataFrame(
    {
        'g': np.r_[V['code'], T['code'] + offT],
        'it': np.r_[V['item'], T['item']].astype(np.int64),
        'u': np.r_[np.repeat(V['user_id'], V['M']), np.repeat(T['user_id'], T['M'])],
        'ts': np.r_[np.repeat(V['ts'], V['M']), np.repeat(T['ts'], T['M'])].astype(np.int64),
        **{f'f{j + 1}': np.r_[V['f'][:, j], T['f'][:, j]] for j in range(5)},
        'cat': np.r_[V['cat'], T['cat']],
    }
)
P = C.join(C, on='it', suffix='_b').filter((pl.col('g') < pl.col('g_b')))
P = P.with_columns((pl.col('ts_b') - pl.col('ts')).abs().alias('dt'))
for lo, hi in ((0, 1), (1, 1800), (1800, 6 * 3600), (6 * 3600, 48 * 3600), (48 * 3600, 1e12)):
    for same in (True, False):
        p = P.filter(
            (pl.col('dt') >= lo)
            & (pl.col('dt') < hi)
            & ((pl.col('u') == pl.col('u_b')) & (pl.col('u') > 0) if same else (pl.col('u') != pl.col('u_b')))
        )
        if p.height < 50:
            continue
        eq = {f'f{j}': round(float((p[f'f{j}'] == p[f'f{j}_b']).mean()), 3) for j in range(1, 6)}
        print(f'dt {lo / 3600:.2f}-{hi / 3600:.1f}h same_user={same} pairs {p.height} identical share {eq}')

code = V['code']
key = code * 64 + V['cat'].astype(np.int64)
for j in (0, 2, 4):
    df = (
        pl.DataFrame({'k': key, 'x': V['f'][:, j]})
        .group_by('k')
        .agg(pl.col('x').n_unique().alias('nu'), pl.len().alias('n'))
    )
    df = df.filter(pl.col('n') > 1)
    print(f'f{j + 1}: share of (feed,cat) groups with a single value {float((df["nu"] == 1).mean()):.3f}')
