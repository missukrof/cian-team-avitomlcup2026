import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl

import l5_incr as L5
from lib import rank_in_group
from l19_helpers import logit_t

V, y, code = L5.V, L5.y, L5.code
nf = len(V['M'])
n = len(y)
E = np.memmap('/ephemeral/avito_v3/competition/val/item_embeddings/data.memmap', dtype=np.int8, mode='r').reshape(
    -1, 128
)
seed_pos = np.full(n, -1)
seed_cos = np.zeros(n, np.float32)
seed_ty = np.zeros(n, np.int8)
seed_gid = np.full(n, -1, np.int64)
second_gap = np.zeros(n, np.float32)
for i in range(nf):
    a, b = V['coff'][i], V['coff'][i + 1]
    ha, hb = V['hoff'][i], V['hoff'][i + 1]
    if hb == ha:
        continue
    ce = E[np.maximum(V['eidx'][a:b], 0)].astype(np.float32) / 256
    hi_ = V['h_eidx'][ha:hb]

    _, first = np.unique(V['h_item'][ha:hb], return_index=True)
    keep = np.zeros(hb - ha, bool)
    keep[first] = True
    keep &= hi_ >= 0
    if not keep.any():
        continue
    idx = np.flatnonzero(keep)
    he = E[hi_[idx]].astype(np.float32) / 256
    S = ce @ he.T
    j = S.argmax(1)
    srt = np.sort(S, 1)
    seed_pos[a:b] = idx[j]
    seed_cos[a:b] = S[np.arange(b - a), j]
    seed_ty[a:b] = V['h_type'][ha:hb][idx[j]]
    second_gap[a:b] = srt[:, -1] - (srt[:, -2] if S.shape[1] > 1 else 0)
    seed_gid[a:b] = i * 1000 + idx[j]
has = seed_pos >= 0
gsize = np.zeros(n)
grank = np.zeros(n)
gid = np.where(has, seed_gid, -np.arange(n) - 1)
cnt = pl.DataFrame({'g': gid}).with_row_index('r').with_columns(pl.len().over('g').alias('c')).sort('r')['c'].to_numpy()
gsize[:] = cnt
grank = rank_in_group(np.unique(gid, return_inverse=True)[1], -seed_cos.astype(float))
M = V['M'][code]
share = gsize / M
print('rows with a seed', has.mean())
for nm, x, edges in (
    ('seed position (recency)', seed_pos, [0, 1, 3, 10, 30, 100, 300]),
    ('seed cos', seed_cos, [0, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01]),
    ('seed group size', gsize, [1, 2, 3, 5, 10, 20, 1000]),
    ('rank in seed group', grank, [0, 1, 2, 5, 10, 1000]),
    ('share of feed on this seed', share, [0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.01]),
):
    print(nm)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = has & (x >= lo) & (x < hi)
        if m.sum() > 1000:
            print(f'   [{lo},{hi}): rows {m.sum():8d} CTR {y[m].mean():.4f}')
print(
    'seed type:',
    {
        int(t): (int((has & (seed_ty == t)).sum()), round(float(y[has & (seed_ty == t)].mean()), 4))
        for t in range(1, 11)
        if (has & (seed_ty == t)).sum() > 2000
    },
)

for pc in ((0, 3), (3, 30), (30, 300)):
    for cc in ((0.9, 0.97), (0.97, 1.01)):
        m = has & (seed_pos >= pc[0]) & (seed_pos < pc[1]) & (seed_cos >= cc[0]) & (seed_cos < cc[1])
        print(f'   seed pos {pc} cos {cc}: rows {m.sum()} CTR {y[m].mean():.4f}')
feats = {
    'seed recency -log1p(pos)': np.where(has, -np.log1p(seed_pos), -6.0),
    'seed group size log': np.log(gsize),
    'rank in seed group': -np.log1p(grank),
    'share of feed on seed': share,
    'seed cos x recency': seed_cos * np.where(has, 1 / (1 + np.log1p(seed_pos)), 0),
    'seed margin (1st-2nd)': second_gap,
    'seed is non-type1': (seed_ty > 1).astype(float),
}
L5.W = (-0.1, -0.05, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.05, 0.1)
for k, x in feats.items():
    t, c = logit_t(L5.base['k7'], y, L5.zfeed(x))
    print(f'{k:>28s} residual t {t:+6.2f}', flush=True)
    if abs(t) > 3:
        L5.honest(k, L5.zfeed(x))
np.savez(
    os.path.join(os.environ.get('LEAK_CACHE', 'cache'), 'l22_seed.npz'),
    seed_pos=seed_pos,
    seed_cos=seed_cos,
    seed_ty=seed_ty,
    gsize=gsize,
    grank=grank,
)
