import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import l5_incr as L5
from lib import auc_within

V, y, code = L5.V, L5.y, L5.code
E = np.memmap('/ephemeral/avito_v3/competition/val/item_embeddings/data.memmap', dtype=np.int8, mode='r').reshape(
    -1, 128
)
nf = len(V['M'])
coff = V['coff']
for thr in (0.99, 0.95, 0.9):
    gid = np.full(len(y), -1, np.int64)
    gsize = np.ones(len(y), np.int64)
    ng = 0
    for i in range(nf):
        a, b = coff[i], coff[i + 1]
        ei = V['eidx'][a:b]
        X = E[np.maximum(ei, 0)].astype(np.float32) / 256.0
        S = X @ X.T
        np.fill_diagonal(S, 0)
        S[ei < 0] = 0
        S[:, ei < 0] = 0
        adj = S >= thr
        if not adj.any():
            continue

        lab = -np.ones(b - a, np.int64)
        for s in np.flatnonzero(adj.any(1)):
            if lab[s] >= 0:
                continue
            stack = [s]
            lab[s] = ng
            while stack:
                u = stack.pop()
                for v in np.flatnonzero(adj[u] & (lab < 0)):
                    lab[v] = ng
                    stack.append(v)
            ng += 1
        m = lab >= 0
        gid[a:b][m] = lab[m]
    ing = gid >= 0
    cnt = np.bincount(gid[ing], minlength=ng)
    gsize[ing] = cnt[gid[ing]]
    npos_g = np.bincount(gid[ing], weights=y[ing], minlength=ng)
    print(
        f'thr {thr}: rows in dup groups {ing.mean():.4f} groups {ng} mean size {gsize[ing].mean():.2f} CTR in groups {y[ing].mean():.4f} vs out {y[~ing].mean():.4f}'
    )
    print(
        f'   groups with >=1 pos {np.mean(npos_g > 0):.3f}; with >=2 pos {np.mean(npos_g > 1):.3f}; P(2nd pos | 1 pos, size>=2) {np.mean(npos_g[npos_g > 0] > 1):.3f}'
    )

    gm = ing & (npos_g[np.maximum(gid, 0)] > 0) & (npos_g[np.maximum(gid, 0)] < cnt[np.maximum(gid, 0)])
    if gm.sum() > 100:
        gc = np.unique(gid[gm], return_inverse=True)[1]
        for nm, x in (
            ('base k4', L5.base['k4']),
            ('f1', V['f'][:, 0]),
            ('f3', V['f'][:, 2]),
            ('f4 (older)', V['f'][:, 3]),
            ('f5', V['f'][:, 4]),
            ('item_id', V['item'].astype(float)),
            ('f2', V['f'][:, 1]),
        ):
            print(
                f'   within-group AUC {nm:>10s}: {auc_within(gc, y[gm], x[gm].astype(float))[0]:.4f}  (n groups {gc.max() + 1}, rows {gm.sum()})'
            )
    np.save(os.path.join(os.environ.get('LEAK_CACHE', 'cache'), f'l12_gid_{thr}.npy'), gid)
