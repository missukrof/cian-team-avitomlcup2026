"""Cross-feed features from the history of the NEXT feed of the same user (same part; val and test).
For feed f and the next feed g of the same user (by time): 'new events' = history events of g whose item_id is not in the history of f
(what the user did between f and g, a click in f included). Per candidate of f:
  xf_exact  - the candidate's item_id is among the new events (or anywhere in g's history)
  xf_cos    - max raw cosine between the candidate embedding and the new events' embeddings (0 if no next feed / no new events)
  xf_has    - feed has a next feed with >= 1 new event
Saves ./shm/cup2/xf/{part}_xf.npz. Runs on gpu2 (CPU only), needs emb_all.i8.
usage: python explore24.py"""

import os
import numpy as np
from cup import open_emb

D = './shm/cup2/data'
O = './shm/cup2/xf'
os.makedirs(O, exist_ok=True)
E = open_emb(D)
for p in ('val', 'test'):
    g = lambda n: np.load(
        f'{O}/ids/{p}/{n}.npy' if n in ('c_item', 'h_item') else f'{D}/{p}/{n}.npy'
    )  # item ids copied from kek
    off, hoff, item, hitem, cemb, hemb, uid, ts = (
        g('c_off'),
        g('h_off'),
        g('c_item'),
        g('h_item'),
        g('c_emb'),
        g('h_emb'),
        g('user_id'),
        g('ts').astype(np.int64),
    )
    n = len(uid)
    C = off[-1]
    exact = np.zeros(C, np.float32)
    cosv = np.zeros(C, np.float32)
    has = np.zeros(C, np.float32)
    nnew = np.zeros(n, np.int32)
    gap = np.full(n, -1, np.int64)
    o = np.lexsort((ts, uid))
    for a, b in zip(o[:-1], o[1:]):
        if uid[a] != uid[b] or ts[b] < ts[a]:
            continue
        hf = set(hitem[hoff[a] : hoff[a + 1]].tolist())
        gi = hitem[hoff[b] : hoff[b + 1]]
        ge = hemb[hoff[b] : hoff[b + 1]]
        new = np.array([x not in hf for x in gi.tolist()], bool)
        nnew[a] = new.sum()
        gap[a] = ts[b] - ts[a]
        if not new.any():
            continue
        ci = item[off[a] : off[a + 1]]
        ce = cemb[off[a] : off[a + 1]]
        exact[off[a] : off[a + 1]] = np.isin(ci, gi[new]).astype(np.float32) + 0.5 * np.isin(ci, gi[~new]).astype(
            np.float32
        )
        ne = ge[new]
        ne = ne[ne >= 0]
        has[off[a] : off[a + 1]] = 1
        if len(ne) and (ce >= 0).any():
            A = E[np.maximum(ce, 0)].astype(np.float32)
            B = E[ne].astype(np.float32)
            A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-6
            B /= np.linalg.norm(B, axis=1, keepdims=True) + 1e-6
            cs = (A @ B.T).max(1)
            cs[ce < 0] = 0
            cosv[off[a] : off[a + 1]] = cs
    np.savez(f'{O}/{p}_xf.npz', exact=exact, cos=cosv, has=has, nnew=nnew, gap=gap)
    fh = np.diff(off)
    print(
        f'[{p}] feeds {n}; with a next feed of the same user {(gap >= 0).mean():.4f}; with new events {(nnew > 0).mean():.4f} '
        f'(median {np.median(nnew[nnew > 0]) if (nnew > 0).any() else 0}); gap to next feed, median min {np.median(gap[gap >= 0]) / 60 if (gap >= 0).any() else -1:.1f}; '
        f'candidates exact-new {np.mean(exact == 1):.5f}, exact-old {np.mean(exact == 0.5):.5f}',
        flush=True,
    )
    if p == 'val':
        y = g('c_target').astype(np.float32)
        m = has > 0
        print(
            '   CTR in feeds with new events',
            y[m].mean(),
            'elsewhere',
            y[~m].mean(),
            '| exact-new',
            y[exact == 1].mean() if (exact == 1).any() else None,
            '| exact-old',
            y[exact == 0.5].mean() if (exact == 0.5).any() else None,
            flush=True,
        )
        for lo, hi in ((-1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 0.99), (0.99, 1.01)):
            k = m & (cosv > lo) & (cosv <= hi) & (exact == 0)
            print(
                f'   non-exact, max cos to new events in ({lo},{hi}]: n={k.sum()} CTR {y[k].mean() if k.any() else float("nan"):.4f}',
                flush=True,
            )
