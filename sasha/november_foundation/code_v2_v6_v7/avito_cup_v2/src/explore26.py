"""Refined 'next feed' rule. On train the history of the next feed holds 96-98 % of the clicks of the previous feed if the gap is >= 10 min,
but only 10 % if the gap is < 10 min (history is updated with a lag). So instead of the NEXT feed take the first later feed of the same user
that is at least LAG seconds later. Val: CTR of the flags and NDCG on top of v2_08; test: counts.  usage: python explore26.py [lag_sec ...]"""

import sys
import numpy as np, polars as pl
from cupnp import ndcg_flat

D = './tmp/cup2/data'
LAGS = [int(x) for x in sys.argv[1:]] or [0, 300, 600, 1200]


def flags(p, lag):
    g = lambda n: np.load(f'{D}/{p}/{n}.npy')
    off, hoff, item, hitem, uid, ts = (
        g('c_off'),
        g('h_off'),
        g('c_item'),
        g('h_item'),
        g('user_id'),
        g('ts').astype(np.int64),
    )
    fl = np.zeros(off[-1], np.float32)
    first = np.zeros(off[-1], np.float32)
    o = np.lexsort((np.arange(len(uid)), ts, uid))
    st = 0
    while st < len(o):
        en = st
        while en + 1 < len(o) and uid[o[en + 1]] == uid[o[st]]:
            en += 1
        fs = o[st : en + 1]
        for j, a in enumerate(fs[:-1]):
            ci = item[off[a] : off[a + 1]]
            got_first = False
            for b in fs[j + 1 :]:
                if ts[b] - ts[a] < max(lag, 1):
                    continue
                m = np.isin(ci, hitem[hoff[b] : hoff[b + 1]])
                fl[off[a] : off[a + 1]] = np.maximum(fl[off[a] : off[a + 1]], m)
                if not got_first:
                    first[off[a] : off[a + 1]] = m
                    got_first = True
        st = en + 1
    return first, fl


off = np.load(f'{D}/val/c_off.npy')
y = np.load(f'{D}/val/c_target.npy').astype(np.float32)
ts = np.load(f'{D}/val/ts.npy').astype(np.int64)
day = (ts + 3 * 3600) // 86400
early = day <= day.min() + 1
s = pl.read_parquet('./tmp/cup2/sub/v2_08_groups.val.parquet')['score'].to_numpy().astype(np.float32)
top = s.max() - s.min() + 1
base = ndcg_flat(s, y, off)
for lag in LAGS:
    F, A = flags('val', lag)
    Ft, At = flags('test', lag)
    nd = ndcg_flat(s + top * F, y, off)
    nd2 = ndcg_flat(s + top * A, y, off)
    print(
        f'lag {lag:5d}s | val first-later-feed flag: {int(F.sum())} cand, CTR {y[F > 0].mean():.3f}, NDCG {nd.mean():.5f} ({nd.mean() - base.mean():+.5f}; early {nd[early].mean() - base[early].mean():+.5f} late {nd[~early].mean() - base[~early].mean():+.5f}) '
        f'| any-later-feed: {int(A.sum())} cand, CTR {y[A > 0].mean():.3f}, NDCG {nd2.mean() - base.mean():+.5f} | test: first {int(Ft.sum())}, any {int(At.sum())}',
        flush=True,
    )
