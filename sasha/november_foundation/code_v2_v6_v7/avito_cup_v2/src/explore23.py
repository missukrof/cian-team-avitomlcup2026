"""Cross-feed check (val/test): does the history of a LATER feed of the same user contain the candidates of an EARLIER feed?
If the history is refreshed by the feed time (it is, see the report), a click in feed 1 may show up as an event in the history of feed 2.
For each candidate: flag 'item seen in the history of a later feed of the same user' (+ event type of that event).
Reports coverage per part and, on val, CTR and NDCG with/without the flag on top of the current blend (v2_08 val scores).
usage: python explore23.py"""

import numpy as np

try:
    from cup import ndcg_flat
except ImportError:
    from cupnp import ndcg_flat
from blend import znorm

D = './tmp/cup2/data'


def load(p):
    g = lambda n: np.load(f'{D}/{p}/{n}.npy')
    return dict(
        off=g('c_off'),
        hoff=g('h_off'),
        item=g('c_item'),
        hitem=g('h_item'),
        htype=g('h_type'),
        hsrc=g('h_src'),
        uid=g('user_id'),
        ts=g('ts').astype(np.int64),
        y=g('c_target') if p != 'test' else None,
    )


for p in ('val', 'test'):
    d = load(p)
    n = len(d['uid'])
    M = np.diff(d['off'])
    H = np.diff(d['hoff'])
    fe = np.repeat(np.arange(n), M)
    he = np.repeat(np.arange(n), H)
    # same-feed overlap (sanity: expected none)
    key_c = d['uid'][fe].astype(np.int64) * (1 << 32) + d['item'].astype(np.int64)
    key_h = d['uid'][he].astype(np.int64) * (1 << 32) + d['hitem'].astype(np.int64)
    same = np.isin(
        d['item'].astype(np.int64) + fe.astype(np.int64) * (1 << 32),
        d['hitem'].astype(np.int64) + he.astype(np.int64) * (1 << 32),
    )
    # user-level: candidate item appears in ANY history of the same user in this part; then split by whether that history is later/earlier
    srt = np.argsort(key_h, kind='stable')
    kh = key_h[srt]
    lo = np.searchsorted(kh, key_c, 'left')
    hi = np.searchsorted(kh, key_c, 'right')
    anyu = hi > lo
    later = np.zeros(len(key_c), bool)
    earlier = np.zeros(len(key_c), bool)
    ltype = np.full(len(key_c), -1, np.int64)
    idx = np.nonzero(anyu)[0]
    for i in idx:
        evs = srt[lo[i] : hi[i]]
        f_h = he[evs]
        tc = d['ts'][fe[i]]
        th = d['ts'][f_h]
        m = th > tc
        if m.any():
            later[i] = True
            ltype[i] = int(d['htype'][evs[m]][0])
        if (th < tc).any():
            earlier[i] = True
    multi = np.bincount(d['uid'], minlength=d['uid'].max() + 1)[d['uid']] > 1
    print(
        f'[{p}] feeds {n}, feeds of users with >1 feed in part {multi.mean():.3f}; candidates {len(key_c)}; same-feed overlap {same.mean():.5f}; '
        f'item in some history of the same user {anyu.mean():.5f}; in a LATER feed history {later.mean():.5f}; in an EARLIER feed history {earlier.mean():.5f}',
        flush=True,
    )
    print(
        f'   feeds with >=1 flagged (later) candidate: {np.bincount(fe, weights=later, minlength=n).astype(bool).mean():.4f}; event types of the later match:',
        dict(zip(*np.unique(ltype[later], return_counts=True))) if later.any() else {},
        flush=True,
    )
    if d['y'] is not None:
        y = d['y'].astype(np.float32)
        for nm, m in (('later', later), ('earlier', earlier), ('not flagged', ~later & ~earlier)):
            if m.any():
                print(f'   CTR {nm}: {y[m].mean():.4f} (n={m.sum()})', flush=True)
        try:
            import polars as pl

            v = pl.read_parquet('./tmp/cup2/sub/v2_08_groups.val.parquet')
            s = v['score'].to_numpy().astype(np.float32)
            assert len(s) == len(y)
            base = ndcg_flat(s, y, d['off']).mean()
            for w in (0.5, 1, 2, 5):
                print(
                    f'   v2_08 val {base:.5f} | + {w} * later-flag: {ndcg_flat(s + w * later.astype(np.float32), y, d["off"]).mean():.5f}',
                    flush=True,
                )
        except Exception as e:
            print('   blend check skipped:', e)
