# Fresh item popularity from the HISTORIES of the val ∪ test feeds (the stored hstat block only counts train histories, so items that appeared after the train period,
# a third of the val rows, carry no popularity signal at all).
# For a candidate row (item i, feed time t, user u): other users whose history (as seen in some val ∪ test feed) contains i, split by the time of the feed in which it is first seen:
#   0 log1p(#users, first seen in a feed at or before t)      1 log1p(#users, first seen in a later feed)
#   2 log1p(#users with a non-view event, at or before t)     3 log1p(#users with a non-view event, later)
#   4 the item is absent from the train candidates (cold)     5 log1p(#users in total) for cold items only, 0 otherwise
# The user of the row itself is excluded (that is the link rule's territory); anonymous feeds count as separate users.
# Output: ./tmp/cup7/hfresh/{val,test}_hfresh.npy (float16).   Usage: python feat_hfresh.py
import numpy as np, sys, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = './tmp/cup7/hfresh'
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
P = {p: load(p, ['c_off', 'c_item', 'ts', 'user_id', 'h_off', 'h_item', 'h_et'], mmap=False) for p in ['val', 'test']}
nf = [len(P[p]['ts']) for p in ['val', 'test']]
ts = np.concatenate([P[p]['ts'] for p in ['val', 'test']]).astype(np.int64)
uid = np.concatenate([P[p]['user_id'] for p in ['val', 'test']]).astype(np.int64)
uid = np.where(uid > 0, uid, -(np.arange(len(uid), dtype=np.int64) + 1))  # anonymous feed = its own user
_, ucomp = np.unique(uid, return_inverse=True)
ucomp = ucomp.astype(np.int64)
HL = np.concatenate([np.diff(P[p]['h_off']) for p in ['val', 'test']])
hf = np.repeat(np.arange(len(ts)), HL)
hitem = np.concatenate([P[p]['h_item'] for p in ['val', 'test']]).astype(np.int64)
hnv = np.concatenate([P[p]['h_et'] for p in ['val', 'test']]) != 1
print('history events', len(hitem), round(time.time() - t0, 1), flush=True)


def first_seen(mask):
    """(item, user) pairs among the masked events with the earliest feed time; returns sorted keys item<<32|ts and a lookup (item, user) -> ts"""
    it = hitem[mask]
    u = ucomp[hf[mask]]
    t = ts[hf[mask]]
    o = np.lexsort((t, u, it))
    it, u, t = it[o], u[o], t[o]
    keep = np.r_[True, (it[1:] != it[:-1]) | (u[1:] != u[:-1])]
    it, u, t = it[keep], u[keep], t[keep]
    k_time = np.sort(it * (1 << 32) + t)
    k_user = it * (1 << 24) + u  # k_user is sorted by construction (item, user)
    return k_time, k_user, t


TAB = {'all': first_seen(np.ones(len(hitem), bool)), 'nv': first_seen(hnv)}
tr_items = np.unique(np.asarray(load('train', ['c_item'])['c_item']).astype(np.int64))
print('train items', len(tr_items), round(time.time() - t0, 1), flush=True)
fo = 0
for p, F in zip(['val', 'test'], nf):
    L = np.diff(P[p]['c_off'])
    it = P[p]['c_item'].astype(np.int64)
    t = np.repeat(ts[fo : fo + F], L)
    u = np.repeat(ucomp[fo : fo + F], L)
    N = len(it)
    X = np.zeros((N, 6), np.float32)
    for j, name in enumerate(['all', 'nv']):
        k_time, k_user, t_first = TAB[name]
        lo = np.searchsorted(k_time, it * (1 << 32), 'left')
        mid = np.searchsorted(k_time, it * (1 << 32) + t, 'right')
        hi = np.searchsorted(k_time, (it + 1) * (1 << 32), 'left')
        nb = (mid - lo).astype(np.float64)
        na = (hi - mid).astype(np.float64)
        q = it * (1 << 24) + u
        pos = np.minimum(np.searchsorted(k_user, q), len(k_user) - 1)
        own = k_user[pos] == q  # the row's own user has the item in a history
        ob = own & (t_first[pos] <= t)
        nb -= ob
        na -= own & ~ob
        X[:, 2 * j] = np.log1p(np.maximum(nb, 0))
        X[:, 2 * j + 1] = np.log1p(np.maximum(na, 0))
        if j == 0:
            tot = np.maximum(nb + na, 0)
    cold = ~np.isin(it, tr_items)
    X[:, 4] = cold
    X[:, 5] = np.where(cold, np.log1p(tot), 0.0)
    np.save(f'{OUT}/{p}_hfresh.npy', X.astype(np.float16))
    fo += F
    print(
        f'{p}: rows {N}; cold {cold.mean():.3f}; any other user has it: before/at {float((X[:, 0] > 0).mean()):.3f}, later {float((X[:, 1] > 0).mean()):.3f}; among cold rows: before {float((X[cold, 0] > 0).mean()):.3f}, later {float((X[cold, 1] > 0).mean()):.3f}',
        flush=True,
    )
import json

json.dump(
    ['hf_before', 'hf_after', 'hf_nv_before', 'hf_nv_after', 'hf_cold', 'hf_cold_total'], open(f'{OUT}/names.json', 'w')
)
print('done', round(time.time() - t0, 1))
