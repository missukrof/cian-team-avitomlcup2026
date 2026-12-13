"""Item-item co-visitation from user histories, built separately for two halves of users (leak-free features:
a feed only ever uses the table built from the half of users that does NOT contain its own user).

Session = history of the LATEST feed of every known user (user_id != 0) across train+val+test.
Pair weight = sum over co-occurrences within W positions of 1/distance. Both directions stored, CSR by first item.

out ./tmp/cup2/covis/h{0,1}_{indptr,cols,vals,st}.npy
"""

import os, sys, time
import numpy as np
from cup import ragged_idx

D = './tmp/cup2/data'
O = './tmp/cup2/covis'
W = int(os.environ.get('W', '3'))
NI = 1 << 27
os.makedirs(O, exist_ok=True)
t0 = time.time()


def user_half(uid):
    return ((uid.astype(np.uint64) * np.uint64(2654435761)) >> np.uint64(11)).astype(np.int64) & 1


# ---- sessions: latest feed per user
meta = []
for pi, p in enumerate(['train', 'val', 'test']):
    uid = np.load(f'{D}/{p}/user_id.npy').astype(np.int64)
    ts = np.load(f'{D}/{p}/ts.npy').astype(np.int64)
    meta.append(np.stack([uid, ts, np.full(len(uid), pi), np.arange(len(uid))], 1))
meta = np.concatenate(meta)
meta = meta[meta[:, 0] != 0]
m = meta[np.lexsort((meta[:, 1], meta[:, 0]))]
sess = m[np.r_[m[1:, 0] != m[:-1, 0], True]]
sh = user_half(sess[:, 0])
print('sessions', len(sess), 'half sizes', np.bincount(sh), time.time() - t0, flush=True)

acc = {0: [], 1: []}
for pi, p in enumerate(['train', 'val', 'test']):
    h_item = np.load(f'{D}/{p}/h_item.npy', mmap_mode='r')
    h_off = np.load(f'{D}/{p}/h_off.npy')
    for half in (0, 1):
        feeds = np.sort(sess[(sess[:, 2] == pi) & (sh == half), 3])
        for s in range(0, len(feeds), 40000):
            f = feeds[s : s + 40000]
            starts = h_off[f]
            lens = h_off[f + 1] - starts
            items = np.asarray(h_item[ragged_idx(starts, lens)]).astype(np.int64)
            sid = np.repeat(np.arange(len(f)), lens)
            keep = np.r_[True, (items[1:] != items[:-1]) | (sid[1:] != sid[:-1])]
            items = items[keep]
            sid = sid[keep]
            ks, ws = [], []
            for d in range(1, W + 1):
                a = items[:-d]
                b = items[d:]
                ok = (sid[:-d] == sid[d:]) & (a != b)
                a = a[ok]
                b = b[ok]
                ks += [(a << 27) | b, (b << 27) | a]
                ws += [np.full(2 * len(a), 1.0 / d, np.float32)]
            k = np.concatenate(ks)
            w = np.concatenate(ws)
            u, inv = np.unique(k, return_inverse=True)
            acc[half].append((u, np.bincount(inv, w, len(u)).astype(np.float32)))
        print(
            p,
            'half',
            half,
            'chunks',
            len(acc[half]),
            'entries',
            sum(len(x[0]) for x in acc[half]),
            time.time() - t0,
            flush=True,
        )

for half in (0, 1):
    ks = np.concatenate([x[0] for x in acc[half]])
    ws = np.concatenate([x[1] for x in acc[half]])
    acc[half] = None
    # partitioned reduce (16 partitions by top bits of the first item)
    part = (ks >> (27 + 23)).astype(np.int8)
    outk, outw = [], []
    for q in range(16):
        mq = part == q
        u, inv = np.unique(ks[mq], return_inverse=True)
        outk.append(u)
        outw.append(np.bincount(inv, ws[mq], len(u)).astype(np.float32))
    del ks, ws, part
    k = np.concatenate(outk)
    w = np.concatenate(outw)
    del outk, outw
    a = (k >> 27).astype(np.int32)
    b = (k & (NI - 1)).astype(np.int32)
    del k
    st = np.bincount(a, w, NI).astype(np.float32)  # item strength (before pruning)
    deg = np.bincount(a, minlength=NI)
    da = deg[a]
    keep = (da <= 300) | ((w >= 1.0) & (da <= 3000)) | ((w >= 2.0) & (da <= 30000)) | (w >= 4.0)
    print(
        'half', half, 'pairs', len(a), 'kept', int(keep.sum()), 'max deg', int(deg.max()), time.time() - t0, flush=True
    )
    a = a[keep]
    b = b[keep]
    w = w[keep]
    indptr = np.zeros(NI + 1, np.int64)
    np.cumsum(np.bincount(a, minlength=NI), out=indptr[1:])
    np.save(f'{O}/h{half}_indptr.npy', indptr)
    np.save(f'{O}/h{half}_cols.npy', b)
    np.save(f'{O}/h{half}_vals.npy', w)
    np.save(f'{O}/h{half}_st.npy', st)
    print('half', half, 'saved, max kept deg', int(np.diff(indptr).max()), time.time() - t0, flush=True)
print('COVIS_DONE')
