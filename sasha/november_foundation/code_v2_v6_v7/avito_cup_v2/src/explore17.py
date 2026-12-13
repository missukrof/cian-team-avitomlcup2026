"""Check 5: is the stored history a snapshot (identical for all feeds of the user inside a part) or does it follow the feed time?
For users with several feeds: compare the histories of consecutive feeds (by embedding rows): identical / shifted by k new events.
Also: how the relatedness of candidates to the most recent stored events depends on the time since the previous feed."""

import numpy as np

D = './shm/cup2/data'
np.set_printoptions(linewidth=250, precision=3, suppress=True)


def part(p, lo=None, hi=None, maxpairs=40000):
    ho = np.load(f'{D}/{p}/h_off.npy')
    he = np.load(f'{D}/{p}/h_emb.npy', mmap_mode='r')
    uid = np.load(f'{D}/{p}/user_id.npy').astype(np.int64)
    ts = np.load(f'{D}/{p}/ts.npy').astype(np.int64)
    n = len(uid)
    lo = 0 if lo is None else lo
    hi = n if hi is None else hi
    idx = np.arange(lo, hi)
    idx = idx[uid[idx] != 0]
    o = np.lexsort((ts[idx], uid[idx]))
    idx = idx[o]
    same = uid[idx[1:]] == uid[idx[:-1]]
    pa = idx[:-1][same]
    pb = idx[1:][same]
    print(
        f'== {p} [{lo},{hi}): feeds {hi - lo} users {len(np.unique(uid[idx]))} consecutive pairs of feeds of one user {len(pa)} | feeds per user mean {len(idx) / len(np.unique(uid[idx])):.2f}'
    )
    if len(pa) > maxpairs:
        s = np.random.default_rng(0).choice(len(pa), maxpairs, replace=False)
        pa, pb = pa[s], pb[s]
    ident = 0
    shifted = 0
    other = 0
    ks = []
    gaps = []
    res = []
    for a, b in zip(pa, pb):
        ha = np.asarray(he[ho[a] : ho[a + 1]]).astype(np.int64)
        hb = np.asarray(he[ho[b] : ho[b + 1]]).astype(np.int64)
        gap = (ts[b] - ts[a]) / 3600.0
        if len(ha) == len(hb) and np.array_equal(ha, hb):
            ident += 1
            res.append((gap, 0, 0))
            continue
        # is the later history = k new events followed by the beginning of the earlier one?
        found = -1
        L = min(len(ha), 30)
        if L >= 3:
            for k in range(0, len(hb) - L + 1):
                if np.array_equal(hb[k : k + L], ha[:L]):
                    found = k
                    break
        if found > 0:
            shifted += 1
            ks.append(found)
            res.append((gap, 1, found))
        else:
            other += 1
            res.append((gap, 2, 0))
    tot = len(pa)
    res = np.array(res)
    print(
        f'   later history identical to the earlier one: {ident / tot:.3f} | = k new events + earlier history: {shifted / tot:.3f} (k median {np.median(ks) if ks else 0:.0f}, mean {np.mean(ks) if ks else 0:.1f}) | other: {other / tot:.3f}'
    )
    for g0, g1 in ((0, 0.25), (0.25, 1), (1, 6), (6, 24), (24, 72), (72, 10**6)):
        m = (res[:, 0] >= g0) & (res[:, 0] < g1)
        if m.sum() > 20:
            print(
                f'      gap {g0}-{g1} h: pairs {int(m.sum()):6d} identical {np.mean(res[m, 1] == 0):.3f} shifted {np.mean(res[m, 1] == 1):.3f} (k mean {res[m & (res[:, 1] == 1), 2].mean() if (m & (res[:, 1] == 1)).any() else 0:.1f}) other {np.mean(res[m, 1] == 2):.3f}'
            )
    day = (ts + 3 * 3600) // 86400
    print('   days in part:', np.unique(day[lo:hi])[[0, -1]], 'n days', len(np.unique(day[lo:hi])))


ntr = len(np.load(f'{D}/train/user_id.npy'))
part('train', ntr - 400000, ntr)
part('val')
part('test')
# users present both at the end of train and in val: val history vs the history of their LAST train feed
ho_t = np.load(f'{D}/train/h_off.npy')
he_t = np.load(f'{D}/train/h_emb.npy', mmap_mode='r')
u_t = np.load(f'{D}/train/user_id.npy').astype(np.int64)
ts_t = np.load(f'{D}/train/ts.npy').astype(np.int64)
hi_t = (
    np.load(f'{D}/train/h_item.npy', mmap_mode='r') if __import__('os').path.exists(f'{D}/train/h_item.npy') else None
)
print('h_item available on this machine:', hi_t is not None)
