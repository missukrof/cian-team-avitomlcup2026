"""Per-candidate co-visitation features (leak-free: a feed uses the table of the user-half that does not contain its user).

For every candidate c of a feed: match the neighbour list of c (other users' histories) against the items of this user's history.
out: ./tmp/cup2/data/<part>/c_x.npy float16 [C, 8]
  0 log1p(sum w)   1 sum wn   2 max wn   3 log1p(#matched history items)   4 recency-weighted sum wn
  5 sum wn over history items the user clicked in feeds (type=1, source=1)   6 log1p(strength of c)   7 sum w / strength of c
  (wn = w / sqrt(strength_c * strength_h))
usage: python covis_feats.py [parts...]
"""

import os, sys, time
import numpy as np
from multiprocessing import Pool
from cup import ragged_idx

D = './tmp/cup2/data'
O = './tmp/cup2/covis'
NI = 1 << 27
F = 8
HC = 256
TAB = {}
G = {}


def user_half(uid):
    return ((uid.astype(np.uint64) * np.uint64(2654435761)) >> np.uint64(11)).astype(np.int64) & 1


def load():
    for h in (0, 1):
        TAB[h] = {k: np.load(f'{O}/h{h}_{k}.npy', mmap_mode='r') for k in ('indptr', 'cols', 'vals', 'st')}
    for p in ('train', 'val', 'test'):
        G[p] = {k: np.load(f'{D}/{p}/{k}.npy', mmap_mode='r') for k in ('c_item', 'h_item', 'h_type', 'h_src')}
        for k in ('c_off', 'h_off', 'user_id', 'feed_id'):
            G[p][k] = np.load(f'{D}/{p}/{k}.npy')


def feats_range(args):
    part, lo, hi = args
    d = G[part]
    base = d['c_off'][lo]
    out = np.zeros((int(d['c_off'][hi] - base), F), np.float32)
    for s in range(lo, hi, 512):
        f = np.arange(s, min(s + 512, hi))
        uid = d['user_id'][f].astype(np.int64)
        use = np.where(uid != 0, 1 - user_half(uid), d['feed_id'][f].astype(np.int64) & 1)
        for half in (0, 1):
            ff = f[use == half]
            if len(ff) == 0:
                continue
            T = TAB[half]
            cs = d['c_off'][ff]
            M = d['c_off'][ff + 1] - cs
            ci = ragged_idx(cs, M)
            cit = np.asarray(d['c_item'][ci]).astype(np.int64)
            cfeed = np.repeat(np.arange(len(ff)), M)
            n = len(cit)
            stc = np.asarray(T['st'][cit])
            X = np.zeros((n, F), np.float32)
            X[:, 6] = np.log1p(stc)
            hs = d['h_off'][ff]
            H = np.minimum(d['h_off'][ff + 1] - hs, HC)
            if H.sum() > 0:
                hi_ = ragged_idx(hs, H)
                hit = np.asarray(d['h_item'][hi_]).astype(np.int64)
                hfeed = np.repeat(np.arange(len(ff)), H)
                hpos = np.arange(len(hit)) - np.repeat(np.cumsum(H) - H, H)
                t1 = (np.asarray(d['h_type'][hi_]) == 1) & (np.asarray(d['h_src'][hi_]) == 1)
                hkey = (hfeed.astype(np.int64) << 27) | hit
                o = np.argsort(hkey, kind='stable')
                hk = hkey[o]
                first = np.r_[True, hk[1:] != hk[:-1]]
                fi = np.flatnonzero(first)
                uk = hk[first]
                gid = np.cumsum(first) - 1
                minpos = np.minimum.reduceat(hpos[o], fi)
                anyt1 = np.bincount(gid, t1[o], len(uk)) > 0
                st_ = np.asarray(T['indptr'][cit])
                ln = np.asarray(T['indptr'][cit + 1]) - st_
                e = ragged_idx(st_, ln)
                nb = np.asarray(T['cols'][e]).astype(np.int64)
                w = np.asarray(T['vals'][e])
                src = np.repeat(np.arange(n), ln)
                key = (cfeed[src].astype(np.int64) << 27) | nb
                p = np.minimum(np.searchsorted(uk, key), len(uk) - 1)
                ok = uk[p] == key
                src = src[ok]
                w = w[ok]
                p = p[ok]
                sth = np.asarray(T['st'][uk & (NI - 1)])
                wn = w / np.sqrt(stc[src] * sth[p] + 1e-6)
                sw = np.bincount(src, w, n)
                X[:, 0] = np.log1p(sw)
                X[:, 1] = np.bincount(src, wn, n)
                mx = np.zeros(n, np.float32)
                np.maximum.at(mx, src, wn)
                X[:, 2] = mx
                X[:, 3] = np.log1p(np.bincount(src, minlength=n))
                X[:, 4] = np.bincount(src, wn / (1 + minpos[p] / 16.0), n)
                X[:, 5] = np.bincount(src, wn * anyt1[p], n)
                X[:, 7] = sw / np.maximum(stc, 1e-6)
            out[ci - base] = X
    return out.astype(np.float16)


if __name__ == '__main__':
    parts = sys.argv[1:] or ['val', 'test', 'train']
    load()
    t0 = time.time()
    for part in parts:
        n = len(G[part]['feed_id'])
        step = 4096
        jobs = [(part, a, min(a + step, n)) for a in range(0, n, step)]
        C = int(G[part]['c_off'][-1])
        X = np.lib.format.open_memmap(f'{D}/{part}/c_x.npy', 'w+', np.float16, (C, F))
        with Pool(int(os.environ.get('PROCS', '22'))) as pool:
            for i, (job, res) in enumerate(zip(jobs, pool.imap(feats_range, jobs, chunksize=1))):
                a = G[part]['c_off'][job[1]]
                X[a : a + len(res)] = res
                if i % 100 == 0:
                    print(part, i, len(jobs), time.time() - t0, flush=True)
        X.flush()
        print('done', part, X.shape, time.time() - t0, flush=True)
        if part == 'val':
            from cup import ndcg_flat

            y = np.load(f'{D}/val/c_target.npy')
            off = G['val']['c_off']
            Xv = np.asarray(X).astype(np.float32)
            print('coverage (any match):', (Xv[:, 3] > 0).mean())
            for j in range(F):
                print(
                    f'feature {j}: NDCG {ndcg_flat(Xv[:, j], y, off).mean():.4f}  (-: {ndcg_flat(-Xv[:, j], y, off).mean():.4f})'
                )
