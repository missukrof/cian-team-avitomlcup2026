# Parallel version of feat_xf.py for TRAIN only (same visible mask file, same features). Usage: python feat_xf_train_par.py [workers]
import numpy as np, sys, time, os, json
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = './tmp/cup7/xf'
W = [3600, 6 * 3600, 24 * 3600, 72 * 3600]
NC = 12
G = {}


def init():
    d = load('train', ['c_off', 'c_item', 'ts'])
    off = np.asarray(d['c_off'])
    F = len(off) - 1
    G['ts'] = np.asarray(d['ts']).astype(np.int64)
    G['off'] = off
    G['item'] = d['c_item']
    G['vk'] = np.load(f'{OUT}/train_vk.npy')
    G['vis'] = np.load(f'{OUT}/train_vis_mask.npy')
    G['tmin'], G['tmax'] = G['ts'].min(), G['ts'].max()


def work(se):
    s, e = se
    off = G['off']
    vk = G['vk']
    f0 = np.searchsorted(off, s, 'right') - 1
    f1 = np.searchsorted(off, e - 1, 'right') - 1
    fr = np.repeat(np.arange(f0, f1 + 1), np.diff(off[f0 : f1 + 2]))
    fr = fr[(np.arange(off[f0], off[f1 + 1]) >= s) & (np.arange(off[f0], off[f1 + 1]) < e)]
    it = np.asarray(G['item'][s:e]).astype(np.int64)
    t = G['ts'][fr]
    base = it * (1 << 32)
    X = np.zeros((e - s, NC), np.float16)
    lo_t = np.searchsorted(vk, base + t, 'left')
    hi_t = np.searchsorted(vk, base + t, 'right')
    for j, w in enumerate(W):
        X[:, j] = np.searchsorted(vk, base + t + w, 'right') - hi_t
        X[:, 4 + j] = lo_t - np.searchsorted(vk, base + t - w, 'left')
    n = len(vk)
    with np.errstate(invalid='ignore'):
        has_next = (hi_t < n) & ((vk[np.minimum(hi_t, n - 1)] >> 32) == it)
        tn = (vk[np.minimum(hi_t, n - 1)] & 0xFFFFFFFF) - t
        X[:, 8] = np.where(has_next, np.log1p(np.clip(tn, 0, 72 * 3600) / 3600.0), 99)
        has_prev = (lo_t > 0) & ((vk[np.maximum(lo_t - 1, 0)] >> 32) == it)
        tp = t - (vk[np.maximum(lo_t - 1, 0)] & 0xFFFFFFFF)
        X[:, 9] = np.where(has_prev, np.log1p(np.clip(tp, 0, 72 * 3600) / 3600.0), 99)
    X[:, 10] = np.minimum((G['tmax'] - t) / 3600.0, 72)
    X[:, 11] = np.minimum((t - G['tmin']) / 3600.0, 72)
    return s, X


if __name__ == '__main__':
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    t0 = time.time()
    d = load('train', ['c_off', 'c_item', 'ts'])
    off = np.asarray(d['c_off'])
    F = len(off) - 1
    N = int(off[-1])
    vis = np.load(f'{OUT}/train_vis_mask.npy')
    ts = np.asarray(d['ts']).astype(np.int64)
    fr = np.repeat(np.arange(F), np.diff(off))
    vr = vis[fr]
    vk = np.sort(np.asarray(d['c_item'])[vr].astype(np.int64) * (1 << 32) + ts[fr[vr]])
    np.save(f'{OUT}/train_vk.npy', vk)
    del fr, vr
    print('vk', len(vk), round(time.time() - t0, 1), flush=True)
    chunks = [(s, min(s + 5_000_000, N)) for s in range(0, N, 5_000_000)]
    X = np.zeros((N, NC), np.float16)
    with Pool(nw, initializer=init) as p:
        for s, Xc in p.imap_unordered(work, chunks):
            X[s : s + len(Xc)] = Xc
    np.save(f'{OUT}/train_xf.npy', X)
    print(
        'train saved; coverage xa72>0',
        round(float((X[:, 3] > 0).mean()), 4),
        'xa24>0',
        round(float((X[:, 2] > 0).mean()), 4),
        round(time.time() - t0, 1),
        flush=True,
    )
