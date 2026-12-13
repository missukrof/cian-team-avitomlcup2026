"""numpy-only helpers copied from cup.py (data access + metric), so that blending / forecasting run without torch."""

import os
import numpy as np

EMB_ROWS = 88785603
NAMES = [
    'feed_id',
    'ts',
    'user_id',
    'user_emb',
    'c_off',
    'h_off',
    'c_emb',
    'c_cat',
    'c_f',
    'c_target',
    'h_emb',
    'h_cat',
    'h_type',
    'h_src',
]
INRAM = {'feed_id', 'ts', 'user_id', 'c_off', 'h_off'}
XF = 0
FW = ''
POSB = False


def load_part(root, part):
    d = {}
    for n in NAMES:
        p = f'{root}/{part}/{n}.npy'
        if os.path.exists(p):
            d[n] = np.load(p) if n in INRAM else np.load(p, mmap_mode='r')
    if XF > 0:
        d['c_x'] = np.load(f'{root}/{part}/c_x.npy', mmap_mode='r')
    if FW and part == 'train':
        d['w'] = np.load(f'{root}/{part}/{FW}.npy')
    if POSB and part == 'train':
        d['c_pos'] = np.load(f'{root}/{part}/c_pos.npy', mmap_mode='r')
    return d


def open_emb(root):
    return np.memmap(f'{root}/emb_all.i8', np.int8, 'r', shape=(EMB_ROWS, 128))


def ragged_idx(starts, lens):
    tot = int(lens.sum())
    cum = np.zeros(len(lens), np.int64)
    np.cumsum(lens[:-1], out=cum[1:])
    return np.arange(tot, dtype=np.int64) + np.repeat(starts - cum, lens)


def ndcg_flat(score, target, off):
    n = len(off) - 1
    M = np.diff(off)
    fid = np.repeat(np.arange(n), M)
    order = np.lexsort((-score, fid))
    t = target[order].astype(np.float64)
    rank = np.arange(len(score)) - off[:-1][fid]
    dcg = np.bincount(fid, t / np.log2(rank + 2), n)
    npos = np.bincount(fid, target, n).astype(np.int64)
    cd = np.concatenate([[0.0], np.cumsum(1 / np.log2(np.arange(2, M.max() + 2)))])
    idcg = cd[npos]
    return np.where(idcg > 0, dcg / np.maximum(idcg, 1e-12), 0.0)
