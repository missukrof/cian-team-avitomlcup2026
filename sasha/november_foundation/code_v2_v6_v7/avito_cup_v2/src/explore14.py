"""Check 2: per-feed z-score of every candidate feature (c_f columns, category frequency inside the feed, cosine to the user
embedding) - mean z of CLICKED candidates and correlation with the shown position, train (last feeds) vs val.
A feature whose relation to clicks flips between train and val explains the flip of the aux head."""

import sys, numpy as np

D = './shm/cup2/data'
R = './shm/cup2/runs'
NT = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
EMB_ROWS = None


def zf(v, off):
    n = np.diff(off)
    st = off[:-1]
    m = np.add.reduceat(v.astype(np.float64), st) / n
    q = np.add.reduceat(v.astype(np.float64) ** 2, st) / n
    sd = np.sqrt(np.maximum(q - m * m, 1e-12))
    return (v - np.repeat(m, n)) / np.repeat(sd, n)


def part(p, lo, hi, aux=None):
    co = np.load(f'{D}/{p}/c_off.npy')
    a, b = int(co[lo]), int(co[hi])
    off = co[lo : hi + 1] - co[lo]
    M = np.diff(off)
    F = np.asarray(np.load(f'{D}/{p}/c_f.npy', mmap_mode='r')[a:b]).astype(np.float64)
    y = np.asarray(np.load(f'{D}/{p}/c_target.npy', mmap_mode='r')[a:b]).astype(np.float64)
    cat = np.asarray(np.load(f'{D}/{p}/c_cat.npy', mmap_mode='r')[a:b]).astype(np.int64)
    ce = np.asarray(np.load(f'{D}/{p}/c_emb.npy', mmap_mode='r')[a:b]).astype(np.int64)
    fe = np.repeat(np.arange(len(M)), M)
    cols = {f'c_f[{j}]': F[:, j] for j in range(F.shape[1])}
    key = fe * 100003 + cat.reshape(len(cat), -1)[:, 0]
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    cols['share of the feed in the same category'] = cnt[inv] / np.repeat(M, M)
    cols['has embedding'] = (ce >= 0).astype(np.float64)
    cols['embedding row index (item id proxy)'] = ce.astype(np.float64)
    cols['order of the row in the file'] = (np.arange(len(y)) - np.repeat(off[:-1], M)).astype(np.float64)
    if aux is not None:
        cols['AUX head'] = aux[a:b].astype(np.float64)
    rk = None
    if p == 'train':
        pos = np.asarray(np.load(f'{D}/{p}/c_pos.npy', mmap_mode='r')[a:b]).astype(np.int64)
        o = np.lexsort((pos, fe))
        rk = np.empty(len(pos), np.float64)
        rk[o] = np.arange(len(pos)) - np.repeat(off[:-1], M)
        zr = zf(rk, off)
    big = np.repeat(M >= 80, M)
    cl = y > 0
    print(f'== {p}: feeds {len(M)} rows {len(y)} CTR {y.mean():.4f} | c_f shape {F.shape}')
    for nm, v in cols.items():
        z = zf(v, off)
        s = f'   {nm:42s} mean z of clicked: all {z[cl].mean():+.3f}  M>=80 {z[cl & big].mean():+.3f}  M<80 {z[cl & ~big].mean():+.3f}'
        if rk is not None:
            s += f' | corr with shown position {np.mean(z * zr):+.3f} | mean z of the first shown {z[rk == 0].mean():+.3f} of the last shown {z[rk == np.repeat(M, M) - 1].mean():+.3f}'
        print(s + f' | raw mean {v.mean():.4g} sd {v.std():.4g} share==0 {np.mean(v == 0):.3f}')


n = len(np.load(f'{D}/train/c_off.npy')) - 1
part('train', n - NT, n)
nv = len(np.load(f'{D}/val/c_off.npy')) - 1
part('val', 0, nv, np.load(f'{R}/M3_joint_lm4cc_e4_aux15/val_aux.npy'))
