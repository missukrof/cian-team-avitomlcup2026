"""Check 3: raw f1-f5 (c_f) by shown position in train, and their within-feed structure in train vs val vs test."""

import numpy as np

D = './shm/cup2/data'
np.set_printoptions(linewidth=250, precision=3, suppress=True)


def load(p, lo, hi):
    co = np.load(f'{D}/{p}/c_off.npy')
    a, b = int(co[lo]), int(co[hi])
    off = co[lo : hi + 1] - co[lo]
    F = np.asarray(np.load(f'{D}/{p}/c_f.npy', mmap_mode='r')[a:b]).astype(np.float64)
    return F, off, a, b


def summary(p, F, off):
    M = np.diff(off)
    st = off[:-1]
    fe = np.repeat(np.arange(len(M)), M)
    print(f'== {p}: feeds {len(M)} rows {len(F)}')
    for j in range(F.shape[1]):
        v = F[:, j]
        mx = np.maximum.reduceat(v, st)
        mn = np.minimum.reduceat(v, st)
        mean = np.add.reduceat(v, st) / M
        sd = np.sqrt(np.maximum(np.add.reduceat(v * v, st) / M - mean**2, 0))
        key = np.round(v * 1e6).astype(np.int64) + fe * 10**9
        nu = np.bincount(fe[np.unique(key, return_index=True)[1]], minlength=len(M))
        q = np.percentile(v, [1, 10, 25, 50, 75, 90, 99])
        print(
            f'   f{j + 1}: raw pct 1,10,25,50,75,90,99 {q} | per-feed max mean {mx.mean():.3f} (share max>0.99: {np.mean(mx > 0.99):.3f}) min mean {mn.mean():.3f} '
            f'(share min<0.01: {np.mean(mn < 0.01):.3f}) | within-feed sd {sd.mean():.3f} | unique values / M {np.mean(nu / M):.3f} | share ==1.0: {np.mean(v == 1):.4f} ==0: {np.mean(v == 0):.4f}'
        )
    big = M >= 50
    return M


ntr = len(np.load(f'{D}/train/c_off.npy')) - 1
F, off, a, b = load('train', ntr - 30000, ntr)
M = summary('train (last 30k feeds)', F, off)
pos = np.asarray(np.load(f'{D}/train/c_pos.npy', mmap_mode='r')[a:b]).astype(np.int64)
y = np.asarray(np.load(f'{D}/train/c_target.npy', mmap_mode='r')[a:b])
fe = np.repeat(np.arange(len(M)), M)
o = np.lexsort((pos, fe))
rk = np.empty(len(pos), np.int64)
rk[o] = np.arange(len(pos)) - np.repeat(off[:-1], M)
Mc = np.repeat(M, M)
print(
    'raw pos: min',
    pos.min(),
    'max',
    pos.max(),
    '| share of feeds whose smallest pos is 0:',
    np.mean(np.minimum.reduceat(pos, off[:-1]) == 0),
    '| mean smallest pos',
    np.minimum.reduceat(pos, off[:-1]).mean(),
    '| share of feeds with contiguous pos (max-min+1 == M):',
    np.mean(np.maximum.reduceat(pos, off[:-1]) - np.minimum.reduceat(pos, off[:-1]) + 1 == M),
)
print('mean raw f1..f5 by rank of shown position (feeds with M>=30):')
m30 = Mc >= 30
for lo_, hi_ in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 20), (20, 30), (30, 60), (60, 120), (120, 300)):
    m = m30 & (rk >= lo_) & (rk < hi_)
    print(f'   rank [{lo_},{hi_}): n {m.sum():8d} f {F[m].mean(0)} CTR {y[m].mean():.4f}')
m = m30 & (rk == Mc - 1)
print(f'   last shown:      n {m.sum():8d} f {F[m].mean(0)} CTR {y[m].mean():.4f}')
print('the same by raw pos value:')
for lo_, hi_ in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 20), (20, 30), (30, 60), (60, 120), (120, 300)):
    m = (pos >= lo_) & (pos < hi_)
    print(f'   pos [{lo_},{hi_}): n {m.sum():8d} f {F[m].mean(0)} CTR {y[m].mean():.4f}')
# per-feed Spearman-like correlation of each f with position
for j in range(5):
    v = F[:, j]
    oo = np.lexsort((v, fe))
    r = np.empty(len(v), np.float64)
    r[oo] = np.arange(len(v)) - np.repeat(off[:-1], M)
    zr = (r - (Mc - 1) / 2) / np.maximum(Mc, 2)
    zp = (rk - (Mc - 1) / 2) / np.maximum(Mc, 2)
    print(
        f'   f{j + 1}: rank corr with shown position {np.mean(zr * zp) * 12:+.3f} | among the first 10 shown: {np.mean((zr * zp)[rk < 10]) * 12:+.3f}'
    )
nv = len(np.load(f'{D}/val/c_off.npy')) - 1
F2, off2, _, _ = load('val', 0, nv)
summary('val', F2, off2)
nt = len(np.load(f'{D}/test/c_off.npy')) - 1
F3, off3, _, _ = load('test', 0, nt)
summary('test', F3, off3)
F0, off0, _, _ = load('train', 0, 30000)
summary('train (first 30k feeds)', F0, off0)
