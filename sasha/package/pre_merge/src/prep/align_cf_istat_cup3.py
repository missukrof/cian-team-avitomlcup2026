"""Align cup7 CF(18) + istat(6) -> cup3 row order as (N, 24) float16 in ./data/cf24/."""

import os, time, numpy as np

T0 = time.time()
D3 = os.environ.get('CUP3_DATA', './data/cup3')
D7 = os.environ.get('CUP7_DATA', './data/cup7/data')
CF7 = os.environ.get('CUP7_CF', './data/cup7/cf')
IS7 = os.environ.get('CUP7_IS', './data/cup7/istat')
OUT = os.environ.get('CUP3_CF24', './data/cf24')
os.makedirs(OUT, exist_ok=True)


def align_part(part):
    t1 = time.time()
    f7 = np.load(f'{D7}/{part}/feed_id.npy').astype(np.int64)
    off7 = np.load(f'{D7}/{part}/c_off.npy').astype(np.int64)
    l7 = np.diff(off7)
    i7 = np.load(f'{D7}/{part}/c_item.npy').astype(np.int64)
    k7 = np.repeat(f7, l7) * (1 << 32) + i7
    del f7, off7, l7, i7
    o7 = np.argsort(k7)
    k7s = k7[o7]
    del k7

    f3 = np.load(f'{D3}/{part}/feed_id.npy').astype(np.int64)
    l3 = np.load(f'{D3}/{part}/c_len.npy').astype(np.int64)
    i3 = np.load(f'{D3}/{part}/c_item.npy').astype(np.int64)
    N = len(i3)
    k3 = np.repeat(f3, l3) * (1 << 32) + i3
    del f3, l3, i3

    cf = np.load(f'{CF7}/{part}_cf.npy', mmap_mode='r')
    ist = np.load(f'{IS7}/{part}_istat.npy', mmap_mode='r')
    assert cf.shape[1] == 18 and ist.shape[1] == 6 and len(cf) == len(ist) == len(k7s), (
        part,
        cf.shape,
        ist.shape,
        len(k7s),
    )

    out_path = f'{OUT}/{part}_cf.npy'
    out = np.lib.format.open_memmap(out_path, mode='w+', dtype=np.float16, shape=(N, 24))

    B = 10_000_000
    matched = 0
    for a in range(0, N, B):
        b = min(N, a + B)
        kc = k3[a:b]
        idx = np.searchsorted(k7s, kc)
        idx_c = np.minimum(idx, len(k7s) - 1)
        ok = k7s[idx_c] == kc
        matched += int(ok.sum())
        pos7 = o7[idx_c]
        c_v = np.array(cf[pos7], dtype=np.float16)
        i_v = np.array(ist[pos7], dtype=np.float16)
        if not ok.all():
            c_v[~ok] = 0
            i_v[~ok] = 0
        out[a:b, :18] = c_v
        out[a:b, 18:] = i_v
    out.flush()
    del out, o7, k7s, k3
    print(
        f'[{part}] aligned {matched}/{N} ({100.0 * matched / N:.4f}%) -> {out_path} in {time.time() - t1:.1f}s',
        flush=True,
    )
    assert matched >= N - 100, (part, matched, N)


align_part('val')
align_part('test')
align_part('train')
print(f'ALIGN_CF24_DONE in {time.time() - T0:.1f}s', flush=True)
