"""Align cup3 X2(37) (int8/25 -> float16) to cup7 row order and concat with v7 cf(18) -> (N, 55) float16."""

import os, time, numpy as np

D3 = os.environ.get('CUP3_DATA', './data/cup3')
X2D = os.environ.get('CUP3_X2', './data/x2_37')
D7 = os.environ.get('CUP7_DATA', './data/cup7/data')
CF7 = os.environ.get('CUP7_CF', './data/cup7/cf')
OUT = os.environ.get('CUP7_CF_X2', './data/cup7/cf_x2')
os.makedirs(OUT, exist_ok=True)


def align_split(part, x2_name):
    t0 = time.time()
    f3 = np.load(f'{D3}/{part}/feed_id.npy').astype(np.int64)
    l3 = np.load(f'{D3}/{part}/c_len.npy').astype(np.int64)
    i3 = np.load(f'{D3}/{part}/c_item.npy').astype(np.int64)
    k3 = np.repeat(f3, l3) * (1 << 32) + i3
    del f3, l3, i3
    o3 = np.argsort(k3)
    k3s = k3[o3]
    del k3

    f7 = np.load(f'{D7}/{part}/feed_id.npy').astype(np.int64)
    off7 = np.load(f'{D7}/{part}/c_off.npy').astype(np.int64)
    l7 = np.diff(off7)
    i7 = np.load(f'{D7}/{part}/c_item.npy').astype(np.int64)
    N = len(i7)
    k7 = np.repeat(f7, l7) * (1 << 32) + i7
    del f7, off7, l7, i7

    cf = np.load(f'{CF7}/{part}_cf.npy', mmap_mode='r')
    x2 = np.load(f'{X2D}/{x2_name}', mmap_mode='r')
    assert cf.shape == (N, 18), (part, cf.shape, N)
    assert x2.shape[1] == 37, x2.shape

    out_path = f'{OUT}/{part}_cf.npy'
    out = np.lib.format.open_memmap(out_path, mode='w+', dtype=np.float16, shape=(N, 55))

    B = 10_000_000
    matched = 0
    for a in range(0, N, B):
        b = min(N, a + B)
        kc = k7[a:b]
        idx = np.searchsorted(k3s, kc)
        idx_c = np.minimum(idx, len(k3s) - 1)
        ok = k3s[idx_c] == kc
        matched += int(ok.sum())
        pos3 = o3[idx_c]
        out[a:b, :18] = cf[a:b]
        xv = x2[pos3].astype(np.float16) * np.float16(1.0 / 25.0)
        if not ok.all():
            xv[~ok] = 0
        out[a:b, 18:] = xv
    out.flush()
    del out, o3, k3s, k7
    print(
        f'[{part}] aligned {matched}/{N} ({100.0 * matched / N:.4f}%) -> {out_path} in {time.time() - t0:.1f}s',
        flush=True,
    )
    assert matched >= N - 100, (part, matched, N)


align_split('val', 'val_x2_i8.npy')
align_split('test', 'test_x2_i8.npy')
align_split('train', 'train_x2_all_i8.npy')
print('ALIGN_X2_TO_CUP7_DONE', flush=True)
