# Train version of the drop-in file "max of own-history and extended-query columns" (see mk_cf_ext.py), written in chunks.
import numpy as np, os

C = np.load('./tmp/cup7/cf/train_cf.npy', mmap_mode='r')
X = np.load('./tmp/cup7/cf/train_cfx.npy', mmap_mode='r')
N = len(C)
assert len(X) == N
os.makedirs('./tmp/cup7/cf_ext_max', exist_ok=True)
M = np.lib.format.open_memmap('./tmp/cup7/cf_ext_max/train_cf.npy', mode='w+', dtype=np.float16, shape=C.shape)
ch = 0
cov0 = 0
cov1 = 0
for s in range(0, N, 20_000_000):
    c = np.asarray(C[s : s + 20_000_000]).astype(np.float32)
    x = np.asarray(X[s : s + 20_000_000]).astype(np.float32)
    d = c.copy()
    for j, k in [(0, 0), (1, 1), (8, 2), (15, 3), (17, 4)]:
        d[:, j] = np.maximum(c[:, j], x[:, k])
    M[s : s + len(d)] = d.astype(np.float16)
    ch += int((d != c).any(1).sum())
    cov0 += int((c[:, 0] > 0).sum())
    cov1 += int((d[:, 0] > 0).sum())
M.flush()
print(f'train: rows {N}, changed {ch / N:.4f}, s_all>0 {cov0 / N:.4f} -> {cov1 / N:.4f}')
