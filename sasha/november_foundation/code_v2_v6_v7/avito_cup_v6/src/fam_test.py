"""v6: среднее z-скоров нескольких сетей cup3 на test (порядок данных cup3) -> один .npy для build_v6.sh y.
python fam_test.py <выход.npy> <test_ft.npy> [<test_ft.npy> ...]"""

import sys, os, numpy as np

D = os.path.expanduser('./cup3/data')
cl = np.load(f'{D}/test/c_len.npy').astype(np.int64)
off = np.concatenate([[0], np.cumsum(cl)])[:-1]


def zn(s):
    mu = np.add.reduceat(s, off) / cl
    d = s - np.repeat(mu, cl)
    return d / np.repeat(np.maximum(np.sqrt(np.add.reduceat(d * d, off) / cl), 1e-6), cl)


zs = [zn(np.load(f).astype(np.float64)) for f in sys.argv[2:]]
for i in range(1, len(zs)):
    print('корреляция с первой', round(float(np.corrcoef(zs[0], zs[i])[0, 1]), 4))
out = np.mean(zs, 0).astype(np.float32)
assert np.isfinite(out).all() and len(out) == int(cl.sum())
np.save(sys.argv[1], out)
print('записано', sys.argv[1], len(out), 'сетей', len(zs))
