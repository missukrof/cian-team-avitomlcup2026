# same-day vs cross-day pairs (MSK and UTC day boundaries): share of clicks of feed a found in the history of the next feed b. chunk 0 of users only.
import numpy as np

D = './shm/cup2/data/train'
g = lambda n, mm=None: np.load(f'{D}/{n}.npy', mmap_mode=mm)
off, hoff, uid, ts = g('c_off'), g('h_off'), g('user_id'), g('ts').astype(np.int64)
cemb, hemb, y = g('c_emb', 'r'), g('h_emb', 'r'), g('c_target', 'r')
n = len(uid)
o = np.lexsort((np.arange(n), ts, uid))
A, B = o[:-1], o[1:]
k = (uid[A] == uid[B]) & (ts[B] > ts[A]) & (uid[A] % 4 == 0)
A, B = A[k], B[k]
gap = ts[B] - ts[A]


def ranges(st, en):
    L = en - st
    own = np.repeat(np.arange(len(st)), L)
    return st[own] + (np.arange(L.sum()) - np.repeat(np.cumsum(L) - L, L)), own


ci, co = ranges(off[A], off[A + 1])
hi, ho = ranges(hoff[B], hoff[B + 1])
ce = np.asarray(cemb[ci]).astype(np.int64)
he = np.asarray(hemb[hi]).astype(np.int64)
fl = np.isin(co.astype(np.int64) * (1 << 28) + ce, (ho.astype(np.int64) * (1 << 28) + he)[he >= 0]) & (ce >= 0)
yy = np.asarray(y[ci]) > 0
for tz, sh in (('MSK', 3 * 3600), ('UTC', 0)):
    da = (ts[A] + sh) // 86400
    db = (ts[B] + sh) // 86400
    cross = (db > da)[co]
    for nm, m in (('same day', ~cross), ('next feed on a later day', cross)):
        c = yy & m & (ce >= 0)
        print(
            f'{tz} {nm}: pairs {int(((db > da) == (nm != "same day")).sum())}, clicks {c.sum()}, share of clicks found in next history {fl[c].mean():.4f}, flagged {int((fl & m).sum())} CTR {yy[fl & m].mean():.4f}',
            flush=True,
        )
# same day, by gap
da = (ts[A] + 3 * 3600) // 86400
db = (ts[B] + 3 * 3600) // 86400
same = (db == da)[co]
for lo, hi_ in ((0, 600), (600, 3600), (3600, 4 * 3600), (4 * 3600, 86400)):
    m = same & (gap[co] >= lo) & (gap[co] < hi_)
    c = yy & m & (ce >= 0)
    print(
        f'same MSK day, gap [{lo / 3600:.2f}h,{hi_ / 3600:.1f}h): clicks {c.sum()}, found {fl[c].mean() if c.any() else float("nan"):.4f}',
        flush=True,
    )
