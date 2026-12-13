# share of clicks of feed a found in the history of the next feed b (gap >= 10 min), by kind of feed a; all users
import numpy as np

D = './shm/cup2/data/train'
g = lambda n, mm=None: np.load(f'{D}/{n}.npy', mmap_mode=mm)
off, hoff, uid, ts, asd = g('c_off'), g('h_off'), g('user_id'), g('ts').astype(np.int64), g('aux_sd')
cemb, hemb, y = g('c_emb', 'r'), g('h_emb', 'r'), g('c_target', 'r')
n = len(uid)
o = np.lexsort((np.arange(n), ts, uid))
A, B = o[:-1], o[1:]
k = (uid[A] == uid[B]) & (ts[B] - ts[A] >= 600)
A, B = A[k], B[k]
kind = np.where(asd[A] < 0.08, 'B random', np.where(asd[A] < 0.15, 'unclear', 'A prod'))
kb = np.where(asd[B] < 0.08, 'B', 'A/unclear')


def ranges(st, en):
    L = en - st
    own = np.repeat(np.arange(len(st)), L)
    return st[own] + (np.arange(L.sum()) - np.repeat(np.cumsum(L) - L, L)), own


tot = {}
for ch in range(4):
    m = uid[A] % 4 == ch
    a, b = A[m], B[m]
    ci, co = ranges(off[a], off[a + 1])
    hi, ho = ranges(hoff[b], hoff[b + 1])
    ce = np.asarray(cemb[ci]).astype(np.int64)
    he = np.asarray(hemb[hi]).astype(np.int64)
    fl = np.isin(co.astype(np.int64) * (1 << 28) + ce, (ho.astype(np.int64) * (1 << 28) + he)[he >= 0]) & (ce >= 0)
    yy = np.asarray(y[ci]) > 0
    ka = kind[m][co]
    kbb = kb[m][co]
    for x in ('B random', 'unclear', 'A prod'):
        for z in ('B', 'A/unclear'):
            c = yy & (ka == x) & (kbb == z) & (ce >= 0)
            f = fl & (ka == x) & (kbb == z)
            t = tot.setdefault((x, z), [0, 0, 0, 0])
            t[0] += c.sum()
            t[1] += fl[c].sum()
            t[2] += f.sum()
            t[3] += (f & yy).sum()
for (x, z), (c, fc, f, fy) in tot.items():
    print(
        f'feed a kind {x:8s} -> next feed kind {z:9s}: clicks {c:8d}, found in next history {fc / max(c, 1):.3f} | flagged {f}, CTR {fy / max(f, 1):.3f}',
        flush=True,
    )
