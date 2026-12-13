"""The 'next feed' rule on TRAIN (much larger sample than val's 38 flags): for consecutive feeds a -> b of the same user (ts[b] > ts[a]),
a candidate of a is flagged if its item is in the history of b. Item key = embedding row (1:1 with item_id inside a part, checked on val;
candidates/events without an embedding are skipped). CTR of flagged candidates by time gap to the next feed and by feed kind.
Runs on gpu2 (CPU), users processed in 4 chunks.  usage: python explore25.py"""

import numpy as np

D = './shm/cup2/data/train'
g = lambda n, mm=None: np.load(f'{D}/{n}.npy', mmap_mode=mm)
off, hoff, uid, ts = g('c_off'), g('h_off'), g('user_id'), g('ts').astype(np.int64)
cemb, hemb, y, asd = g('c_emb', 'r'), g('h_emb', 'r'), g('c_target', 'r'), g('aux_sd')
n = len(uid)
print('train feeds', n, flush=True)
o = np.lexsort((np.arange(n), ts, uid))
A, B = o[:-1], o[1:]
k = (uid[A] == uid[B]) & (ts[B] > ts[A])
A, B = A[k], B[k]
gap = ts[B] - ts[A]
print(
    'pairs (feed, next feed of the same user)',
    len(A),
    f'({len(A) / n:.4f} of feeds); gap median min {np.median(gap) / 60:.1f}',
    flush=True,
)


def ranges(st, en):  # concatenated aranges st[i]:en[i] and the owner index
    L = en - st
    own = np.repeat(np.arange(len(st)), L)
    return st[own] + (np.arange(L.sum()) - np.repeat(np.cumsum(L) - L, L)), own


res = {'flag': [], 'y': [], 'gap': [], 'kindB': [], 'pair_has_click': []}
nflag_pairs = 0
for ch in range(4):
    m = (uid[A] % 4) == ch
    a, b, gp = A[m], B[m], gap[m]
    ci, co = ranges(off[a], off[a + 1])
    hi, ho = ranges(hoff[b], hoff[b + 1])
    ce = np.asarray(cemb[ci]).astype(np.int64)
    he = np.asarray(hemb[hi]).astype(np.int64)
    kc = co.astype(np.int64) * (1 << 28) + ce
    kh = ho.astype(np.int64) * (1 << 28) + he
    fl = np.isin(kc, kh[he >= 0]) & (ce >= 0)
    yy = np.asarray(y[ci]).astype(np.float32)
    res['flag'].append(fl)
    res['y'].append(yy)
    res['gap'].append(gp[co])
    res['kindB'].append(asd[a][co] < 0.08)
    print(
        f'chunk {ch}: pairs {m.sum()}, candidates {len(ci)}, flagged {fl.sum()}, CTR flagged {yy[fl].mean():.4f}, not flagged {yy[~fl].mean():.4f}',
        flush=True,
    )
F = np.concatenate(res['flag'])
Y = np.concatenate(res['y'])
G = np.concatenate(res['gap'])
KB = np.concatenate(res['kindB'])
print(
    f'ALL: candidates in feeds with a next feed {len(F)}, flagged {F.sum()} ({F.mean():.5f}); CTR flagged {Y[F].mean():.4f} vs {Y[~F].mean():.4f}',
    flush=True,
)
print(f'   share of clicks (in these feeds) that are flagged: {F[Y > 0].mean():.4f}', flush=True)
for lo, hi in (
    (0, 600),
    (600, 3600),
    (3600, 6 * 3600),
    (6 * 3600, 24 * 3600),
    (24 * 3600, 3 * 86400),
    (3 * 86400, 10**9),
):
    s = F & (G >= lo) & (G < hi)
    print(
        f'   gap [{lo / 3600:.2f}h, {hi / 3600:.1f}h): flagged {s.sum()}, CTR {Y[s].mean() if s.any() else float("nan"):.4f}',
        flush=True,
    )
for nm, s in (('random-order feeds (kind B)', F & KB), ('prod-order / unclear', F & ~KB)):
    print(f'   {nm}: flagged {s.sum()}, CTR {Y[s].mean():.4f}', flush=True)
