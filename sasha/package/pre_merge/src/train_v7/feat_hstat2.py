# Item popularity in user histories by event group (float16, 8 cols) for NN input `--hstat 2`:
#   cols 0..6: log1p(#distinct users whose history has the item with an event of the group); col 7: seen flag (group 0 > 0)
#   groups: 0 all events | 1 type1/source1 (clicks from the feed) | 2 type1/source2 | 3 type1/other source | 4 type 2 | 5 type 3 | 6 types 4+
#   train rows: users counted only if their FIRST such event is seen in a feed of a strictly earlier MSK day; val/test: all train.
# Output ./tmp/cup7/hstat2/{train,val,test}_hstat.npy
import numpy as np, sys, os, time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = './tmp/cup7/hstat2'
os.makedirs(OUT, exist_ok=True)
NG = 7


def group_mask(g, et, es):
    if g == 0:
        return np.ones(len(et), bool)
    if g == 1:
        return (et == 1) & (es == 1)
    if g == 2:
        return (et == 1) & (es == 2)
    if g == 3:
        return (et == 1) & (es != 1) & (es != 2)
    if g == 4:
        return et == 2
    if g == 5:
        return et == 3
    return et >= 4


def work(g):
    t0 = time.time()
    tr = load('train', ['h_off', 'h_item', 'h_et', 'h_es', 'user_id', 'ts', 'c_off', 'c_item'])
    hoff = np.asarray(tr['h_off'])
    H = np.diff(hoff)
    uid = np.asarray(tr['user_id']).astype(np.int64)
    ts = np.asarray(tr['ts']).astype(np.int64)
    fday = (ts + 3 * 3600) // 86400
    fday -= fday.min()
    ND = int(fday.max()) + 1
    F = len(H)
    step = 400_000
    parts = []
    for a in range(0, F, step):
        b = min(a + step, F)
        ea, eb = hoff[a], hoff[b]
        it = np.asarray(tr['h_item'][ea:eb]).astype(np.int64)
        u = np.repeat(uid[a:b], H[a:b])
        d = np.repeat(fday[a:b], H[a:b])
        m = (u > 0) & group_mask(g, np.asarray(tr['h_et'][ea:eb]), np.asarray(tr['h_es'][ea:eb]))
        k = (u[m] << 27) | it[m]
        ku, idx = np.unique(k, return_index=True)
        parts.append((ku, d[m][idx].astype(np.int8)))
    k = np.concatenate([x[0] for x in parts])
    d = np.concatenate([x[1] for x in parts])
    del parts
    o = np.argsort(k, kind='stable')
    k = k[o]
    d = d[o]
    del o
    first = np.r_[True, k[1:] != k[:-1]]
    it = k[first] & ((1 << 27) - 1)
    dd = d[first].astype(np.int64)
    del k, d
    ui, inv = np.unique(it, return_inverse=True)  # items present in the group
    cnt = np.bincount(inv * ND + dd, minlength=len(ui) * ND).reshape(len(ui), ND).astype(np.float32)
    cum_excl = np.cumsum(cnt, 1) - cnt  # users with first day < d
    tot = cnt.sum(1)

    def rows_of(items):
        p = np.searchsorted(ui, items)
        p = np.clip(p, 0, len(ui) - 1)
        ok = ui[p] == items
        return p, ok

    coff = np.asarray(tr['c_off'])
    L = np.diff(coff)
    N = int(coff[-1])
    out = np.zeros(N, np.float16)
    drow = np.repeat(fday, L)
    CH = 25_000_000
    for s in range(0, N, CH):
        e = min(s + CH, N)
        items = np.asarray(tr['c_item'][s:e]).astype(np.int64)
        p, ok = rows_of(items)
        out[s:e] = np.log1p(np.where(ok, cum_excl[p, drow[s:e]], 0.0))
    np.save(f'{OUT}/train_g{g}.npy', out)
    for part in ['val', 'test']:
        items = np.load(f'{DATA}/{part}/c_item.npy').astype(np.int64)
        p, ok = rows_of(items)
        np.save(f'{OUT}/{part}_g{g}.npy', np.log1p(np.where(ok, tot[p], 0.0)).astype(np.float16))
    return g, len(it), round(time.time() - t0, 1)


if __name__ == '__main__':
    t0 = time.time()
    with Pool(4) as p:
        for r in p.imap_unordered(work, list(range(NG))):
            print('group', r, flush=True)
    for part in ['train', 'val', 'test']:
        cols = [np.load(f'{OUT}/{part}_g{g}.npy', mmap_mode='r') for g in range(NG)]
        X = np.zeros((len(cols[0]), NG + 1), np.float16)
        for g in range(NG):
            X[:, g] = cols[g]
        X[:, NG] = X[:, 0] > 0
        np.save(f'{OUT}/{part}_hstat.npy', X)
        print(
            part,
            X.shape,
            'seen',
            round(float((X[:, 0] > 0).mean()), 3),
            'feed-click seen',
            round(float((X[:, 1] > 0).mean()), 3),
            flush=True,
        )
    os.system(f'cd {OUT} && rm -f *_g?.npy && md5sum train_hstat.npy val_hstat.npy test_hstat.npy > MD5.txt')
    print('done', round(time.time() - t0, 1))
