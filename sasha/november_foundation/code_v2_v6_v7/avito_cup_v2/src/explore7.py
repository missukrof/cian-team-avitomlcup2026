import numpy as np, time

D = './tmp/cup2/data'
L = lambda p, n: np.load(f'{D}/{p}/{n}.npy', mmap_mode='r')
t0 = time.time()
hi = np.asarray(L('train', 'h_item'))
u, c = np.unique(hi, return_counts=True)
print('train history events', len(hi), 'unique items', len(u), 'time', time.time() - t0)
print(
    'occurrence pct (events per item)',
    np.percentile(c, [50, 75, 90, 95, 99, 99.9]),
    'share of events on items with >=10 occ',
    c[c >= 10].sum() / c.sum(),
    '>=100',
    c[c >= 100].sum() / c.sum(),
)
for part in ['val', 'test']:
    ci = np.asarray(L(part, 'c_item'))
    pos = np.searchsorted(u, ci)
    pos = np.clip(pos, 0, len(u) - 1)
    found = u[pos] == ci
    cnt = np.where(found, c[pos], 0)
    print(
        part,
        'cands in train histories:',
        found.mean(),
        'cnt pct',
        np.percentile(cnt, [25, 50, 75, 90, 99]),
        'share cnt>=5',
        (cnt >= 5).mean(),
        '>=20',
        (cnt >= 20).mean(),
    )
    if part == 'val':
        y = np.asarray(L('val', 'c_target'))
        for lo, hi_ in [(0, 0), (1, 2), (3, 9), (10, 49), (50, 10**9)]:
            m = (cnt >= lo) & (cnt <= hi_)
            print('  cnt', lo, hi_, 'share', round(float(m.mean()), 3), 'ctr', round(float(y[m].mean()), 4))
    hh = np.asarray(L(part, 'h_item'))
    pos = np.clip(np.searchsorted(u, hh), 0, len(u) - 1)
    f2 = u[pos] == hh
    print(part, 'history events whose item is in train histories:', f2.mean())
