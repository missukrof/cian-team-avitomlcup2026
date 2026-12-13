"""Kind A vs kind B train feeds (labels from the aux-head sd): CTR and mean features by shown position, share of feeds
starting at pos 0, density of positions, clicks per feed, the last-shown effect."""

import numpy as np

D = './shm/cup2/data'
R = './shm/cup2/runs'
np.set_printoptions(linewidth=250, precision=3, suppress=True)
feeds = np.load(f'{R}/auxsd_train_feeds.npy')
sd = np.load(f'{R}/auxsd_train_sd.npy')
co = np.load(f'{D}/train/c_off.npy')
pos_a = np.load(f'{D}/train/c_pos.npy', mmap_mode='r')
y_a = np.load(f'{D}/train/c_target.npy', mmap_mode='r')
f_a = np.load(f'{D}/train/c_f.npy', mmap_mode='r')
ts = np.load(f'{D}/train/ts.npy').astype(np.int64)
uid = np.load(f'{D}/train/user_id.npy').astype(np.int64)


def grp(tag, fs):
    RK = []
    POS = []
    Y = []
    F = []
    MC = []
    first0 = []
    dens = []
    nclk = []
    lastc = []
    firstc = []
    for i in fs:
        a, b = int(co[i]), int(co[i + 1])
        p = np.asarray(pos_a[a:b]).astype(np.int64)
        y = np.asarray(y_a[a:b]).astype(np.float64)
        rk = p.argsort(kind='stable').argsort()
        m = b - a
        RK.append(rk)
        POS.append(p)
        Y.append(y)
        F.append(np.asarray(f_a[a:b]).astype(np.float64))
        MC.append(np.full(m, m))
        first0.append(p.min() == 0)
        dens.append(m / (p.max() - p.min() + 1))
        nclk.append(y.sum())
        lastc.append(y[rk == m - 1][0])
        firstc.append(y[rk == 0][0])
    RK = np.concatenate(RK)
    POS = np.concatenate(POS)
    Y = np.concatenate(Y)
    F = np.concatenate(F)
    MC = np.concatenate(MC)
    Ms = np.array([co[i + 1] - co[i] for i in fs])
    print(
        f'=== {tag}: feeds {len(fs)} M mean {Ms.mean():.1f} | CTR {Y.mean():.4f} clicks/feed {np.mean(nclk):.2f} (1 click: {np.mean(np.array(nclk) == 1):.3f}) | first pos = 0: {np.mean(first0):.3f} | '
        f'density of positions {np.mean(dens):.3f} | first shown clicked {np.mean(firstc):.3f} last shown clicked {np.mean(lastc):.3f}'
    )
    print(
        f'    size mix <=20, 21-50, 51-100, 101-200, >200: {[round(float(((Ms > a) & (Ms <= b)).mean()), 3) for a, b in ((0, 20), (20, 50), (50, 100), (100, 200), (200, 999))]} | exact sizes 30/31: {np.mean((Ms == 30) | (Ms == 31)):.4f}'
    )
    for lo_, hi_ in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 20), (20, 30), (30, 60), (60, 120), (120, 300)):
        m = (POS >= lo_) & (POS < hi_)
        if m.sum() > 50:
            print(f'    pos [{lo_:3d},{hi_:3d}): n {int(m.sum()):7d} CTR {Y[m].mean():.4f} mean f {F[m].mean(0)}')
    for k in (1, 2, 3, 5, 10):
        m = (MC - 1 - RK) == (k - 1)
        print(f'    {k}-th from the end: CTR {Y[m].mean():.4f}', end=' |')
    print()
    big = MC >= 60
    rel = (RK / np.maximum(MC - 1, 1))[big]
    dec = np.minimum((rel * 10).astype(int), 9)
    print(
        '    CTR by decile of relative shown position (M>=60):',
        np.round([Y[big][dec == k].mean() for k in range(10)], 4),
    )


A = feeds[sd >= 0.15]
B = feeds[sd < 0.08]
grp('TRAIN kind A', A[:6000])
grp('TRAIN kind B', B)
# users: do the same users get both kinds?
day = (ts + 3 * 3600) // 86400
print(
    'B feeds by day:', np.unique(day[B], return_counts=True), 'A feeds by day:', np.unique(day[A], return_counts=True)
)
ua = set(uid[A][uid[A] != 0].tolist())
ub = set(uid[B][uid[B] != 0].tolist())
print('users with A feeds', len(ua), 'with B feeds', len(ub), 'with both', len(ua & ub))
# time of day / minute structure
print(
    'B: ts mod 3600 pct', np.percentile(ts[B] % 3600, [10, 50, 90]), '| A:', np.percentile(ts[A] % 3600, [10, 50, 90])
)
