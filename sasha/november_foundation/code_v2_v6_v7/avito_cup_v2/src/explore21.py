"""Kind of the feed (aux_sd.npy from ftype.py): share by day, consistency inside a user, and what the train feeds of val/test
users look like. kek, numpy only."""

import numpy as np

D = './tmp/cup2/data'
np.set_printoptions(linewidth=250, precision=3, suppress=True)
kind = lambda s: np.where(
    s < 0.08, 0, np.where(s < 0.15, 1, 2)
)  # 0 = random order (B), 1 = unclear, 2 = prod order (A)
P = {}
for p in ('train', 'val', 'test'):
    P[p] = dict(
        k=kind(np.load(f'{D}/{p}/aux_sd.npy')),
        u=np.load(f'{D}/{p}/user_id.npy').astype(np.int64),
        ts=np.load(f'{D}/{p}/ts.npy').astype(np.int64),
        M=np.diff(np.load(f'{D}/{p}/c_off.npy')),
    )
    P[p]['day'] = (P[p]['ts'] + 3 * 3600) // 86400
t = P['train']
days = np.unique(t['day'])
print('train days', days[0], '..', days[-1], 'n', len(days))
print('share of random-order feeds by train day:', np.round([np.mean(t['k'][t['day'] == d] == 0) for d in days], 3))
print('feeds per day (thousands):', np.round([np.sum(t['day'] == d) / 1000 for d in days], 0).astype(int))
for p in ('val', 'test'):
    d = P[p]
    dd = np.unique(d['day'])
    print(
        p,
        'days',
        dd,
        'feeds per day',
        [int(np.sum(d['day'] == x)) for x in dd],
        'share random-order by day',
        np.round([np.mean(d['k'][d['day'] == x] == 0) for x in dd], 3),
    )
# consistency inside a user (train)
m = (t['u'] != 0) & (t['k'] != 1)
u = t['u'][m]
b = (t['k'][m] == 0).astype(np.float64)
uu, inv, cnt = np.unique(u, return_inverse=True, return_counts=True)
sb = np.bincount(inv, b)
multi = cnt >= 2
print(
    f'train users (id != 0) {len(uu)}, with >= 2 clear feeds {int(multi.sum())}: all feeds random-order {np.mean(sb[multi] == cnt[multi]):.4f}, all prod-order {np.mean(sb[multi] == 0):.4f}, mixed {np.mean((sb[multi] > 0) & (sb[multi] < cnt[multi])):.4f}'
)
print(
    'share of users whose feeds are random-order (users with >=2 feeds, pure only):',
    np.mean(sb[multi] == cnt[multi]) / (np.mean(sb[multi] == cnt[multi]) + np.mean(sb[multi] == 0)),
)
print(
    'user_id == 0: share of train feeds',
    np.mean(t['u'] == 0),
    '| their kinds',
    np.bincount(t['k'][t['u'] == 0], minlength=3) / max(np.sum(t['u'] == 0), 1),
)
# val / test users: their train feeds
ub = {}  # user -> (n random, n prod) in train
order = np.argsort(u, kind='stable')
frac_b = sb / cnt
for p in ('val', 'test'):
    d = P[p]
    has = np.isin(d['u'], uu) & (d['u'] != 0)
    j = np.searchsorted(uu, d['u'][has])
    fb = frac_b[j]
    kk = d['k'][has]
    print(
        f'{p}: feeds whose user has clear train feeds: {has.mean():.3f} | their train feeds are all random-order: {np.mean(fb == 1):.3f}, all prod-order: {np.mean(fb == 0):.3f}, mixed {np.mean((fb > 0) & (fb < 1)):.3f}'
    )
    for name, kv in (('random-order', 0), ('unclear', 1), ('prod-order', 2)):
        mm = kk == kv
        if mm.sum() > 10:
            print(
                f'    {p} feeds detected as {name:12s}: n {int(mm.sum()):5d} | user train feeds all random-order {np.mean(fb[mm] == 1):.3f} all prod-order {np.mean(fb[mm] == 0):.3f} mixed {np.mean((fb[mm] > 0) & (fb[mm] < 1)):.3f}'
            )
    print(
        f'    {p}: kinds of ALL feeds {np.bincount(d["k"], minlength=3) / len(d["k"])} | of feeds with user_id == 0 ({np.mean(d["u"] == 0):.3f}): {np.bincount(d["k"][d["u"] == 0], minlength=3) / max(np.sum(d["u"] == 0), 1)}'
    )
# size and click profile by kind in train
y = np.load(f'{D}/train/c_target.npy', mmap_mode='r')
co = np.load(f'{D}/train/c_off.npy')
nclk = np.add.reduceat(np.asarray(y).astype(np.int32), co[:-1])
for name, kv in (('random-order', 0), ('unclear', 1), ('prod-order', 2)):
    mm = t['k'] == kv
    print(
        f'train {name:12s}: feeds {int(mm.sum()):8d} M mean {t["M"][mm].mean():6.1f} median {np.median(t["M"][mm]):4.0f} clicks/feed {nclk[mm].mean():.3f} CTR {nclk[mm].sum() / t["M"][mm].sum():.4f}'
    )
