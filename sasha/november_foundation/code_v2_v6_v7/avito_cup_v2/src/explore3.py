import numpy as np

D = './tmp/cup2/data'
L = lambda p, n: np.load(f'{D}/{p}/{n}.npy', mmap_mode='r')
tu = np.asarray(L('train', 'user_id'))
vu = np.asarray(L('val', 'user_id'))
su = np.asarray(L('test', 'user_id'))
tts = np.asarray(L('train', 'ts'))
u, c = np.unique(tu, return_counts=True)
print(
    'train feeds',
    len(tu),
    'users',
    len(u),
    'feeds/user pct',
    np.percentile(c, [50, 75, 90, 99, 99.9]),
    'max',
    c.max(),
    'user0 feeds',
    int((tu == 0).sum()),
)
print('share of train feeds whose user has >1 feed', (c[np.searchsorted(u, tu)] > 1).mean())
for name, x in [('val', vu), ('test', su)]:
    inn = np.isin(x, u) & (x != 0)
    print(name, 'feeds with user in train', inn.mean(), 'user0 share', (x == 0).mean())
    cnt = np.zeros(len(x), int)
    m = inn
    cnt[m] = c[np.searchsorted(u, x[m])]
    print(name, 'n train feeds of the user pct', np.percentile(cnt, [25, 50, 75, 90, 99]))
# val users in test?
print('test users in val', np.isin(su, vu[vu != 0]).mean())
# within train: for feed i of user with previous feeds, time gap to previous feed
o = np.lexsort((tts, tu))
tu2 = tu[o]
ts2 = tts[o]
same = tu2[1:] == tu2[:-1]
gap = (ts2[1:] - ts2[:-1])[same & (tu2[1:] != 0)]
print('gap to prev feed (hours) pct', np.percentile(gap / 3600, [5, 25, 50, 75, 95]))
# do candidates repeat between consecutive feeds of the same user? sample
co = np.asarray(L('train', 'c_off'))
ci = L('train', 'c_item')
ct = L('train', 'c_target')
ho = np.asarray(L('train', 'h_off'))
hi = L('train', 'h_item')
ht = L('train', 'h_type')
hs = L('train', 'h_src')
idx = np.where(same & (tu2[1:] != 0))[0][:3000]
rep = []
clk_in_hist = []
prevneg_ctr = []
newctr = []
import collections

typ = collections.Counter()
src = collections.Counter()
for k in idx:
    a = o[k]
    b = o[k + 1]
    A = np.asarray(ci[co[a] : co[a + 1]])
    B = np.asarray(ci[co[b] : co[b + 1]])
    ta = np.asarray(ct[co[a] : co[a + 1]])
    tb = np.asarray(ct[co[b] : co[b + 1]])
    r = np.isin(B, A)
    rep.append(r.mean())
    # clicked in A appear in history of B?
    hb = np.asarray(hi[ho[b] : ho[b + 1]])
    pos = A[ta == 1]
    inh = np.isin(pos, hb)
    clk_in_hist.append(inh.mean())
    for p in pos[inh]:
        j = np.where(hb == p)[0]
        for jj in j:
            typ[int(ht[ho[b] + jj])] += 1
            src[int(hs[ho[b] + jj])] += 1
    # B candidates that were shown-not-clicked in A
    neg = A[ta == 0]
    rn = np.isin(B, neg)
    if rn.any():
        prevneg_ctr.append(tb[rn].mean())
    if (~r).any():
        newctr.append(tb[~r].mean())
print('share of B candidates that were candidates in previous feed A:', np.mean(rep))
print('share of A clicks present in history of B:', np.mean(clk_in_hist))
print('ctr of repeated shown-not-clicked', np.mean(prevneg_ctr), 'ctr of new', np.mean(newctr))
print('event types of clicked-in-A found in hist B', typ.most_common(10))
print('sources', src.most_common(10))
