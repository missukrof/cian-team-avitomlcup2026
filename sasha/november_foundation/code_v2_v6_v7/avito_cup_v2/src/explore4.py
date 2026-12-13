import numpy as np
from cup import load_part, ndcg_flat

D = './tmp/cup2/data'
v = load_part(D, 'val')
off = v['c_off']
y = np.asarray(v['c_target'])
ci = np.load(f'{D}/val/c_item.npy')
ce = np.asarray(v['c_emb'])
print(
    'ndcg by item_id asc',
    ndcg_flat(-ci.astype(np.float64), y, off).mean(),
    'desc',
    ndcg_flat(ci.astype(np.float64), y, off).mean(),
)
print(
    'ndcg by emb_idx asc',
    ndcg_flat(-ce.astype(np.float64), y, off).mean(),
    'desc',
    ndcg_flat(ce.astype(np.float64), y, off).mean(),
)
q = np.quantile(ci, np.linspace(0, 1, 11))
b = np.clip(np.searchsorted(q, ci) - 1, 0, 9)
print('ctr by item_id decile', [round(float(y[b == k].mean()), 4) for k in range(10)])
q = np.quantile(ce, np.linspace(0, 1, 11))
b = np.clip(np.searchsorted(q, ce) - 1, 0, 9)
print('ctr by emb_idx decile', [round(float(y[b == k].mean()), 4) for k in range(10)])
# is item_id related to time? train: mean candidate item_id by day
t = load_part(D, 'train')
tci = np.load(f'{D}/train/c_item.npy', mmap_mode='r')
toff = t['c_off']
ts = t['ts']
n = len(ts)
for a in [0, n // 4, n // 2, 3 * n // 4, n - 20000]:
    x = np.asarray(tci[toff[a] : toff[a + 20000]])
    print('train feed', a, 'cand item_id mean', x.mean(), 'p99', np.percentile(x, 99), 'max', x.max())
print('val item max', ci.max(), 'test item max', np.load(f'{D}/test/c_item.npy').max())
# items unseen among train candidates: sample check by id decile
tr_u = np.unique(np.asarray(tci[:]))
new = ~np.isin(ci, tr_u)
print('val cands unseen in train cands', new.mean(), 'ctr new', y[new].mean(), 'ctr seen', y[~new].mean())
q = np.quantile(ci, np.linspace(0, 1, 11))
b = np.clip(np.searchsorted(q, ci) - 1, 0, 9)
print('unseen share by item_id decile', [round(float(new[b == k].mean()), 3) for k in range(10)])
# number of train feeds containing the item (popularity as candidate) vs ctr
u, c = np.unique(np.asarray(tci[:]), return_counts=True)
cnt = np.zeros(len(ci))
m = ~new
cnt[m] = c[np.searchsorted(u, ci[m])]
print('ndcg by train-candidate-count', ndcg_flat(cnt, y, off).mean(), 'neg', ndcg_flat(-cnt, y, off).mean())
for lo, hi in [(0, 0), (1, 1), (2, 3), (4, 10), (11, 100), (101, 10**9)]:
    mm = (cnt >= lo) & (cnt <= hi)
    print('cnt', lo, hi, 'share', round(float(mm.mean()), 3), 'ctr', round(float(y[mm].mean()), 4))
