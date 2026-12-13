import numpy as np, time, datetime as dt

D = './tmp/cup2/data'
E = np.memmap(f'{D}/emb_all.i8', np.int8, 'r').reshape(-1, 128)
print('emb rows', E.shape)


def load(part):
    import glob, os

    return {os.path.basename(f)[:-4]: np.load(f, mmap_mode='r') for f in glob.glob(f'{D}/{part}/*.npy')}


def ndcg_feeds(score, target, off):
    # mean NDCG over feeds, all candidates
    out = np.zeros(len(off) - 1)
    for i in range(len(off) - 1):
        s = score[off[i] : off[i + 1]]
        t = target[off[i] : off[i + 1]]
        o = np.argsort(-s, kind='stable')
        g = t[o]
        disc = 1.0 / np.log2(np.arange(2, len(s) + 2))
        dcg = (g * disc).sum()
        idcg = disc[: int(t.sum())].sum()
        out[i] = dcg / idcg if idcg > 0 else 0.0
    return out


v = load('val')
t = load('test')
for name, d in [('val', v), ('test', t)]:
    ts = np.asarray(d['ts'])
    days = (ts + 3 * 3600) // 86400
    u, c = np.unique(days, return_counts=True)
    print(name, 'days(MSK)', [(str(dt.date(1970, 1, 1) + dt.timedelta(days=int(a))), int(b)) for a, b in zip(u, c)])
    uu, uc = np.unique(d['user_id'], return_counts=True)
    print(name, 'users', len(uu), 'feeds', len(ts), 'max feeds/user', uc.max(), 'frac users>1', (uc > 1).mean())
    M = np.diff(d['c_off'])
    print(name, 'M pct', np.percentile(M, [0, 5, 25, 50, 75, 95, 99, 100]))
off = np.asarray(v['c_off'])
tg = np.asarray(v['c_target']).astype(np.float64)
rng = np.random.default_rng(0)
print('pos/feed', tg.sum() / (len(off) - 1))
print('random', ndcg_feeds(rng.random(len(tg)), tg, off).mean())
f = np.asarray(v['c_f']).astype(np.float32)
for j in range(5):
    a = ndcg_feeds(f[:, j], tg, off).mean()
    b = ndcg_feeds(-f[:, j], tg, off).mean()
    print(f'f{j + 1}: +{a:.4f} -{b:.4f}')
# user dot item
ce = np.asarray(v['c_emb'])
ue = np.asarray(v['user_emb']).astype(np.float32)
M = np.diff(off)
fi = np.repeat(np.arange(len(M)), M)
ie = E[np.maximum(ce, 0)].astype(np.float32)
dot = (ie * ue[fi]).sum(1)
print(
    'user.item dot',
    ndcg_feeds(dot, tg, off).mean(),
    'cos',
    ndcg_feeds(dot / (np.linalg.norm(ie, axis=1) + 1e-6), tg, off).mean(),
)
print(
    'item norm stats',
    np.percentile(np.linalg.norm(ie, axis=1), [1, 25, 50, 75, 99]),
    'user norm',
    np.percentile(np.linalg.norm(ue, axis=1), [1, 25, 50, 75, 99]),
)
# history sims
hoff = np.asarray(v['h_off'])
he = np.asarray(v['h_emb'])
ht = np.asarray(v['h_type'])
mx = np.zeros(len(tg))
mn = np.zeros(len(tg))
mx10 = np.zeros(len(tg))
for i in range(len(M)):
    hi = he[hoff[i] : hoff[i + 1]]
    hi = hi[hi >= 0]
    if len(hi) == 0:
        continue
    H = E[hi].astype(np.float32)
    H /= np.linalg.norm(H, axis=1, keepdims=True) + 1e-6
    C = ie[off[i] : off[i + 1]]
    C = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-6)
    S = C @ H.T
    mx[off[i] : off[i + 1]] = S.max(1)
    mn[off[i] : off[i + 1]] = S.mean(1)
    mx10[off[i] : off[i + 1]] = S[:, :10].max(1)
print(
    'hist max cos',
    ndcg_feeds(mx, tg, off).mean(),
    'mean cos',
    ndcg_feeds(mn, tg, off).mean(),
    'max over last10',
    ndcg_feeds(mx10, tg, off).mean(),
)
# candidate item in history?
hitem = np.asarray(v['h_item'])
citem = np.asarray(v['c_item'])
inh = np.zeros(len(tg), bool)
for i in range(len(M)):
    inh[off[i] : off[i + 1]] = np.isin(citem[off[i] : off[i + 1]], hitem[hoff[i] : hoff[i + 1]])
print(
    'cand in own history frac', inh.mean(), 'ctr in', tg[inh].mean() if inh.any() else None, 'ctr out', tg[~inh].mean()
)
# same category as history share
print('event types', np.unique(ht, return_counts=True))
print('event src', np.unique(np.asarray(v['h_src']), return_counts=True))
# same item embedding across parts?
tr_item = None
