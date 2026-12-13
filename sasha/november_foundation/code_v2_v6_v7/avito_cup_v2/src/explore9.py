import numpy as np
from cup import ndcg_flat

D = './tmp/cup2/data'
off = np.load(f'{D}/train/c_off.npy')
w = np.load(f'{D}/train/w_shift.npy')
n = len(off) - 1
rng = np.random.default_rng(0)
idx = np.sort(rng.choice(n, 150000, replace=False))
f = np.load(f'{D}/train/c_f.npy', mmap_mode='r')
pos = np.load(f'{D}/train/c_pos.npy', mmap_mode='r')
y = np.load(f'{D}/train/c_target.npy', mmap_mode='r')
cor = np.zeros((len(idx), 5))
M = np.zeros(len(idx))
gap = np.zeros(len(idx))
ctr = np.zeros(len(idx))
pmax = np.zeros(len(idx))


def rk(x):
    o = np.argsort(x, kind='stable')
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    return r


for k, i in enumerate(idx):
    a, b = off[i], off[i + 1]
    p = np.asarray(pos[a:b]).astype(float)
    F = np.asarray(f[a:b]).astype(float)
    M[k] = b - a
    pmax[k] = p.max()
    gap[k] = (p.max() + 1) / (b - a)
    ctr[k] = np.asarray(y[a:b]).mean()
    if b - a >= 8:
        rp = rk(p)
        for j in range(5):
            rf = rk(F[:, j])
            c = np.corrcoef(rp, rf)[0, 1]
            cor[k, j] = 0 if np.isnan(c) else c
wk = w[idx]
big = M >= 8
print(
    'per-feed spearman(pos, f_j): mean',
    cor[big].mean(0).round(3),
    'pct10/50/90 of f1:',
    np.percentile(cor[big, 0], [10, 50, 90]).round(3),
)
for j in range(5):
    print(
        'f%d' % (j + 1),
        'hist of spearman:',
        np.histogram(cor[big, j], bins=[-1, -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1])[0],
    )
hi = wk > 3
lo = wk < 0.2
for name, m in [('w>3 (test-like)', hi), ('w<0.2 (train-only-like)', lo)]:
    mm = m & big
    print(
        name,
        'n',
        mm.sum(),
        'mean spearman(pos,f)',
        cor[mm].mean(0).round(3),
        'mean M',
        M[m].mean().round(1),
        'mean (maxpos+1)/M',
        gap[m].mean().round(2),
        'mean ctr',
        ctr[m].mean().round(4),
    )
# NDCG of f1 alone on train feeds by weight group
sc = []
tt = []
oo = [0]
grp = []
for k, i in enumerate(idx[:60000]):
    a, b = off[i], off[i + 1]
    sc.append(np.asarray(f[a:b, 0]).astype(np.float64))
    tt.append(np.asarray(y[a:b]))
    oo.append(oo[-1] + b - a)
    grp.append(wk[k])
nd = ndcg_flat(np.concatenate(sc), np.concatenate(tt), np.array(oo))
grp = np.array(grp)
ndr = ndcg_flat(rng.random(oo[-1]), np.concatenate(tt), np.array(oo))
print(
    'train feeds: NDCG by f1 alone  w>3:',
    nd[grp > 3].mean().round(4),
    '(random',
    ndr[grp > 3].mean().round(4),
    ')  w<0.2:',
    nd[grp < 0.2].mean().round(4),
    '(random',
    ndr[grp < 0.2].mean().round(4),
    ')',
)
