"""Impression history: for val feeds whose user has feeds in train, similarity of the candidates to what this user
was shown earlier in train feeds (clicked / not clicked). Marginal value on top of the best models, val only."""

import numpy as np, time
from cup import ndcg_flat, ragged_idx, open_emb
from blend import znorm

D = './tmp/cup2/data'
R = './tmp/cup2/runs'
t0 = time.time()
off = np.load(f'{D}/val/c_off.npy')
y = np.load(f'{D}/val/c_target.npy')
n = len(off) - 1
M = np.diff(off)
uv = np.load(f'{D}/val/user_id.npy').astype(np.int64)
ce_v = np.load(f'{D}/val/c_emb.npy')
utr = np.load(f'{D}/train/user_id.npy').astype(np.int64)
off_tr = np.load(f'{D}/train/c_off.npy')
ce_tr = np.load(f'{D}/train/c_emb.npy', mmap_mode='r')
y_tr = np.load(f'{D}/train/c_target.npy', mmap_mode='r')
ts_tr = np.load(f'{D}/train/ts.npy').astype(np.int64)
ts_v = np.load(f'{D}/val/ts.npy').astype(np.int64)
E = open_emb(D)
vu = np.unique(uv[uv != 0])
ftr = np.flatnonzero(np.isin(utr, vu))
o = np.argsort(utr[ftr], kind='stable')
ftr = ftr[o]
ku = utr[ftr]
st = np.searchsorted(ku, vu, 'left')
en = np.searchsorted(ku, vu, 'right')
pos_of = {int(u): (int(a), int(b)) for u, a, b in zip(vu, st, en) if b > a}
print(
    'val users with train feeds',
    len(pos_of),
    'train feeds per such user',
    np.mean([b - a for a, b in pos_of.values()]),
    flush=True,
)


def emb(ix):
    x = E[np.maximum(ix, 0)].astype(np.float32) * (ix >= 0)[:, None]
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


NAMES = [
    'max cos to shown-not-clicked',
    'mean cos to shown-not-clicked',
    'top5 mean cos to not-clicked',
    'max cos to clicked in train feeds',
    'max clicked - max not-clicked',
    'max cos to not-clicked of the LAST train feed',
    'mean cos to last feed (all)',
]
F = np.zeros((len(y), len(NAMES)), np.float32)
has = np.zeros(n, bool)
days = []
for i in range(n):
    u = int(uv[i])
    if u == 0 or u not in pos_of:
        continue
    a, b = pos_of[u]
    feeds = ftr[a:b]
    feeds = feeds[np.argsort(ts_tr[feeds])]
    r = ragged_idx(off_tr[feeds], np.diff(off_tr)[feeds])
    pe = np.asarray(ce_tr[r]).astype(np.int64)
    pt = np.asarray(y_tr[r]) > 0
    lastm = np.repeat(np.arange(len(feeds)), np.diff(off_tr)[feeds]) == len(feeds) - 1
    C = emb(ce_v[off[i] : off[i + 1]].astype(np.int64))
    P = emb(pe)
    S = C @ P.T
    neg = ~pt
    if neg.sum() == 0:
        continue
    Sn = S[:, neg]
    F[off[i] : off[i + 1], 0] = Sn.max(1)
    F[off[i] : off[i + 1], 1] = Sn.mean(1)
    F[off[i] : off[i + 1], 2] = np.sort(Sn, 1)[:, -5:].mean(1)
    F[off[i] : off[i + 1], 3] = S[:, pt].max(1) if pt.any() else 0
    F[off[i] : off[i + 1], 4] = F[off[i] : off[i + 1], 3] - F[off[i] : off[i + 1], 0]
    ln = neg & lastm
    F[off[i] : off[i + 1], 5] = S[:, ln].max(1) if ln.any() else 0
    F[off[i] : off[i + 1], 6] = S[:, lastm].mean(1)
    has[i] = True
    days.append((ts_v[i] - ts_tr[feeds[-1]]) / 86400)
print(
    'val feeds with impression history',
    has.mean(),
    'days since last train feed: pct',
    np.percentile(days, [10, 50, 90]),
    time.time() - t0,
    flush=True,
)
zb = znorm(
    sum(
        znorm(np.load(f'{R}/{r}/val_zs.npy'), off)
        for r in ['J3_joint256_lm4cc_e4', 'K1_joint_lm4cc_e4_s41', 'K3_joint_lm4cc_e4_s43']
    ),
    off,
)
nb = ndcg_flat(zb, y, off)
print(
    f'base: all {nb.mean():.5f} | feeds with impression history {nb[has].mean():.5f} | others {nb[~has].mean():.5f}',
    flush=True,
)
hc = np.repeat(has, M)
for j, nm in enumerate(NAMES):
    fz = znorm(F[:, j], off) * hc
    al = ndcg_flat(F[:, j], y, off)[has].mean()
    out = []
    for a in (-0.2, -0.1, -0.05, 0.05, 0.1, 0.2):
        d = ndcg_flat(zb + a * fz, y, off) - nb
        out.append(f'a={a}: {d[has].mean():+.5f}')
    print(f'{nm:46s} alone(on subset) {al:.4f} | base + a*z, delta on subset: ' + ' '.join(out), flush=True)
print('done', time.time() - t0)
