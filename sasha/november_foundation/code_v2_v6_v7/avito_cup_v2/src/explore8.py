"""Prototype: collaborative expansion of the user's history (items other users visited next to the user's items),
similarity of candidates to the expanded set by raw embeddings. Val only; checks the marginal value on top of P2."""

import numpy as np, time, os
from cup import load_part, ndcg_flat, ragged_idx, open_emb
from blend import znorm

D = './tmp/cup2/data'
O = './tmp/cup2/covis'
NI = 1 << 27
t0 = time.time()
mp = f'{O}/emb_of_item.npy'
if not os.path.exists(mp):
    m = np.full(NI, -1, np.int32)
    for p in ['train', 'val', 'test']:
        for a, b in [('c_item', 'c_emb'), ('h_item', 'h_emb')]:
            it = np.load(f'{D}/{p}/{a}.npy', mmap_mode='r')
            em = np.load(f'{D}/{p}/{b}.npy', mmap_mode='r')
            for s in range(0, len(it), 50_000_000):
                i = np.asarray(it[s : s + 50_000_000])
                e = np.asarray(em[s : s + 50_000_000])
                ok = e >= 0
                m[i[ok]] = e[ok]
    np.save(mp, m)
emb_of = np.load(mp, mmap_mode='r')
print('emb map', time.time() - t0, flush=True)
E = open_emb(D)
TAB = {h: {k: np.load(f'{O}/h{h}_{k}.npy', mmap_mode='r') for k in ('indptr', 'cols', 'vals', 'st')} for h in (0, 1)}


def user_half(uid):
    return ((uid.astype(np.uint64) * np.uint64(2654435761)) >> np.uint64(11)).astype(np.int64) & 1


v = load_part(D, 'val')
off = v['c_off']
hoff = v['h_off']
y = np.asarray(v['c_target'])
ci_all = np.load(f'{D}/val/c_item.npy')
hi_all = np.load(f'{D}/val/h_item.npy')
ce_all = np.asarray(v['c_emb'])
n = len(off) - 1
K = 64
F = np.zeros((len(y), 5), np.float32)
cov = 0
for i in range(n):
    uid = int(v['user_id'][i])
    half = (1 - int(user_half(np.array([uid]))[0])) if uid != 0 else int(v['feed_id'][i]) & 1
    T = TAB[half]
    h = hi_all[hoff[i] : hoff[i + 1]].astype(np.int64)
    if len(h) == 0:
        continue
    hu, first = np.unique(h, return_index=True)  # first = most recent position of the item
    st_ = np.asarray(T['indptr'][hu])
    ln = np.asarray(T['indptr'][hu + 1]) - st_
    if ln.sum() == 0:
        continue
    e = ragged_idx(st_, ln)
    nb = np.asarray(T['cols'][e]).astype(np.int64)
    w = np.asarray(T['vals'][e])
    src = np.repeat(np.arange(len(hu)), ln)
    wn = w / np.sqrt(np.asarray(T['st'][hu])[src] * np.asarray(T['st'][nb]) + 1e-6) / (1 + first[src] / 32.0)
    ub, inv = np.unique(nb, return_inverse=True)
    sc = np.bincount(inv, wn, len(ub))
    keep = ~np.isin(ub, hu)
    ub = ub[keep]
    sc = sc[keep]
    er = np.asarray(emb_of[ub])
    ok = er >= 0
    ub = ub[ok]
    sc = sc[ok]
    er = er[ok]
    if len(ub) == 0:
        continue
    top = np.argsort(-sc)[:K]
    X = E[er[top]].astype(np.float32) / 256.0
    s = sc[top]
    c = ce_all[off[i] : off[i + 1]]
    C = E[np.maximum(c, 0)].astype(np.float32) / 256.0 * (c >= 0)[:, None]
    S = C @ X.T
    F[off[i] : off[i + 1], 0] = S.max(1)
    F[off[i] : off[i + 1], 1] = (S * s).sum(1) / s.sum()
    F[off[i] : off[i + 1], 2] = (S * s).max(1)
    F[off[i] : off[i + 1], 3] = np.sort(S, 1)[:, -5:].mean(1)
    F[off[i] : off[i + 1], 4] = S.mean(1)
    cov += 1
print('feeds with expansion', cov / n, time.time() - t0)
z = znorm(np.load('./tmp/cup2/runs/P2_joint256_lm2/val_zs.npy'), off)
base = ndcg_flat(z, y, off).mean()
print('P2', base)
names = ['max cos to expansion', 'weighted mean cos', 'max weighted cos', 'top5 mean cos', 'mean cos']
for j in range(5):
    fz = znorm(F[:, j], off)
    print(
        f'{names[j]:24s} alone {ndcg_flat(F[:, j], y, off).mean():.4f} | P2 + a*z: '
        + ' '.join(f'a={a}: {ndcg_flat(z + a * fz, y, off).mean() - base:+.5f}' for a in (0.03, 0.06, 0.12, 0.25))
    )
np.save('./tmp/cup2/covis/val_exp_feats.npy', F)
