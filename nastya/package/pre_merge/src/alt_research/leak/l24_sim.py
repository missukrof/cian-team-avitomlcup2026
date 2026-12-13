import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl

import l5_incr as L5
from lib import ndcg_feed, load
from l19_helpers import logit_t

V, y, code = L5.V, L5.y, L5.code
nf = len(V['M'])
n = len(y)
z = L5.base['k7']
npos = np.bincount(code, weights=y, minlength=nf)
sc = L5.scored


def intercepts(a, target):
    """per-feed b so that sum sigmoid(a z + b) = target (Newton)."""
    b = np.log(target / np.bincount(code, minlength=nf))
    for _ in range(30):
        p = 1 / (1 + np.exp(-(a * z + b[code])))
        f = np.bincount(code, p, nf) - target
        d = np.bincount(code, p * (1 - p), nf)
        b -= f / np.maximum(d, 1e-9)
    return b


best = None
for a in (0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 2.0):
    b = intercepts(a, npos)
    p = 1 / (1 + np.exp(-(a * z + b[code])))
    ll = np.sum(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
    print(f'slope {a}: loglik {ll:.1f}')
    if best is None or ll > best[1]:
        best = (a, ll)
a0 = best[0]
print('fitted slope', a0)
rng = np.random.default_rng(0)
real = ndcg_feed(code, y, z)[sc].mean()


def simulate(a_model, reps=3):
    b = intercepts(a_model, npos)
    p = 1 / (1 + np.exp(-(a_model * z + b[code])))
    out = []
    for r in range(reps):
        ys = (rng.random(n) < p).astype(np.int64)

        for _ in range(50):
            k = np.bincount(code, ys, nf) == 0
            if not k.any():
                break
            m = k[code]
            ys[m] = (rng.random(m.sum()) < p[m]).astype(np.int64)
        out.append(ndcg_feed(code, ys, z)[sc].mean())
    return np.mean(out)


print(f'real NDCG (scored, k7 base) {real:.5f}; simulated with calibrated truth (slope {a0}) {simulate(a0):.5f}')
for a in (1.2 * a0, 1.4 * a0, 1.6 * a0, 2.0 * a0):
    print(f'   if clicks followed the base {a / a0:.1f}x more sharply: NDCG {simulate(a):.5f}')


E = np.memmap('/ephemeral/avito_v3/competition/val/item_embeddings/data.memmap', dtype=np.int8, mode='r').reshape(
    -1, 128
)
S22 = np.load(os.path.join(os.environ.get('LEAK_CACHE', 'cache'), 'l22_seed.npz'))
seed_pos = S22['seed_pos']
has = seed_pos >= 0
hrep = np.zeros(n)
hdepth = np.zeros(n)
for i in range(nf):
    a, b = V['coff'][i], V['coff'][i + 1]
    ha, hb = V['hoff'][i], V['hoff'][i + 1]
    if hb == ha:
        continue
    sp = seed_pos[a:b]
    ok = sp >= 0
    if not ok.any():
        continue
    hit = V['h_item'][ha:hb]
    hty = V['h_type'][ha:hb]
    seeds = hit[sp[ok]]
    for k, (row, s) in enumerate(zip(np.flatnonzero(ok), seeds)):
        m = hit == s
        hrep[a + row] = m.sum()
        hdepth[a + row] = len(np.unique(hty[m]))

streak = np.zeros(n)
for i in range(nf):
    ha, hb = V['hoff'][i], V['hoff'][i + 1]
    if hb == ha:
        continue
    hc = V['h_cat'][ha:hb]
    c0 = hc[0]
    L = np.argmax(hc != c0) if (hc != c0).any() else len(hc)
    a, b = V['coff'][i], V['coff'][i + 1]
    streak[a:b] = np.where(V['cat'][a:b] == c0, L, 0)

T = load('test')
vb = E[np.maximum(V['eidx'], 0)]
hsh = pl.Series(vb.view(np.dtype((np.void, 128)))).hash().to_numpy() if False else None
h64 = (vb.astype(np.int64) * (np.arange(128, dtype=np.int64) * 2654435761 % 1000003)[None, :]).sum(1)
dfh = pl.DataFrame({'h': h64, 'it': V['item'].astype(np.int64)})
rep = dfh.unique().group_by('h').agg(pl.col('it').n_unique().alias('k'))
repk = dfh.join(rep, on='h', how='left')['k'].to_numpy()
degenerate = (np.abs(vb).astype(np.int32).sum(1) < 300) | (V['eidx'] < 0)
print(
    'seed repeat count:',
    {
        k: (int((has & (hrep == k)).sum()), round(float(y[has & (hrep == k)].mean()), 4))
        for k in (1, 2, 3, 4)
        if (has & (hrep == k)).sum() > 1000
    },
    '>=5',
    round(float(y[has & (hrep >= 5)].mean()), 4),
)
print(
    'seed engagement depth:',
    {
        k: (int((has & (hdepth == k)).sum()), round(float(y[has & (hdepth == k)].mean()), 4))
        for k in (1, 2, 3, 4, 5)
        if (has & (hdepth == k)).sum() > 1000
    },
)
print(
    'streak in candidate category:',
    {
        k: round(float(y[(streak >= lo) & (streak < hi)].mean()), 4)
        for k, (lo, hi) in {'0': (0, 1), '1': (1, 2), '2-4': (2, 5), '5-19': (5, 20), '20+': (20, 999)}.items()
    },
)
print(
    'exact-vector reposts (distinct item ids with identical vector):',
    {k: (int((repk == k).sum()), round(float(y[repk == k].mean()), 4)) for k in (1, 2, 3) if (repk == k).sum() > 500},
    '>=4',
    int((repk >= 4).sum()),
    round(float(y[repk >= 4].mean()), 4) if (repk >= 4).any() else None,
)
print('degenerate vectors:', int(degenerate.sum()), round(float(y[degenerate].mean()), 4) if degenerate.any() else None)
L5.W = (-0.1, -0.05, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.05, 0.1)
for k, x in {
    'seed repeat log': np.log1p(hrep),
    'seed depth': hdepth,
    'streak log': np.log1p(streak),
    'reposts log': np.log(np.maximum(repk, 1)),
}.items():
    t, _ = logit_t(z, y, L5.zfeed(x))
    print(f'{k:>18s} residual t {t:+6.2f}', flush=True)
    if abs(t) > 2.5:
        L5.honest(k, L5.zfeed(x))
