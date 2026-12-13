import glob, json, sys
import numpy as np, polars as pl

sys.path.insert(0, 're')
NAMES = ['sim_max', 'sim_last', 'sim_cat_max', 'sim_top5', 'cos_ui', 'f1', 'f2', 'f4', 'f5', 'typical']
W = json.load(open('ln/results/wcat/wcat.json'))['R']['w']
w = np.array([W[k] for k in NAMES], np.float32)
COLS = [
    'feed_id',
    'category_id',
    'f1',
    'f2',
    'f4',
    'f5',
    'item_id',
    'item_id__embedding_idx',
    'user_embedding',
    'history__category_id',
    'history__item_id__embedding_idx',
]


def layer(part):
    E = np.memmap(f'data/{part}/item_embeddings/data.memmap', dtype=np.int8, mode='r').reshape(-1, 128)
    df = pl.concat(
        [pl.read_parquet(f, columns=COLS) for f in sorted(glob.glob(f'data/{part}/impressions/*.parquet'))]
    ).sort('feed_id')
    F, I, S = [], [], []
    for r in df.iter_rows(named=True):
        cat = np.asarray(r['category_id'], np.int64)
        ci = np.asarray(r['item_id__embedding_idx'], np.int64)
        hi = np.asarray(r['history__item_id__embedding_idx'], np.int64)
        hc = np.asarray(r['history__category_id'], np.int64)
        ce = np.where(ci[:, None] >= 0, E[np.maximum(ci, 0)].astype(np.float32), 0) / 256.0
        ue = np.asarray(r['user_embedding'], np.float32) / 256.0
        M = len(cat)
        X = np.zeros((M, len(NAMES)), np.float32)
        if len(hi):
            ok = hi >= 0
            he = E[np.maximum(hi, 0)].astype(np.float32) / 256.0
            Sm = ce @ he.T
            Sm[:, ~ok] = -1.0
            X[:, 0] = Sm.max(1)
            X[:, 1] = Sm[:, 0]
            X[:, 2] = np.where(cat[:, None] == hc[None, :], Sm, -1.0).max(1)
            k = min(5, Sm.shape[1])
            X[:, 3] = -np.sort(-Sm, 1)[:, :k].mean(1)
        X[:, 4] = ce @ ue
        for j, nm in enumerate(('f1', 'f2', 'f4', 'f5')):
            X[:, 5 + j] = np.asarray(r[nm], np.float32)
        C = ce @ ce.T
        same = (cat[:, None] == cat[None, :]) & ~np.eye(M, dtype=bool)
        X[:, 9] = np.where(same, C, 0).sum(1) / np.maximum(same.sum(1), 1)
        _, g = np.unique(cat, return_inverse=True)
        G = g.max() + 1
        nG = np.bincount(g, minlength=G).astype(np.float32)[:, None]
        mu = np.zeros((G, X.shape[1]), np.float32)
        np.add.at(mu, g, X)
        mu /= nG
        d = X - mu[g]
        v = np.zeros_like(mu)
        np.add.at(v, g, d * d)
        Z = np.clip(d / (np.sqrt(v / nG) + 1e-4)[g], -6, 6)
        F.append(np.full(M, r['feed_id'], np.int64))
        I.append(np.asarray(r['item_id'], np.int64))
        S.append(Z @ w)
    out = pl.DataFrame(
        {'feed_id': np.concatenate(F), 'item_id': np.concatenate(I), 'score': np.concatenate(S).astype(np.float32)}
    )
    assert out.select(pl.struct('feed_id', 'item_id').n_unique()).item() == out.height
    out.write_parquet(f'deliveries/wcatR/wcatR_{part}.parquet', compression='zstd')
    print(part, out.height, 'rows written', flush=True)


import os

os.makedirs('deliveries/wcatR', exist_ok=True)
for part in ('val', 'test'):
    if not os.path.exists(f'deliveries/wcatR/wcatR_{part}.parquet'):
        layer(part)

import stackjudge as sj
from stackjudge import *
import wrake_alt, fastndcg

KISH = wrake_alt.install(sj)
fn = fastndcg.use(sj)
j10 = member(H + 'e10_results/x/e5j_e10_s80_{}.parquet')
e11j = member(H + 'e11_results/x/e5j_e11_s82_{}.parquet')
LONG = (Mf[code] > 120).astype(float)
S10 = {rg: B[rg] + 0.3 * LAY + 0.05 * j10[rg] + 0.2 * LONG * e11j[rg] for rg in RG}
N10 = {rg: fn(S10[rg]) for rg in RG}
x = zf(col('deliveries/wcatR/wcatR_val.parquet'))
print(
    f'corr of the layer with alt10 (pub): {np.corrcoef(x, zf(S10["pub"]))[0, 1]:.3f}; single NDCG fresh {wm(fn(x), "fresh"):.5f}',
    flush=True,
)
GATES = {'all': np.ones(len(code)), 'long': LONG, 'short': 1 - LONG}
opts = {'nothing': {rg: np.zeros(n) for rg in RG}}
for g, G in GATES.items():
    for lam in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
        opts[f'{g}@{lam}'] = {rg: fn(S10[rg] + lam * G * x) - N10[rg] for rg in RG}
for o in [k for k in opts if k.startswith('all@')]:
    d = opts[o]
    print(
        f'  {o:10s} '
        + ' | '.join(
            f'{rg} {wm(d[rg], rg):+.5f}±{wse(d[rg], rg):.5f} (A {wm(d[rg], rg, dayA):+.5f} / B {wm(d[rg], rg, ~dayA):+.5f}; '
            f'{sum(wm(d[rg], rg, h) > 0 for hh in halves for h in (hh, ~hh))}/6)'
            for rg in RG
        ),
        flush=True,
    )
SIDES = [h for hh in halves for h in (hh, ~hh)]
reads = {rg: [] for rg in RG}
picks = []
for i, sd in enumerate(SIDES):
    k = max(opts, key=lambda o: 0.3 * wm(opts[o]['pub'], 'pub', sd) + 0.7 * wm(opts[o]['priv'], 'priv', sd))
    picks.append(k)
    for rg in RG:
        reads[rg].append(wm(opts[k][rg], rg, SIDES[i ^ 1]))
print(
    'HONEST: '
    + ' | '.join(f'{rg} {np.mean(reads[rg]):+.5f} ({sum(r > 0 for r in reads[rg])}/6)' for rg in RG)
    + f' | picks {picks}',
    flush=True,
)
