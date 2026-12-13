import glob, json, sys
import numpy as np, polars as pl
from multiprocessing import Pool

DATA, PART, WJ, OUT = sys.argv[1:5]
NAMES = ['sim_max', 'sim_last', 'sim_cat_max', 'sim_top5', 'cos_ui', 'f1', 'f2', 'f4', 'f5', 'typical']
W = json.load(open(WJ))['R']['w']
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


def one(path):
    E = np.memmap(f'{DATA}/{PART}/item_embeddings/data.memmap', dtype=np.int8, mode='r').reshape(-1, 128)
    df = pl.read_parquet(path, columns=COLS)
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
    return np.concatenate(F), np.concatenate(I), np.concatenate(S).astype(np.float32)


if __name__ == '__main__':
    files = sorted(glob.glob(f'{DATA}/{PART}/impressions/*.parquet'))
    with Pool(24) as p:
        res = p.map(one, files)
    out = pl.DataFrame(
        {
            'feed_id': np.concatenate([r[0] for r in res]),
            'item_id': np.concatenate([r[1] for r in res]),
            'score': np.concatenate([r[2] for r in res]),
        }
    )
    assert out.select(pl.struct('feed_id', 'item_id').n_unique()).item() == out.height
    out.write_parquet(OUT, compression='zstd')
    print(PART, out.height, 'rows', flush=True)
