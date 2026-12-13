from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
OUT = ROOT / 'deliveries/cgbdt'
COLS = [
    'feed_id',
    'user_id',
    'category_id',
    'f1',
    'f2',
    'f3',
    'f4',
    'f5',
    'item_id__embedding_idx',
    'user_embedding',
    'history__category_id',
    'history__event_type',
    'history__item_id__embedding_idx',
]
NAMES = (
    ['f1', 'f2', 'f3', 'f4', 'f5']
    + [f'zf{i}' for i in range(1, 6)]
    + [f'zcf{i}' for i in range(1, 6)]
    + [
        'cat',
        'catshare',
        'hcat',
        'hcat10',
        'cos_u',
        'zcos_u',
        'hmax',
        'hmax10',
        'hmean',
        'htop3',
        'hcent',
        'hargmax',
        'zhmax',
    ]
    + [f'hmax_t{t}' for t in range(1, 11)]
    + ['dup80', 'dup90', 'ccent', 'logM', 'logH', 'anon', 'noemb']
)


def emb_table(part: str) -> np.memmap:
    meta = json.loads((DATA / f'{part}/item_embeddings/data.meta').read_text())
    return np.memmap(DATA / f'{part}/item_embeddings/data.memmap', dtype=np.int8, mode='r', shape=tuple(meta['shape']))


HCAP = 64


class Compact:
    """Rows of a (slow, USB) memmap gathered by one sequential pass."""

    def __init__(self, emb: np.memmap, need: np.ndarray, chunk: int = 1 << 20):
        self.U = np.unique(need[need >= 0])
        self.T = np.zeros((len(self.U), 128), dtype=np.int8)
        t0 = time.time()
        for a in range(0, emb.shape[0], chunk):
            b = min(a + chunk, emb.shape[0])
            lo, hi = np.searchsorted(self.U, [a, b])
            if hi > lo:
                blk = np.asarray(emb[a:b])
                self.T[lo:hi] = blk[self.U[lo:hi] - a]
            if (a // chunk) % 10 == 0:
                print(f'    compact {b}/{emb.shape[0]} {time.time() - t0:.0f}s', flush=True)

    def __getitem__(self, u):
        return self.T[np.searchsorted(self.U, u)]


def fetch(emb, idx: np.ndarray) -> np.ndarray:
    out = np.zeros((len(idx), 128), dtype=np.float32)
    ok = idx >= 0
    if ok.any():
        u, inv = np.unique(idx[ok], return_inverse=True)
        out[ok] = emb[u].astype(np.float32)[inv]
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)
    return out


def z(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


def feed_features(row: dict, emb: np.memmap) -> np.ndarray:
    cat = np.asarray(row['category_id'], dtype=np.int64)
    M = len(cat)
    F = np.column_stack([np.asarray(row[f'f{i}'], dtype=np.float32) for i in range(1, 6)])
    E = fetch(emb, np.asarray(row['item_id__embedding_idx'], dtype=np.int64))
    hidx = np.asarray(row['history__item_id__embedding_idx'], dtype=np.int64)[:HCAP]
    hcat = np.asarray(row['history__category_id'], dtype=np.int64)[:HCAP]
    htyp = np.asarray(row['history__event_type'], dtype=np.int64)[:HCAP]
    H = len(hidx)
    u = np.asarray(row['user_embedding'], dtype=np.float32)
    u /= max(np.linalg.norm(u), 1e-6)
    X = np.zeros((M, len(NAMES)), dtype=np.float32)
    X[:, 0:5] = F
    X[:, 5:10] = np.column_stack([z(F[:, j]) for j in range(5)])
    for c in np.unique(cat):
        m = cat == c
        if m.sum() > 1:
            X[m, 10:15] = np.column_stack([z(F[m, j]) for j in range(5)])
    X[:, 15] = cat
    X[:, 16] = np.bincount(cat, minlength=64)[cat] / M
    if H:
        X[:, 17] = np.bincount(hcat, minlength=64)[cat] / H
        h10 = hcat[:10]
        X[:, 18] = np.bincount(h10, minlength=64)[cat] / len(h10)
    cu = E @ u
    X[:, 19], X[:, 20] = cu, z(cu)
    if H:
        HE = fetch(emb, hidx)
        S = E @ HE.T
        X[:, 21] = S.max(1)
        X[:, 22] = S[:, :10].max(1)
        X[:, 23] = S.mean(1)
        k = min(3, H)
        X[:, 24] = -np.sort(-S, axis=1)[:, :k].mean(1)
        cen = HE.mean(0)
        X[:, 25] = E @ (cen / max(np.linalg.norm(cen), 1e-6))
        X[:, 26] = S.argmax(1) / H
        X[:, 27] = z(X[:, 21])
        for t in range(1, 11):
            m = htyp == t
            X[:, 27 + t] = S[:, m].max(1) if m.any() else -1.0
    else:
        X[:, 21:38] = -1.0
    C = E @ E.T
    X[:, 38] = np.log1p(((C > 0.8).sum(1) - 1).clip(0))
    X[:, 39] = np.log1p(((C > 0.9).sum(1) - 1).clip(0))
    cc = E.mean(0)
    X[:, 40] = E @ (cc / max(np.linalg.norm(cc), 1e-6))
    X[:, 41] = np.log1p(M)
    X[:, 42] = np.log1p(H)
    X[:, 43] = float(row['user_id'] == 0)
    X[:, 44] = (np.asarray(row['item_id__embedding_idx']) < 0).astype(np.float32)
    return X


def build_part(part: str, feed_filter=None, quota: int | None = None, extra_cols=()):
    emb = emb_table(part)
    files = sorted(glob.glob(str(DATA / f'{part}/impressions/part-*.parquet')))
    Xs, ys, groups, keys = [], [], [], []
    n = 0
    t0 = time.time()
    rows = []
    for fp in files:
        d = pl.read_parquet(fp, columns=COLS + list(extra_cols))
        if feed_filter is not None:
            d = feed_filter(d)
        for row in d.iter_rows(named=True):
            row['history__item_id__embedding_idx'] = row['history__item_id__embedding_idx'][:HCAP]
            rows.append(row)
            if quota and len(rows) >= quota:
                break
        if quota and len(rows) >= quota:
            break
    print(f'  {part}: {len(rows)} feeds read {time.time() - t0:.0f}s', flush=True)
    if part == 'train':
        need = np.concatenate(
            [
                np.asarray(r['item_id__embedding_idx'] + r['history__item_id__embedding_idx'], dtype=np.int64)
                for r in rows
            ]
        )
        emb = Compact(emb, need)
    for row in rows:
        if True:
            X = feed_features(row, emb)
            Xs.append(X)
            groups.append(len(X))
            ys.append(np.asarray(row['target'], dtype=np.float32) if 'target' in row else np.zeros(len(X), np.float32))
            keys.append(
                np.column_stack([np.full(len(X), row['feed_id'], np.int64), np.asarray(row['item_id'], dtype=np.int64)])
                if 'item_id' in row
                else None
            )
            n += 1
            if n % 20000 == 0:
                print(f'  {part}: {n} feeds {time.time() - t0:.0f}s', flush=True)
    return (
        np.concatenate(Xs),
        np.concatenate(ys),
        np.asarray(groups),
        (np.concatenate(keys) if keys[0] is not None else None),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-train', type=int, default=120000)
    args = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rp = pl.read_parquet(ROOT / 'analysis/cache/train_rand_p.parquet').filter(pl.col('p') > 0.5)
    rand_ids = rp['feed_id']
    print(f'randomized train feeds (p > .5): {len(rand_ids)}', flush=True)

    def filt(d):
        d = d.filter(pl.col('feed_id').is_in(rand_ids))
        return d.filter(pl.col('target').list.sum() > 0)

    cache = OUT / 'train_feats.npz'
    if cache.exists():
        zc = np.load(cache)
        Xtr, ytr, gtr = zc['X'], zc['y'], zc['g']
    else:
        Xtr, ytr, gtr, _ = build_part('train', filt, args.n_train, extra_cols=('target',))
        np.savez(cache, X=Xtr, y=ytr, g=gtr)
    print(f'train rows {len(Xtr)} feeds {len(gtr)} pos rate {ytr.mean():.4f} {time.time() - t0:.0f}s', flush=True)

    nf = len(gtr)
    rng = np.random.default_rng(87)
    hold = rng.random(nf) < 0.1
    gb = np.repeat(hold, gtr)
    cat_idx = [NAMES.index('cat')]
    dtr = lgb.Dataset(Xtr[~gb], ytr[~gb], group=gtr[~hold], feature_name=NAMES, categorical_feature=cat_idx)
    dho = lgb.Dataset(Xtr[gb], ytr[gb], group=gtr[hold], reference=dtr)
    params = dict(
        objective='lambdarank',
        metric='ndcg',
        eval_at=[200],
        learning_rate=0.05,
        num_leaves=63,
        min_data_in_leaf=200,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=10.0,
        lambdarank_truncation_level=200,
        verbose=-1,
        num_threads=8,
        seed=87,
    )
    bst = lgb.train(params, dtr, 3000, valid_sets=[dho], callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])
    bst.save_model(str(OUT / 'cgbdt.txt'))
    imp = sorted(zip(bst.feature_importance('gain'), NAMES), reverse=True)[:15]
    print('top gain:', [(n, round(g / 1e3)) for g, n in imp], flush=True)

    for part in ('val', 'test'):
        X, y, g, keys = build_part(part, extra_cols=('item_id',) + (('target',) if part == 'val' else ()))
        s = bst.predict(X, num_iteration=bst.best_iteration)
        df = pl.DataFrame({'feed_id': keys[:, 0], 'item_id': keys[:, 1], 'score': s})
        if part == 'val':
            for suf in ('val', 'val_k4', 'val_k7'):
                df.write_parquet(OUT / f'cgbdt_{suf}.parquet')
            code = np.repeat(np.arange(len(g)), g)
            print(f'val rows {len(s)}', flush=True)
        else:
            df.write_parquet(OUT / 'cgbdt_test.parquet')
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
