from __future__ import annotations

import glob
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
STORE = ROOT / 'r6_prelim_work/store'
OUT = ROOT / 'deliveries/codectr'
LAST = 20715
KEEP = {'val': LAST, 'val_k4': LAST - 4, 'val_k7': LAST - 7}


def table(part):
    meta = json.loads((DATA / f'{part}/item_embeddings/data.meta').read_text())
    return np.memmap(DATA / f'{part}/item_embeddings/data.memmap', dtype=np.int8, mode='r', shape=tuple(meta['shape']))


def norm(x):
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def kmeans(X, K, iters=12, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), K, replace=False)].copy()
    for _ in range(iters):
        a = assign(X, C)
        S = np.zeros_like(C)
        np.add.at(S, a, X)
        cnt = np.bincount(a, minlength=K)
        empty = cnt == 0
        S[~empty] /= cnt[~empty, None]
        S[empty] = X[rng.choice(len(X), empty.sum(), replace=False)]
        C = S / np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-6)
    return C


def assign(X, C, bs=65536):
    out = np.empty(len(X), dtype=np.int32)
    for a in range(0, len(X), bs):
        out[a : a + bs] = np.argmax(X[a : a + bs] @ C.T, axis=1)
    return out


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    rp = pl.read_parquet(ROOT / 'analysis/cache/train_rand_p.parquet').filter(pl.col('p') > 0.5)['feed_id']
    eid, tg, dy = [], [], []
    for fp in sorted(glob.glob(str(DATA / 'train/impressions/part-*.parquet'))):
        d = pl.read_parquet(fp, columns=['feed_id', 'timestamp', 'item_id__embedding_idx', 'target']).filter(
            pl.col('feed_id').is_in(rp)
        )
        day = (d['timestamp'].to_numpy().astype(np.int64) + 3 * 3600) // 86400
        m = d['item_id__embedding_idx'].list.len().to_numpy()
        e = d.explode('item_id__embedding_idx')['item_id__embedding_idx'].to_numpy()
        t = d.select(pl.col('target').explode())['target'].to_numpy()
        eid.append(e.astype(np.int64))
        tg.append(t.astype(np.int8))
        dy.append(np.repeat(day, m).astype(np.int16))
    eid, tg, dy = np.concatenate(eid), np.concatenate(tg), np.concatenate(dy)
    print(f'randomized train rows {len(eid)} ctr {tg.mean():.4f} {time.time() - t0:.0f}s', flush=True)

    samp = []
    rng = np.random.default_rng(88)
    for part in ('val', 'test'):
        with np.load(STORE / f'{part}/cand.npz') as c:
            e = c['eidx']
        e = np.unique(e[e >= 0])
        samp.append(norm(table(part)[np.sort(rng.choice(e, 200000, replace=False))]))
    S = np.concatenate(samp)
    C256 = kmeans(S, 256, seed=1)
    C4k = kmeans(S, 4096, iters=8, seed=2)
    print(f'kmeans done {time.time() - t0:.0f}s', flush=True)

    U, inv = np.unique(eid, return_inverse=True)
    ok_u = U >= 0
    c256_u = np.full(len(U), -1, np.int32)
    c4k_u = np.full(len(U), -1, np.int32)
    emb = table('train')
    chunk = 1 << 20
    for a in range(0, emb.shape[0], chunk):
        b = min(a + chunk, emb.shape[0])
        lo, hi = np.searchsorted(U, [a, b])
        if hi > lo:
            X = norm(np.asarray(emb[a:b])[U[lo:hi] - a])
            c256_u[lo:hi] = assign(X, C256)
            c4k_u[lo:hi] = assign(X, C4k)
        if (a // chunk) % 10 == 0:
            print(f'  train codes {b}/{emb.shape[0]} {time.time() - t0:.0f}s', flush=True)
    c256, c4k = c256_u[inv], c4k_u[inv]
    has = c256 >= 0

    for part in ('val', 'test'):
        with np.load(STORE / f'{part}/feeds.npz') as f:
            fid, coff = f['feed_id'], f['c_off']
        with np.load(STORE / f'{part}/cand.npz') as c:
            item, e = c['item'], c['eidx']
        X = np.zeros((len(e), 128), np.float32)
        okc = e >= 0
        X[okc] = norm(table(part)[e[okc]])
        q256, q4k = assign(X, C256), assign(X, C4k)
        regs = KEEP if part == 'val' else {'test': LAST}
        for suf, last in regs.items():
            m = has & (dy <= last)
            n256 = np.bincount(c256[m], minlength=256)
            k256 = np.bincount(c256[m], weights=tg[m], minlength=256)
            n4k = np.bincount(c4k[m], minlength=4096)
            k4k = np.bincount(c4k[m], weights=tg[m], minlength=4096)
            p0 = tg[m].mean()
            p256 = (k256 + 200 * p0) / (n256 + 200)
            p4k = (k4k + 50 * p256[np.argmax(C4k @ C256.T, axis=1)]) / (n4k + 50)
            s = np.log(np.where(okc, p4k[q4k], p0))
            pl.DataFrame({'feed_id': np.repeat(fid, np.diff(coff)), 'item_id': item, 'score': s}).write_parquet(
                OUT / f'codectr_{suf}.parquet'
            )
            print(f'  {part} {suf}: rows {m.sum()} p0 {p0:.4f} score sd {s.std():.3f}', flush=True)
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
