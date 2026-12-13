from __future__ import annotations

import glob
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / 'r6_prelim_work/store'
DATA = ROOT / 'data'
OUT = ROOT / 're'
NAMES = ['zf1', 'zf2', 'zf3', 'zf4', 'zf5', 'zcos_u', 'dup90', 'catshare', 'hcat', 'trn_imp', 'cold', 'logM', 'logH']


def zfeed(code: np.ndarray, x: np.ndarray) -> np.ndarray:
    n = code.max() + 1
    cnt = np.bincount(code, minlength=n).astype(np.float64)
    s1 = np.bincount(code, x, minlength=n)
    s2 = np.bincount(code, x * x, minlength=n)
    mu = s1 / np.maximum(cnt, 1)
    sd = np.sqrt(np.maximum(s2 / np.maximum(cnt, 1) - mu * mu, 0.0))
    return np.where(sd[code] > 1e-9, (x - mu[code]) / np.maximum(sd[code], 1e-9), 0.0)


def load_part(part: str):
    with np.load(STORE / f'{part}/feeds.npz') as f:
        fid, coff, hoff, uemb = f['feed_id'], f['c_off'], f['h_off'], f['uemb']
    with np.load(STORE / f'{part}/cand.npz') as c:
        item, eidx, cat, ff = c['item'], c['eidx'], c['cat'], c['f']
    return fid, coff, hoff, uemb, item, eidx, cat, ff


LAST_DAY = 20715
KEEP = {'fresh': LAST_DAY, 'k4': LAST_DAY - 4, 'k7': LAST_DAY - 7}


def train_impressions(items_needed: np.ndarray) -> dict[str, np.ndarray]:
    """# train impressions for each id in items_needed (sorted unique), per aging regime."""
    cnt = {k: np.zeros(len(items_needed), dtype=np.int64) for k in KEEP}
    files = sorted(glob.glob(str(DATA / 'train/impressions/part-*.parquet')))
    t0 = time.time()
    for i, fp in enumerate(files):
        d = pl.read_parquet(fp, columns=['timestamp', 'item_id']).explode('item_id')
        it = d['item_id'].to_numpy()
        day = (d['timestamp'].to_numpy().astype(np.int64) + 3 * 3600) // 86400
        pos = np.searchsorted(items_needed, it)
        pos = np.clip(pos, 0, len(items_needed) - 1)
        hit = items_needed[pos] == it
        for k, last in KEEP.items():
            m = hit & (day <= last)
            cnt[k] += np.bincount(pos[m], minlength=len(items_needed))
        if i % 64 == 0:
            print(f'  train part {i}/{len(files)} {time.time() - t0:.0f}s', flush=True)
    return cnt


def hist_cat_share(part: str, fid: np.ndarray, coff: np.ndarray, cat: np.ndarray) -> np.ndarray:
    files = sorted(glob.glob(str(DATA / f'{part}/impressions/part-*.parquet')))
    h = pl.concat([pl.read_parquet(fp, columns=['feed_id', 'history__category_id']) for fp in files])
    order = {int(f): i for i, f in enumerate(fid)}
    out = np.zeros(len(cat), dtype=np.float32)
    for f, hc in zip(h['feed_id'].to_list(), h['history__category_id'].to_list()):
        i = order[int(f)]
        a, b = coff[i], coff[i + 1]
        if not hc:
            continue
        hcnt = np.bincount(np.asarray(hc, dtype=np.int64), minlength=64).astype(np.float32) / len(hc)
        out[a:b] = hcnt[cat[a:b].astype(np.int64)]
    return out


def build(part: str, trn_cnt_lookup) -> np.ndarray:
    t0 = time.time()
    fid, coff, hoff, uemb, item, eidx, cat, ff = load_part(part)
    M = np.diff(coff)
    H = np.diff(hoff)
    code = np.repeat(np.arange(len(fid)), M)
    meta = json.loads((DATA / f'{part}/item_embeddings/data.meta').read_text())
    emb = np.memmap(DATA / f'{part}/item_embeddings/data.memmap', dtype=np.int8, mode='r', shape=tuple(meta['shape']))

    ctx = np.zeros((len(item), len(NAMES)), dtype=np.float32)
    for j in range(5):
        ctx[:, j] = zfeed(code, ff[:, j].astype(np.float64))
    u = uemb.astype(np.float32)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6)
    cos_u = np.zeros(len(item), dtype=np.float64)
    dup = np.zeros(len(item), dtype=np.float32)
    catshare = np.zeros(len(item), dtype=np.float32)
    for i in range(len(fid)):
        a, b = coff[i], coff[i + 1]
        e = eidx[a:b]
        ok = e >= 0
        E = np.zeros((b - a, 128), dtype=np.float32)
        if ok.any():
            E[ok] = emb[np.sort(e[ok])][np.argsort(np.argsort(e[ok]))].astype(np.float32)
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-6)
        cos_u[a:b] = E @ u[i]
        S = E @ E.T
        dup[a:b] = np.log1p(((S > 0.90).sum(1) - 1).clip(0))
        c = cat[a:b].astype(np.int64)
        catshare[a:b] = np.bincount(c, minlength=64)[c] / (b - a)
    ctx[:, 5] = zfeed(code, cos_u)
    ctx[:, 6] = dup
    ctx[:, 7] = catshare
    print(f'  {part}: emb/dup done {time.time() - t0:.0f}s', flush=True)
    ctx[:, 8] = hist_cat_share(part, fid, coff, cat)
    tc = trn_cnt_lookup(item)
    ctx[:, 9] = np.log1p(tc) / 5.0
    ctx[:, 10] = (tc == 0).astype(np.float32)
    ctx[:, 11] = np.repeat(np.log1p(M) / 5.0, M)
    ctx[:, 12] = np.repeat(np.log1p(H) / 5.0, M)
    ctx = np.nan_to_num(ctx, nan=0.0, posinf=0.0, neginf=0.0)
    print(f'  {part}: done {time.time() - t0:.0f}s; mean {np.round(ctx.mean(0), 3)}', flush=True)
    return ctx


def main():
    items = []
    for part in ('val', 'test'):
        with np.load(STORE / f'{part}/cand.npz') as c:
            items.append(c['item'])
    need = np.unique(np.concatenate(items))
    print(f'unique val+test candidate items: {len(need)}', flush=True)
    cache = OUT / 'r85_trn_imp.npz'
    if cache.exists():
        z = np.load(cache)
        assert np.array_equal(z['items'], need)
        cnt = {k: z[k] for k in KEEP}
    else:
        cnt = train_impressions(need)
        np.savez(cache, items=need, **cnt)

    for part in ('val', 'test'):
        ctx = build(part, lambda it: cnt['fresh'][np.searchsorted(need, it)])
        np.save(OUT / f'r85_ctx_{part}.npy', ctx)
        print(f'cold share {part}: {ctx[:, 10].mean():.3f}', flush=True)
        if part == 'val':
            with np.load(STORE / 'val/cand.npz') as c:
                it = c['item']
            for k in ('k4', 'k7'):
                tc = cnt[k][np.searchsorted(need, it)]
                ck = ctx.copy()
                ck[:, 9] = np.log1p(tc) / 5.0
                ck[:, 10] = (tc == 0).astype(np.float32)
                np.save(OUT / f'r85_ctx_val_{k}.npy', ck)
                print(f'cold share val_{k}: {ck[:, 10].mean():.3f}', flush=True)


if __name__ == '__main__':
    main()
