import os
import glob
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl
import torch

D = os.environ.get('AVITO_RAW', 'data/competition')
RANDP = os.path.join(os.environ.get('WORK_ROOT', '.'), 'work/ln_assets/rand_p.npz')
WEEKEND = np.array([20702, 20708, 20709, 20715])
FN = [
    'f1_z',
    'f2_z',
    'f3_z',
    'f4_z',
    'f5_z',
    'f5_nan',
    'cos_u',
    'h_max',
    'h_max8',
    'h_newest',
    'h_top3',
    'cat_share',
    'cat_recent',
    'no_vec',
]
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)


def open_emb_memmap(part):
    emb_dir = Path(D) / part / 'item_embeddings'
    with (emb_dir / 'data.meta').open('r', encoding='utf-8') as fh:
        shape = tuple(json.load(fh)['shape'])
    return np.memmap(str(emb_dir / 'data.memmap'), dtype=np.int8, mode='r', shape=shape)


def unit(x):
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def zf(x):
    x = np.asarray(x, np.float64)
    m = np.isfinite(x)
    if not m.any():
        return np.zeros(len(x))
    mu, sd = x[m].mean(), x[m].std()
    return np.where(m, (x - mu) / (sd if sd > 0 else 1.0), 0.0)


def feats_file(args):
    f, selpath = args
    sel = pl.Series(np.load(selpath))
    d = pl.read_parquet(
        f,
        columns=[
            'feed_id',
            'timestamp',
            'user_id',
            'item_id__embedding_idx',
            'category_id',
            'f1',
            'f2',
            'f3',
            'f4',
            'f5',
            'target',
            'user_embedding',
            'history__item_id__embedding_idx',
            'history__category_id',
        ],
    )
    d = d.filter(pl.col('feed_id').cast(pl.Int64).is_in(sel) & (pl.col('category_id').list.len() >= 50))
    if d.height == 0:
        return None
    d = d.with_columns(
        *[pl.col(c).list.eval(pl.element().fill_null(float('nan'))) for c in ('f1', 'f2', 'f3', 'f4', 'f5')],
        pl.col('item_id__embedding_idx').list.eval(pl.element().fill_null(-1)),
        pl.col('history__item_id__embedding_idx').list.eval(pl.element().fill_null(-1)),
        pl.col('history__category_id').list.eval(pl.element().fill_null(0)),
        pl.col('target').list.eval(pl.element().fill_null(0)),
    )
    TT = open_emb_memmap('train')
    Xs, ys, sizes = [], [], []
    R = {
        c: d[c].to_list()
        for c in (
            'item_id__embedding_idx',
            'category_id',
            'f1',
            'f2',
            'f3',
            'f4',
            'f5',
            'target',
            'user_embedding',
            'history__item_id__embedding_idx',
            'history__category_id',
        )
    }
    for i in range(d.height):
        e = np.asarray(R['item_id__embedding_idx'][i], np.int64)
        M = len(e)
        ok = e >= 0
        V = np.zeros((M, 128), np.float32)
        if ok.any():
            u, inv = np.unique(e[ok], return_inverse=True)
            V[ok] = unit(TT[u])[inv]
        he = np.asarray(R['history__item_id__embedding_idx'][i], np.int64)
        hcat = np.asarray(R['history__category_id'][i], np.int64)
        cat = np.asarray(R['category_id'][i], np.int64)
        hv = np.flatnonzero(he >= 0)
        z = np.zeros(M)
        h_max = h_max8 = h_new = h_top3 = z
        if len(hv):
            u, inv = np.unique(he[hv], return_inverse=True)
            C = V @ unit(TT[u])[inv].T
            h_max = C.max(1)
            h8 = hv < 8
            h_max8 = C[:, h8].max(1) if h8.any() else z
            h_new = C[:, 0]
            h_top3 = -np.sort(-C, 1)[:, :3].mean(1)
        H = max(len(hcat), 1)
        same = hcat[None, :] == cat[:, None]
        cat_share = same.sum(1) / H
        first = np.where(same.any(1), same.argmax(1), -1) if len(hcat) else np.full(M, -1)
        cat_recent = np.where(first >= 0, 1.0 / (1.0 + np.maximum(first, 0)), 0.0)
        ue = unit(np.asarray(R['user_embedding'][i], np.float32))
        cos_u = V @ ue
        f5 = np.asarray(R['f5'][i], np.float64)
        X = np.stack(
            [
                zf(R['f1'][i]),
                zf(R['f2'][i]),
                zf(R['f3'][i]),
                zf(R['f4'][i]),
                zf(f5),
                (~np.isfinite(f5)).astype(float),
                cos_u,
                np.where(ok, h_max, 0),
                np.where(ok, h_max8, 0),
                np.where(ok, h_new, 0),
                np.where(ok, h_top3, 0),
                cat_share,
                cat_recent,
                (~ok).astype(float),
            ],
            1,
        )
        Xs.append(X.astype(np.float32))
        ys.append(np.asarray(R['target'][i], np.float32))
        sizes.append(M)
    meta = d.select(
        pl.col('feed_id').cast(pl.Int64), pl.col('user_id').cast(pl.Int64), pl.col('timestamp').cast(pl.Int64)
    )
    return np.concatenate(Xs), np.concatenate(ys), np.array(sizes), meta


def main():
    W = Path(sys.argv[1])
    QUICK = len(sys.argv) > 2 and sys.argv[2] == 'quick'
    W.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(16)
    z = np.load(RANDP)
    sel = z['feed_id'][z['p'] > 0.9].astype(np.int64)
    np.save(W / 'sel_c2.npy', sel)
    files = sorted(glob.glob(f'{D}/train/impressions/*.parquet'))
    if QUICK:
        files = files[::32]
    with get_context('spawn').Pool(20) as pool:
        res = [
            r for r in pool.map(feats_file, [(f, str(W / 'sel_c2.npy')) for f in files], chunksize=2) if r is not None
        ]
    X = np.concatenate([r[0] for r in res])
    y = np.concatenate([r[1] for r in res]).astype(np.float64)
    n = np.concatenate([r[2] for r in res])
    meta = pl.concat([r[3] for r in res])
    del res
    nf, N = len(n), len(y)
    start = np.r_[0, np.cumsum(n)[:-1]]
    fcode = np.repeat(np.arange(nf), n)
    uid, ts, fid = meta['user_id'].to_numpy(), meta['timestamp'].to_numpy(), meta['feed_id'].to_numpy()
    day = (ts + 10800) // 86400
    wk_f = np.isin(day, WEEKEND)
    log(
        f'C2: {nf} random-order train feeds (M >= 50), {N} rows, weekend feeds {wk_f.mean():.3f}, CTR weekend {y[wk_f[fcode]].mean():.4f} '
        f'weekday {y[~wk_f[fcode]].mean():.4f}; feeds per day '
        + ' '.join(f'{d_}:{c}' for d_, c in zip(*np.unique(day, return_counts=True)))
    )
    grp = np.where(uid == 0, -fid, uid)
    ug = np.unique(grp)
    fd = dict(zip(ug.tolist(), np.random.default_rng(2027).integers(0, 5, len(ug)).tolist()))
    fold = np.array([fd[g] for g in grp.tolist()])
    has = np.bincount(fcode, y, minlength=nf) > 0
    cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(int(n.max())) + 2))]
    hour = ((ts + 10800) % 86400) / 3600.0
    wk = wk_f[fcode].astype(np.float32)[:, None]
    hs = np.sin(2 * np.pi * hour / 24)[fcode].astype(np.float32)[:, None]
    hc = np.cos(2 * np.pi * hour / 24)[fcode].astype(np.float32)[:, None]
    steps = 30 if QUICK else 300

    def ndcg_feeds(s):
        oo = np.lexsort((-s, fcode))
        rank = np.empty(N, np.int64)
        rank[oo] = np.arange(N) - start[fcode[oo]]
        dcg = np.bincount(fcode, y / np.log2(rank + 2), minlength=nf)
        k = np.bincount(fcode, y, minlength=nf).astype(int)
        return np.where(k > 0, dcg / np.maximum(cs[k], 1e-12), 1.0)

    def expand_feed_rows(feeds):
        lens = n[feeds]
        total = int(lens.sum())
        if total == 0:
            return np.empty(0, dtype=np.int64)
        base = np.repeat(start[feeds], lens)
        offs = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(lens) - lens, lens)
        return base + offs

    def fit(Xtr, ytr, sizes):
        Xt = torch.from_numpy(Xtr.astype(np.float32))
        mu, sd = Xt.mean(0), Xt.std(0) + 1e-4
        Xt = ((Xt - mu) / sd).clamp(-6, 6)
        c = torch.from_numpy(np.repeat(np.arange(len(sizes)), sizes))
        yt = torch.from_numpy(ytr.astype(np.float32))
        w = torch.zeros(Xt.shape[1], requires_grad=True)
        opt = torch.optim.Adam([w], lr=0.05)
        F = len(sizes)
        npos = torch.zeros(F).index_add_(0, c, yt)
        for _ in range(steps):
            s = Xt @ w
            mx = torch.zeros(F).index_reduce_(0, c, s.detach(), 'amax', include_self=False)
            lse = torch.log(torch.zeros(F).index_add_(0, c, torch.exp(s - mx[c]))) + mx
            loss = -(torch.zeros(F).index_add_(0, c, yt * s) / npos - lse).mean() + 1e-4 * (w**2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return w.detach(), mu, sd

    def probe(Xa):
        oof = np.zeros(N)
        for k in range(5):
            tr = np.flatnonzero((fold != k) & has)
            ho = np.flatnonzero(fold == k)
            rt = expand_feed_rows(tr)
            w, mu, sd = fit(Xa[rt], y[rt], n[tr])
            rh = expand_feed_rows(ho)
            oof[rh] = (((torch.from_numpy(Xa[rh].astype(np.float32)) - mu) / sd).clamp(-6, 6) @ w).numpy()
        return ndcg_feeds(oof)

    base = probe(X)
    log(f'C2 base: weekend {base[wk_f].mean():.5f} weekday {base[~wk_f].mean():.5f}')
    for nm, Xa in (
        ('weekend x inputs', np.concatenate([X, X * wk], 1)),
        ('hour x inputs', np.concatenate([X, X * hs, X * hc], 1)),
        ('both', np.concatenate([X, X * wk, X * hs, X * hc], 1)),
    ):
        r = probe(Xa)
        gw, gd = r[wk_f].mean() - base[wk_f].mean(), r[~wk_f].mean() - base[~wk_f].mean()
        pf = [r[wk_f & (fold == k)].mean() - base[wk_f & (fold == k)].mean() for k in range(5)]
        ok = gw >= 0.0010 and sum(x > 0 for x in pf) >= 4 and gd >= -0.0003
        print(
            f'  {nm:18s} gain weekend {gw:+.5f} weekday {gd:+.5f} | weekend folds '
            + ' '.join(f'{x:+.4f}' for x in pf)
            + f' -> {"PASS" if ok else "not passed"}'
            + ('' if nm == 'weekend x inputs' else ' (reference)'),
            flush=True,
        )
    for i, s in enumerate(FN):
        x = X[:, i].astype(np.float64)
        a, b = ndcg_feeds(x), ndcg_feeds(-x)
        print(
            f'    single {s:11s} weekend {max(a[wk_f].mean(), b[wk_f].mean()):.5f} weekday {max(a[~wk_f].mean(), b[~wk_f].mean()):.5f} '
            f'(sign {"+" if a.mean() >= b.mean() else "-"})'
        )
    log('done')


if __name__ == '__main__':
    main()
