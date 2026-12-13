import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

feats, data = Path(sys.argv[1]), Path(sys.argv[2])
names = json.loads((feats / 'names.json').read_text())
z = np.load(feats / 'rows_val.npz')
fid, iid = z['feed_id'].astype(np.int64), z['item_id'].astype(np.int64)
new = np.r_[True, fid[1:] != fid[:-1]]
code = np.cumsum(new) - 1
start = np.flatnonzero(new)
n = np.diff(np.r_[start, len(fid)])
imp = pl.concat(
    [
        pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'target'])
        for f in sorted((data / 'val' / 'impressions').glob('*.parquet'))
    ]
)
lab = (
    imp.select('feed_id', 'item_id', 'target')
    .explode('item_id', 'target')
    .with_columns(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col('target').cast(pl.Float64))
)
y = (
    pl.DataFrame({'feed_id': fid, 'item_id': iid})
    .with_row_index('_r')
    .join(lab, on=['feed_id', 'item_id'], how='left')
    .sort('_r')['target']
    .to_numpy()
    .astype(np.float64)
)
fe = pl.DataFrame({'feed_id': fid[start]}).join(
    imp.select(pl.col('feed_id').cast(pl.Int64), pl.col('user_id').cast(pl.Int64), pl.col('timestamp').cast(pl.Int64)),
    on='feed_id',
    how='left',
)
uid, ts = fe['user_id'].to_numpy(), fe['timestamp'].to_numpy()
o = np.lexsort((ts, uid))
last = np.zeros(len(uid), bool)
last[o[np.r_[uid[o][1:] != uid[o][:-1], True]]] = True
scored = last | (uid == 0)
grp = np.where(uid == 0, -fid[start], uid)
ug = np.unique(grp)
fold = dict(zip(ug.tolist(), np.random.default_rng(2027).integers(0, 5, len(ug)).tolist()))
fold = np.array([fold[g] for g in grp.tolist()])
has = np.bincount(code, y, minlength=len(n)) > 0
X = {r: np.load(feats / f'X_val_{r}.npy') for r in ('fresh', 'k4', 'k7')}
cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(int(n.max())) + 2))]


def ndcg(s, feeds):
    o = np.lexsort((-s, code))
    rank = np.empty(len(s), np.int64)
    rank[o] = np.arange(len(s)) - start[code[o]]
    dcg = np.bincount(code, y / np.log2(rank + 2), minlength=len(n))
    k = np.bincount(code, y, minlength=len(n)).astype(int)
    return float(np.where(k > 0, dcg / np.maximum(cs[k], 1e-12), 1.0)[feeds].mean())


def fit(cols, rows_tr, feeds_tr):
    Xt = torch.from_numpy(X['fresh'][rows_tr][:, cols].astype(np.float32))
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-4
    Xt = ((Xt - mu) / sd).clamp(-6, 6)
    c = torch.from_numpy(np.repeat(np.arange(len(feeds_tr)), n[feeds_tr]))
    yt = torch.from_numpy(y[rows_tr].astype(np.float32))
    w = torch.zeros(len(cols), requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.05)
    npos = torch.zeros(len(feeds_tr)).index_add_(0, c, yt)
    for _ in range(300):
        s = Xt @ w
        mx = torch.zeros(len(feeds_tr)).index_reduce_(0, c, s.detach(), 'amax', include_self=False)
        lse = torch.log(torch.zeros(len(feeds_tr)).index_add_(0, c, torch.exp(s - mx[c]))) + mx
        loss = -(torch.zeros(len(feeds_tr)).index_add_(0, c, yt * s) / npos - lse).mean() + 1e-4 * (w**2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return w.detach(), mu, sd


def expand_feed_rows(feeds):
    lens = n[feeds]
    total = int(lens.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64)
    base = np.repeat(start[feeds], lens)
    offs = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(lens) - lens, lens)
    return base + offs


sets = {'A_ln82': [i for i, s in enumerate(names) if not s.startswith('fs_')], 'B_ln97': list(range(len(names)))}
res = {}
for nm, cols in sets.items():
    oof = {r: np.zeros(len(y)) for r in X}
    for k in range(5):
        tr = np.flatnonzero((fold != k) & has)
        ho = np.flatnonzero(fold == k)
        w, mu, sd = fit(cols, expand_feed_rows(tr), tr)
        rh = expand_feed_rows(ho)
        for r in X:
            oof[r][rh] = (((torch.from_numpy(X[r][rh][:, cols].astype(np.float32)) - mu) / sd).clamp(-6, 6) @ w).numpy()
    res[nm] = {r: ndcg(oof[r], np.flatnonzero(scored)) for r in X}
    print(nm, {r: round(v, 5) for r, v in res[nm].items()}, flush=True)
fs = [i for i, s in enumerate(names) if s.startswith('fs_')]
for i in fs:
    print(
        f'  single {names[i]:12s} fresh {ndcg(X["fresh"][:, i].astype(np.float64), np.flatnonzero(scored)):.5f}  k7 {ndcg(X["k7"][:, i].astype(np.float64), np.flatnonzero(scored)):.5f}'
    )
print('gain B - A:', {r: round(res['B_ln97'][r] - res['A_ln82'][r], 5) for r in X})
