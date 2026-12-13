import json, sys, glob
import numpy as np, polars as pl, torch

DATA, RP, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
NF = int(sys.argv[4]) if len(sys.argv) > 4 else 50000
torch.set_num_threads(6)
rng = np.random.default_rng(2028)
COLS = [
    'feed_id',
    'category_id',
    'f1',
    'f2',
    'f4',
    'f5',
    'target',
    'item_id__embedding_idx',
    'user_embedding',
    'history__category_id',
    'history__item_id__embedding_idx',
]


def load(part, feeds=None):
    lf = pl.scan_parquet(sorted(glob.glob(f'{DATA}/{part}/impressions/*.parquet'))).select(COLS)
    if feeds is not None:
        lf = lf.filter(pl.col('feed_id').is_in(pl.Series(feeds.astype(np.int32))))
    return lf.collect()


def emb_table(part):
    f = f'{DATA}/{part}/item_embeddings/data.memmap'
    m = np.memmap(f, dtype=np.int8, mode='r')
    return m.reshape(-1, 128)


NAMES = ['sim_max', 'sim_last', 'sim_cat_max', 'sim_top5', 'cos_ui', 'f1', 'f2', 'f4', 'f5', 'typical']


def signals(df, E):
    """per candidate rows: group id (feed, category), target, signals [n, len(NAMES)]"""
    out_g, out_t, out_x = [], [], []
    gbase = 0
    for s in range(0, df.height, 2000):
        d = df.slice(s, 2000)
        for r in d.iter_rows(named=True):
            cat = np.asarray(r['category_id'], np.int64)
            t = np.asarray(r['target'], np.float32)
            if t.sum() == 0:
                continue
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
                S = ce @ he.T
                S[:, ~ok] = -1.0
                X[:, 0] = S.max(1)
                X[:, 1] = S[:, 0]
                same = cat[:, None] == hc[None, :]
                X[:, 2] = np.where(same, S, -1.0).max(1)
                k = min(5, S.shape[1])
                X[:, 3] = -np.sort(-S, 1)[:, :k].mean(1)
            X[:, 4] = ce @ ue
            for j, nm in enumerate(('f1', 'f2', 'f4', 'f5')):
                X[:, 5 + j] = np.asarray(r[nm], np.float32)
            C = ce @ ce.T
            same = (cat[:, None] == cat[None, :]) & ~np.eye(M, dtype=bool)
            X[:, 9] = np.where(same, C, 0).sum(1) / np.maximum(same.sum(1), 1)
            _, g = np.unique(cat, return_inverse=True)
            out_g.append(g + gbase)
            out_t.append(t)
            out_x.append(X)
            gbase += g.max() + 1
    g, t, X = np.concatenate(out_g), np.concatenate(out_t), np.concatenate(out_x)

    npos = np.bincount(g, t)
    nn = np.bincount(g) - npos
    ok = (npos[g] > 0) & (nn[g] > 0)
    g = np.unique(g[ok], return_inverse=True)[1]
    return g, t[ok], X[ok]


def auc(g, t, s):
    """pair AUC within groups (pair-weighted), ties broken at random (expected 0.5 credit)"""
    o = np.lexsort((rng.random(len(s)), s, g))
    gs = g[o]
    ts = t[o]
    start = np.r_[0, np.flatnonzero(gs[1:] != gs[:-1]) + 1]
    cnt = np.diff(np.r_[start, len(gs)])
    negs_before = np.cumsum(1 - ts) - np.repeat(np.cumsum(1 - ts)[start] - (1 - ts)[start], cnt)
    num = (ts * (negs_before)).sum()
    npos = np.bincount(gs, ts)
    nneg = np.bincount(gs) - npos
    return float(num / (npos * nneg).sum())


def zg(g, X):
    n = np.bincount(g).astype(np.float32)[:, None]
    mu = np.zeros((g.max() + 1, X.shape[1]), np.float32)
    np.add.at(mu, g, X)
    mu /= n
    d = X - mu[g]
    v = np.zeros_like(mu)
    np.add.at(v, g, d * d)
    sd = np.sqrt(v / n) + 1e-4
    return np.clip(d / sd[g], -6, 6)


def fit(g, t, X, steps=300):
    Xt, gt, tt = torch.from_numpy(X), torch.from_numpy(g), torch.from_numpy(t)
    G = int(g.max()) + 1
    w = torch.zeros(X.shape[1], requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.05)
    npos = torch.zeros(G).index_add_(0, gt, tt)
    for _ in range(steps):
        s = Xt @ w
        mx = torch.zeros(G).index_reduce_(0, gt, s.detach(), 'amax', include_self=False)
        lse = torch.log(torch.zeros(G).index_add_(0, gt, torch.exp(s - mx[gt]))) + mx
        loss = -(torch.zeros(G).index_add_(0, gt, tt * s) / npos - lse).mean() + 1e-4 * (w**2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return w.detach().numpy()


z = np.load(RP)
fid, p = z['feed_id'].astype(np.int64), np.nan_to_num(z['p'])
Mlen = (
    pl.scan_parquet(sorted(glob.glob(f'{DATA}/train/impressions/*.parquet')))
    .select('feed_id', pl.col('target').list.len().alias('M'), pl.col('target').list.sum().alias('k'))
    .collect()
)
Mlen = Mlen.join(pl.DataFrame({'feed_id': fid.astype(np.int32), 'p': p}), on='feed_id', how='left').with_columns(
    pl.col('p').fill_null(0.0)
)
elig = Mlen.filter((pl.col('M') >= 20) & (pl.col('k') > 0))
R = elig.filter(pl.col('p') > 0.9)['feed_id'].to_numpy()
P = elig.filter(pl.col('p') < 0.1)['feed_id'].to_numpy()
print(f'eligible random-order feeds {len(R)}, production feeds {len(P)}', flush=True)
R = rng.choice(R, min(NF, len(R)), replace=False)
P = rng.choice(P, min(NF, len(P)), replace=False)
Etr, Eva = emb_table('train'), emb_table('val')
res = {}
data = {}
for nm, part, feeds, E in (('val', 'val', None, Eva), ('R', 'train', R, Etr), ('P', 'train', P, Etr)):
    df = load(part, feeds)
    g, t, X = signals(df, E)
    data[nm] = (g, t, X)
    res[nm] = {
        'groups': int(g.max() + 1),
        'rows': len(t),
        'auc': {n_: auc(g, t, X[:, j]) for j, n_ in enumerate(NAMES)},
    }
    print(nm, res[nm]['groups'], 'groups;', ' '.join(f'{k} {v:.4f}' for k, v in res[nm]['auc'].items()), flush=True)
gv, tv, Xv = data['val']
Zv = zg(gv, Xv)
for nm in ('R', 'P'):
    g, t, X = data[nm]
    G = min(data['R'][0].max(), data['P'][0].max()) + 1
    keep = g < G
    w = fit(g[keep], t[keep], zg(g[keep], X[keep]))
    res[nm]['model_val_auc'] = auc(gv, tv, Zv @ w)
    res[nm]['w'] = dict(zip(NAMES, map(float, w)))
    print(
        f'model fitted on {nm}: val within-category AUC {res[nm]["model_val_auc"]:.4f}; w '
        + ' '.join(f'{k} {v:+.3f}' for k, v in res[nm]['w'].items()),
        flush=True,
    )
wv = fit(gv, tv, Zv)
res['val_in_sample_auc'] = auc(gv, tv, Zv @ wv)
print(f'val in-sample ceiling of this linear model: {res["val_in_sample_auc"]:.4f}')
a = {k: res[k]['auc']['sim_max'] for k in ('val', 'R', 'P')}
res['rule'] = {
    'gap_R': abs(a['R'] - a['val']),
    'gap_P': abs(a['P'] - a['val']),
    'model_diff': res['R']['model_val_auc'] - res['P']['model_val_auc'],
}
res['rule']['alive'] = bool(res['rule']['gap_R'] <= res['rule']['gap_P'] / 1.5 and res['rule']['model_diff'] >= 0.005)
print('RULE:', res['rule'], flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
