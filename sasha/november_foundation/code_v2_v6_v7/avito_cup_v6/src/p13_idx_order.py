"""v6 p13: не выдаёт ли порядок индексов эмбеддингов / item_id внутри ленты исходный порядок кандидатов.
A) train: связь ранга c_eidx (и item_id) в ленте с pos; B) val: CTR по рангу c_eidx / item_id в ленте (от начала и от конца), NDCG по ±рангу.
python p13_idx_order.py"""

import os, sys, numpy as np, resource

resource.setrlimit(resource.RLIMIT_AS, (40 << 30, 40 << 30))
sys.path.insert(0, './tmp/v6_kek/cup3src')
from lib import load, ndcg_feeds

P = lambda *a: print(*a, flush=True)
NF = 400000
d = load('train', ['c_len', 'c_pos', 'c_eidx', 'c_item', 'c_y'])
co = d['c_off']
m = int(co[NF])
cl = np.asarray(d['c_len'][:NF]).astype(np.int64)
off = co[: NF + 1]
fid = np.repeat(np.arange(NF), cl)


def rank_in_feed(x):
    o = np.lexsort((x, fid))
    r = np.empty(m, np.int64)
    r[o] = np.arange(m) - off[fid]
    return r


pos = np.asarray(d['c_pos'][:m]).astype(np.int64)
rp = rank_in_feed(pos)
y = np.asarray(d['c_y'][:m]).astype(np.float64)


def infeed_corr(a, b):
    n = np.maximum(np.bincount(fid), 1)
    ac = a - (np.bincount(fid, weights=a) / n)[fid]
    bc = b - (np.bincount(fid, weights=b) / n)[fid]
    return float((ac * bc).sum() / np.sqrt((ac * ac).sum() * (bc * bc).sum()))


P('A. train (400 тыс. лент): корреляция рангов внутри ленты с рангом pos')
for k in ('c_eidx', 'c_item'):
    r = rank_in_feed(np.asarray(d[k][:m]).astype(np.int64))
    P(
        f'   {k}: {infeed_corr(r.astype(float), rp.astype(float)):+.4f}; с местом в файле: {infeed_corr(r.astype(float), (np.arange(m) - off[fid]).astype(float)):+.4f}; с кликом {infeed_corr(r.astype(float), y):+.4f}'
    )
P(f'   место в файле ~ pos: {infeed_corr((np.arange(m) - off[fid]).astype(float), rp.astype(float)):+.4f}')
for part in ('val', 'test'):
    dv = load(part, ['c_len', 'c_eidx', 'c_item'] + (['c_y'] if part == 'val' else []))
    cv = np.asarray(dv['c_len']).astype(np.int64)
    ov = dv['c_off']
    n = len(cv)
    fv = np.repeat(np.arange(n), cv)
    mv = int(ov[-1])
    for k in ('c_eidx', 'c_item'):
        x = np.asarray(dv[k]).astype(np.int64)
        o = np.lexsort((x, fv))
        r = np.empty(mv, np.int64)
        r[o] = np.arange(mv) - ov[fv]
        idx = np.arange(mv) - ov[fv]
        nn = np.maximum(np.bincount(fv), 1)
        rc = r - (np.bincount(fv, weights=r) / nn)[fv]
        ic = idx - (np.bincount(fv, weights=idx) / nn)[fv]
        msg = f'B. {part} {k}: ранг в ленте ~ место в файле {float((rc * ic).sum() / np.sqrt((rc * rc).sum() * (ic * ic).sum())):+.4f}'
        if part == 'val':
            yv = np.asarray(dv['c_y']).astype(np.float64)
            e = cv[fv] - 1 - r
            rel = r / np.maximum(cv[fv] - 1, 1)
            msg += (
                f'; CTR по рангу от начала '
                + ' '.join(f'{yv[r == j].mean():.4f}' for j in range(4))
                + ' | от конца '
                + ' '.join(f'{yv[e == j].mean():.4f}' for j in range(4))
                + ' | по децилям '
                + ' '.join(f'{yv[(rel >= q / 10) & (rel < (q + 1) / 10 + (q == 9))].mean():.4f}' for q in range(10))
                + f' | NDCG по +рангу {ndcg_feeds(r.astype(float), yv, ov).mean():.4f}, по −рангу {ndcg_feeds(-r.astype(float), yv, ov).mean():.4f}'
            )
        P(msg)
P('DONE')
