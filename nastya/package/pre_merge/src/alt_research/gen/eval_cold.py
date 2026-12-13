import argparse, numpy as np, polars as pl
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('runs', nargs='+')
ap.add_argument('--data', required=True)
ap.add_argument('--iface', required=True)
ap.add_argument('--file', default='val_scores.npz')
a = ap.parse_args()
D = Path(a.data)
I = Path(a.iface)
v = pl.read_parquet(
    str(D / 'val/impressions/*.parquet'), columns=['feed_id', 'timestamp', 'user_id', 'item_id', 'target']
).sort('feed_id')
f = (
    v.select('feed_id', 'user_id', 'timestamp', pl.col('item_id').list.len().alias('M'))
    .sort('timestamp', 'feed_id')
    .with_columns(
        ((pl.col('user_id') == 0) | (pl.col('feed_id') == pl.col('feed_id').last().over('user_id'))).alias('keep')
    )
    .sort('feed_id')
)
e = v.select('feed_id', 'item_id', 'target').explode('item_id', 'target')
fid = f['feed_id'].to_numpy()
code = np.searchsorted(fid, e['feed_id'].to_numpy())
n = len(fid)
t = e['target'].to_numpy().astype(np.float64)
keep = f['keep'].to_numpy()
cnt = np.bincount(code, minlength=n)
start = np.r_[0, np.cumsum(cnt)[:-1]]
npos = np.bincount(code, t, minlength=n).astype(int)
cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(400) + 2))]
uid = f['user_id'].to_numpy().astype(np.int64)
ukey = np.where(uid == 0, -fid.astype(np.int64), uid)


def ndcg(s):
    o = np.lexsort((np.random.default_rng(0).random(len(code)), -s, code))
    r = np.arange(len(code)) - start[code[o]]
    return np.bincount(code[o], t[o] / np.log2(r + 2), minlength=n) / cs[npos]


def zg(s, mask):
    c = np.bincount(code, mask, minlength=n)
    mu = np.bincount(code, s * mask, minlength=n) / np.maximum(c, 1)
    sd = np.sqrt(np.maximum(np.bincount(code, (s - mu[code]) ** 2 * mask, minlength=n) / np.maximum(c, 1), 0))
    return np.where(mask & (c[code] >= 2) & (sd[code] > 0), (s - mu[code]) / np.where(sd[code] > 0, sd[code], 1), 0.0)


def auc(s, pm, nm):
    sel = pm | nm
    cc = code[sel]
    ss = s[sel]
    pp = pm[sel]
    o = np.lexsort((np.random.default_rng(1).random(len(cc)), ss, cc))
    cc = cc[o]
    pp = pp[o]
    c2 = np.bincount(cc, minlength=n)
    st = np.r_[0, np.cumsum(c2)[:-1]]
    rk = np.arange(len(cc)) - st[cc] + 1
    p = np.bincount(cc, pp, minlength=n)
    q = c2 - p
    u = np.bincount(cc, rk * pp, minlength=n) - p * (p + 1) / 2
    ok = (p > 0) & (q > 0) & keep
    return float((u[ok] / (p[ok] * q[ok])).mean()), int(ok.sum())


def base(suf):
    b = pl.read_parquet(I / f'base96_{suf}.parquet').select(
        pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').alias('b')
    )
    j = e.with_row_index('_r').join(b, on=['feed_id', 'item_id'], how='left').sort('_r')
    assert j['b'].null_count() == 0
    return j['b'].to_numpy().astype(np.float64)


fd = I / 'train_item_firstday.parquet'
if not fd.exists():
    pl.scan_parquet(str(D / 'train/impressions/*.parquet')).select('timestamp', 'item_id').explode('item_id').group_by(
        'item_id'
    ).agg(pl.col('timestamp').min()).collect().write_parquet(fd)
j = (
    e.with_row_index('_r')
    .join(
        pl.read_parquet(fd)
        .with_columns(((pl.col('timestamp').cast(pl.Int64) + 10800) // 86400).alias('day'))
        .select('item_id', 'day'),
        on='item_id',
        how='left',
    )
    .sort('_r')
)
day = j['day'].fill_null(99999).to_numpy()
pos = t > 0
neg = ~pos
halves = []
for s in range(3):
    uu = np.unique(ukey)
    side = dict(zip(uu, np.random.default_rng(100 + s).random(len(uu)) < 0.5))
    halves.append(np.array([side[u] for u in ukey]))
GRID = (0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8)


def honest(zb, nb, d):
    g = {w: ndcg(zb + w * d) - nb for w in GRID}
    reads = []
    for h in halves:
        for sd in (h, ~h):
            w = max(GRID, key=lambda w_: g[w_][keep & sd].mean())
            reads.append(g[w][keep & ~sd].mean())
    bw = max(GRID, key=lambda w_: g[w_][keep].mean())
    return f'{np.mean(reads):+.5f} ({sum(r > 0 for r in reads)}/6; best w {bw}: {g[bw][keep].mean():+.5f})'


M = {Path(r).name: np.load(Path(r) / a.file)['score'].astype(np.float64) for r in a.runs}
allm = np.ones(len(code), bool)
for rg, suf, lastday in [('fresh', 'val', 20715), ('pub', 'val_k4', 20711), ('priv', 'val_k7', 20708)]:
    cold = day > lastday
    warm = ~cold
    b = base(suf)
    zb = zg(b, allm)
    nb = ndcg(zb)
    print(
        f'\n===== regime {rg}: cold rows {cold.mean():.1%}, feeds with a cold positive {(np.bincount(code, cold & pos, minlength=n) > 0)[keep].mean():.1%}, base NDCG {nb[keep].mean():.5f}'
    )

    def row(name, s):
        r = [
            auc(s, pos & cold, neg & cold),
            auc(s, pos & warm, neg & warm),
            auc(s, pos & cold, neg & warm),
            auc(s, pos & warm, neg & cold),
            auc(s, pos, neg),
        ]
        print(
            f'  {name:16s} AUC in-cold {r[0][0]:.4f} (n={r[0][1]}) | in-warm {r[1][0]:.4f} (n={r[1][1]}) | cold pos vs warm neg {r[2][0]:.4f} | warm pos vs cold neg {r[3][0]:.4f} | all {r[4][0]:.4f}'
        )

    row('base96', b)
    for k, m in M.items():
        row(k, m)
    for k, m in M.items():
        print(
            f'  {k:16s} honest gain: plain {honest(zb, nb, zg(m, allm))} | cold-gated {honest(zb, nb, zg(m, cold))} | warm-gated {honest(zb, nb, zg(m, warm))}'
        )
