import argparse, numpy as np, polars as pl
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('run')
ap.add_argument('--data', required=True)
ap.add_argument('--iface', required=True)
a = ap.parse_args()
D = Path(a.data)
I = Path(a.iface)
BL = [(2, 6), (7, 8), (9, 12), (13, 23), (24, 27), (28, 28), (29, 31), (32, 39), (40, 46), (47, 47), (48, 53)]
blk = np.full(64, -1)
for i, (lo, hi) in enumerate(BL):
    blk[lo : hi + 1] = i
FC = ['f1', 'f2', 'f3', 'f4', 'f5']
v = pl.read_parquet(
    str(D / 'val/impressions/*.parquet'),
    columns=['feed_id', 'timestamp', 'user_id', 'item_id', 'target', 'category_id'] + FC,
).sort('feed_id')
f = (
    v.select('feed_id', 'user_id', 'timestamp')
    .sort('timestamp', 'feed_id')
    .with_columns(
        ((pl.col('user_id') == 0) | (pl.col('feed_id') == pl.col('feed_id').last().over('user_id'))).alias('keep')
    )
    .sort('feed_id')
)
e = v.select('feed_id', 'item_id', 'target', 'category_id', *FC).explode('item_id', 'target', 'category_id', *FC)
fid = f['feed_id'].to_numpy()
code = np.searchsorted(fid, e['feed_id'].to_numpy())
n = len(fid)
t = e['target'].to_numpy().astype(np.float64)
keep = f['keep'].to_numpy()
cat = e['category_id'].to_numpy().astype(np.int64)
cb = blk[cat]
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


def zgrp(s, key, mask):
    _, g = np.unique(key[mask], return_inverse=True)
    x = s[mask]
    c = np.bincount(g)
    mu = np.bincount(g, x) / c
    sd = np.sqrt(np.maximum(np.bincount(g, (x - mu[g]) ** 2) / c, 0))
    out = np.zeros(len(s))
    out[mask] = np.where((c[g] >= 2) & (sd[g] > 0), (x - mu[g]) / np.where(sd[g] > 0, sd[g], 1), 0.0)
    return out


def base(suf):
    b = pl.read_parquet(I / f'base96_{suf}.parquet').select(
        pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').alias('b')
    )
    j = e.select('feed_id', 'item_id').with_row_index('_r').join(b, on=['feed_id', 'item_id'], how='left').sort('_r')
    return j['b'].to_numpy().astype(np.float64)


halves = []
for s in range(3):
    uu = np.unique(ukey)
    side = dict(zip(uu, np.random.default_rng(100 + s).random(len(uu)) < 0.5))
    halves.append(np.array([side[u] for u in ukey]))
allm = np.ones(len(code), bool)
z = np.load(Path(a.run) / 'val_scores.npz')
assert (z['feed_id'] == e['feed_id'].to_numpy()).all()
m = z['score'].astype(np.float64)


def honest(zb, nb, d, grid):
    g = {w: ndcg(zb + w * d) - nb for w in grid}
    reads = []
    for h in halves:
        for sd in (h, ~h):
            w = max(grid, key=lambda w_: g[w_][keep & sd].mean())
            reads.append(g[w][keep & ~sd].mean())
    return float(np.mean(reads)), sum(r > 0 for r in reads)


B = {rg: base(suf) for rg, suf in [('fresh', 'val'), ('pub', 'val_k4'), ('priv', 'val_k7')]}
ZB = {rg: zgrp(b, code, allm) for rg, b in B.items()}
NB = {rg: ndcg(zb) for rg, zb in ZB.items()}

nb = NB['fresh']
short = (1 - nb) * keep
pb = np.full(n, -1)
posrows = np.where(t > 0)[0]
firstpos = {}
for r in posrows:
    firstpos.setdefault(code[r], cb[r])
for k_, v_ in firstpos.items():
    pb[k_] = v_
nblk = np.array([len(np.unique(cb[start[i] : start[i] + cnt[i]])) for i in range(n)])
print(
    "(a) base #96 by group of the (first) positive: group | share of feeds | NDCG | share of total shortfall | candidates' share"
)
for i, (lo, hi) in enumerate(BL):
    s_ = keep & (pb == i)
    print(
        f'   {lo}-{hi}: {s_.sum() / keep.sum():.3f} | {nb[s_].mean():.4f} | {short[s_].sum() / short.sum():.3f} | {(cb == i).mean():.3f}'
    )
print(
    f'   mean number of groups in a feed: {nblk[keep].mean():.2f}; feeds with one group: {(nblk[keep] == 1).mean():.3f}'
)
GM = (0.03, 0.05, 0.1, 0.2, 0.3)
GF = (-0.1, -0.05, -0.02, 0.02, 0.05, 0.1)
print(
    '\n(b) blend with our ranker inside ONE group (centred inside the group of the feed): honest gain fresh / pub / priv'
)
key_fb = code * 16 + np.maximum(cb, 0)
passed = []
for i, (lo, hi) in enumerate(BL):
    d = zgrp(m, key_fb, cb == i)
    res = {rg: honest(ZB[rg], NB[rg], d, GM) for rg in B}
    ok_ = res['pub'][1] >= 5 and res['priv'][1] >= 5 and res['pub'][0] > 0 and res['priv'][0] > 0
    passed += [f'model@{lo}-{hi}'] if ok_ else []
    print(
        f'   {lo}-{hi}: '
        + ' / '.join(f'{res[rg][0]:+.5f} ({res[rg][1]}/6)' for rg in B)
        + ('   <-- passes' if ok_ else '')
    )
d = zgrp(m, key_fb, cb >= 0)
res = {rg: honest(ZB[rg], NB[rg], d, GM) for rg in B}
print(
    '   all groups at once (reorder inside groups only): '
    + ' / '.join(f'{res[rg][0]:+.5f} ({res[rg][1]}/6)' for rg in B)
)
print('\n(c) raw features inside ONE group (z inside feed x leaf category), both signs allowed: honest gain pub / priv')
key_fl = code * 64 + cat
for fn in FC:
    x = e[fn].to_numpy().astype(np.float64)
    line = []
    for i, (lo, hi) in enumerate(BL):
        d = zgrp(x, key_fl, cb == i)
        res = {rg: honest(ZB[rg], NB[rg], d, GF) for rg in ('pub', 'priv')}
        ok_ = res['pub'][1] >= 5 and res['priv'][1] >= 5 and res['pub'][0] > 0 and res['priv'][0] > 0
        passed += [f'{fn}@{lo}-{hi}'] if ok_ else []
        line.append(
            f'{lo}-{hi}: {res["pub"][0]:+.5f} ({res["pub"][1]}/6) / {res["priv"][0]:+.5f} ({res["priv"][1]}/6)'
            + ('*' if ok_ else '')
        )
    print(f'   {fn}: ' + ' | '.join(line))
print('\ncells passing the rule (>= 5/6 and > 0 in both pub and priv):', passed, '| tests:', 11 * 6)
