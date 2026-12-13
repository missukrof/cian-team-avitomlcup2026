import os
import glob, numpy as np, polars as pl

D = 'data'
H = os.environ.get('MAIN_DATA_ROOT', '.') + '/'
SUF = ('val', 'val_k4', 'val_k7')
RG = ('fresh', 'pub', 'priv')
P = {
    'e8': 'e8_results_2026-11-24/x/e5_e8_s80_{}.parquet',
    'e7v3': 'h100_2026-11-21/e7v3/e5_e7v3_s29_{}.parquet',
    's10': 's10_results_2026-11-24/x/e5_s10_s70_{}.parquet',
    'e9': 'e9_results_2026-11-24/x/e5_e9_s29_{}.parquet',
    'sf': 'sf_results/x/e5_sf398_s91_{}.parquet',
    'e5_gate': 'a100_e5_2026-11-21/x/e5_e5_gate_s26_{}.parquet',
    'e11': 'e11_results/x/e5_e11_s82_{}.parquet',
    'g1': 'h100_2026-11-21/g1/e4_stats_calibrated_g1p5_s50_{}.parquet',
    'g1b': 'l4_g1mw_2026-11-22/stats_calibrated_g1p5_s54/e4_stats_calibrated_g1p5_s54_{}.parquet',
    's9': 's9_results_2026-11-21/x/e4_s9_s60_{}.parquet',
    's9b': 's9_results_s61/x/e4_s9_s61_{}.parquet',
    'dro': 'm3_results_2026-11-22/x/e4_e7_dro_s52_{}.parquet',
    'e7v3j': 'h100_2026-11-21/e7v3/e5j_e7v3_s29_{}.parquet',
    'e9j': 'e9_results_2026-11-24/x/e5j_e9_s29_{}.parquet',
    'e8j': 'e8_results_2026-11-24/x/e5j_e8_s80_{}.parquet',
    'e8c': 'e8_results_2026-11-24/x/e5c_e8_s80_{}.parquet',
}
v = pl.concat(
    [
        pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'target'])
        for f in sorted(glob.glob(D + '/val/impressions/*.parquet'))
    ]
).sort('feed_id')
f = (
    v.select('feed_id', 'user_id', 'timestamp', pl.col('item_id').list.len().alias('M'))
    .sort('timestamp', 'feed_id')
    .with_columns(
        ((pl.col('user_id') == 0) | (pl.col('feed_id') == pl.col('feed_id').last().over('user_id'))).alias('keep'),
        ((pl.col('timestamp').cast(pl.Int64) + 10800) // 86400).alias('day'),
    )
    .sort('feed_id')
)
e = v.select('feed_id', 'item_id', 'target').explode('item_id', 'target')
fid = f['feed_id'].to_numpy()
code = np.searchsorted(fid, e['feed_id'].to_numpy())
n = len(fid)
t = e['target'].to_numpy().astype(float)
keep = f['keep'].to_numpy()
cnt = np.bincount(code, minlength=n)
start = np.r_[0, np.cumsum(cnt)[:-1]]
dayA = f['day'].to_numpy() == f['day'].min()
npos = np.bincount(code, t, minlength=n).astype(int)
cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(400) + 2))]
tie = np.random.default_rng(0).random(len(code))


def ndcg(x):
    o = np.lexsort((tie, -x, code))
    r = np.arange(len(code)) - start[code[o]]
    return np.bincount(code[o], t[o] / np.log2(r + 2), minlength=n) / cs[npos]


def zf(x):
    mu = np.bincount(code, x, minlength=n) / cnt
    sd = np.sqrt(np.maximum(np.bincount(code, (x - mu[code]) ** 2, minlength=n) / cnt, 0))
    return (x - mu[code]) / np.where(sd[code] > 0, sd[code], 1)


K = e.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64)).with_row_index('_r')


def col(path, c='score'):
    b = pl.read_parquet(path).select(
        pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col(c).alias('x')
    )
    j = K.join(b, on=['feed_id', 'item_id'], how='left').sort('_r')
    assert j['x'].null_count() == 0, path
    return j['x'].to_numpy().astype(float)


fm = pl.read_parquet(H + 'avito-ranker/artifacts/future_model/fm_val_test.parquet')
jf = K.join(fm.select('feed_id', 'item_id', 'adj', 'covered'), on=['feed_id', 'item_id'], how='left').sort('_r')
adj = jf['adj'].to_numpy()
cov = jf['covered'].to_numpy()
FM = 0.696 * adj * cov - 0.0614 * adj * (~cov)
W0 = -0.0112
lay = 0.3 * np.maximum(col('deliveries/f5t2/f5t2_val.parquet'), 0)
Z = {k: [zf(col(H + p.format(s))) for s in SUF] for k, p in P.items()}


def mean(*ks):
    return [sum(Z[k][i] for k in ks) / len(ks) for i in range(3)]


def show(nm, zs, ref=None):
    q = [ndcg(z) for z in zs]
    s = (
        f'{nm:44s} | '
        + ' '.join(f'{x[keep].mean():.5f}' for x in q)
        + f' | days A {q[0][keep & dayA].mean():.4f} B {q[0][keep & ~dayA].mean():.4f}'
    )
    if ref is not None:
        d = [(a - b)[keep] for a, b in zip(q, ref)]
        s += ' | vs ref ' + ' '.join(f'{x.mean():+.5f}±{x.std() / np.sqrt(len(x)):.5f}' for x in d)
    print(s, flush=True)
    return q


print(f'scored feeds {int(keep.sum())}; FM covered rows {cov.mean():.3f}; f5 layer rows > 0: {(lay > 0).mean():.3f}')
print(
    'variant                                      | fresh   pub     priv    | fresh by day           | paired difference vs the reference (fresh, pub, priv)'
)
print('--- (1) single network + future layers post-hoc (reference = the single itself)')
for k in ('e8', 'e7v3', 's10', 'e9', 'sf', 'e5_gate', 'e11', 'g1'):
    r = show(k, Z[k])
    show(f'  {k} + FM', [(1 + W0) * z + FM for z in Z[k]], r)
    show(f'  {k} + FM + f5pos', [zf((1 + W0) * z + FM) + lay for z in Z[k]], r)
print('--- (2) plain z-means, no layers (reference = e8 alone)')
r8 = show('e8', Z['e8'])
show('two seeds: g1 + g1b', mean('g1', 'g1b'), [ndcg(z) for z in Z['g1']])
show('two seeds: s9 + s9b', mean('s9', 's9b'), [ndcg(z) for z in Z['s9']])
show('e8 + e7v3', mean('e8', 'e7v3'), r8)
show('e8 + e7v3 + s10', mean('e8', 'e7v3', 's10'), r8)
show('e8 + e7v3 + s10 + e9 + sf', mean('e8', 'e7v3', 's10', 'e9', 'sf'), r8)
show('e8 contours: e8c + e8j (plain mean)', mean('e8c', 'e8j'), r8)
n5 = mean('e7v3', 'e7v3j', 's9', 'dro', 'e9j')
show('NEW5 of #96 (mean of five), no layers', n5, r8)
show('NEW5 + e8 (six)', mean('e7v3', 'e7v3j', 's9', 'dro', 'e9j', 'e8'), r8)
show('NEW5 + FM', [(1 + W0) * z + FM for z in n5], r8)
show('NEW5 + FM + f5pos', [zf((1 + W0) * z + FM) + lay for z in n5], r8)
print('--- (3) where the future layers act: e8 + FM + f5pos minus e8, fresh regime, by FM coverage of the feed')
q0 = ndcg(Z['e8'][0])
q1 = ndcg(zf((1 + W0) * Z['e8'][0] + FM) + lay)
share = np.bincount(code, cov, minlength=n) / cnt
for lo, hi in ((0, 1e-9), (1e-9, 0.1), (0.1, 0.3), (0.3, 1.01)):
    m = keep & (share >= lo) & (share < hi)
    print(
        f'   covered share of the feed [{lo:.1f}, {hi:.1f}): feeds {int(m.sum())}, e8 {q0[m].mean():.4f}, with layers {q1[m].mean():.4f}, gain {(q1 - q0)[m].mean():+.5f}'
    )
