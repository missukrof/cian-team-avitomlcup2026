import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl

import l5_incr as L5
from lib import rank_in_group

V, y, code = L5.V, L5.y.astype(float), L5.code
nf = len(V['M'])
n = len(y)
zf = L5.zfeed
base = L5.base['k7']
f = V['f'].astype(np.float64)
cat = V['cat'].astype(np.int64)
fc = code * 64 + cat
M = V['M'][code].astype(float)


def logit_t(x):
    X = np.column_stack([np.ones(n), base, x])
    w = np.zeros(3)
    for _ in range(25):
        p = 1 / (1 + np.exp(-(X @ w)))
        g = X.T @ (y - p)
        Hm = (X * (p * (1 - p))[:, None]).T @ X
        step = np.linalg.solve(Hm, g)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    cov = np.linalg.inv(Hm)
    return w[2] / np.sqrt(cov[2, 2]), w[2]


feats = {}
for j in range(5):
    feats[f'f{j + 1}'] = f[:, j]
    feats[f'rank f{j + 1} in cat'] = rank_in_group(fc, f[:, j]) / np.maximum(
        np.bincount(fc.astype(np.int64) - fc.min())[fc - fc.min()] - 1, 1
    )
for a, b in ((0, 4), (0, 3), (2, 4), (0, 2), (1, 0), (3, 4)):
    feats[f'f{a + 1}*f{b + 1}'] = zf(f[:, a]) * zf(f[:, b])
cnt_fc = pl.DataFrame({'k': fc}).group_by('k').len()
share = pl.DataFrame({'k': fc}).with_row_index('i').join(cnt_fc, on='k').sort('i')['len'].to_numpy() / M
feats['cat share in feed'] = share
mean_f1_cat = (
    pl.DataFrame({'k': fc, 'x': f[:, 0]}).with_columns(pl.col('x').mean().over('k').alias('m'))['m'].to_numpy()
)
feats['f1 - cat mean f1'] = f[:, 0] - mean_f1_cat

hpos = np.arange(len(V['h_item'])) - np.repeat(V['hoff'][:-1], V['H'])
Hd = pl.DataFrame({'g': V['hcode'], 'cat': V['h_cat'].astype(np.int64), 'ty': V['h_type'], 'pos': hpos})
for nm, flt in (
    ('hist20', pl.col('pos') < 20),
    ('hist all', pl.lit(True)),
    ('hist non-type1', pl.col('ty') != 1),
    ('hist newest5', pl.col('pos') < 5),
):
    h = Hd.filter(flt).group_by(['g', 'cat']).len()
    tot = h.group_by('g').agg(pl.col('len').sum().alias('t'))
    h = h.join(tot, on='g').with_columns((pl.col('len') / pl.col('t')).alias('s'))
    q = (
        pl.DataFrame({'g': code, 'cat': cat})
        .with_row_index('i')
        .join(h.select('g', 'cat', 's'), on=['g', 'cat'], how='left')
        .sort('i')
    )
    feats[f'cat share {nm}'] = np.nan_to_num(q['s'].to_numpy())

E = np.memmap('/ephemeral/avito_v3/competition/val/item_embeddings/data.memmap', dtype=np.int8, mode='r').reshape(
    -1, 128
)
cu = np.zeros(n)
ccent = np.zeros(n)
ccat = np.zeros(n)
mc5 = np.zeros(n)
mc20 = np.zeros(n)
mcall = np.zeros(n)
ndup = np.zeros(n)
meanc20 = np.zeros(n)
U = V['uemb'].astype(np.float32) / 256
for i in range(nf):
    a, b = V['coff'][i], V['coff'][i + 1]
    ha, hb = V['hoff'][i], V['hoff'][i + 1]
    ce = E[np.maximum(V['eidx'][a:b], 0)].astype(np.float32) / 256
    cu[a:b] = ce @ U[i]
    cen = ce.mean(0)
    ccent[a:b] = ce @ (cen / (np.linalg.norm(cen) + 1e-9))
    cc = cat[a:b]
    for c in np.unique(cc):
        m = cc == c
        v = ce[m].mean(0)
        ccat[a:b][m] = ce[m] @ (v / (np.linalg.norm(v) + 1e-9))
    S = ce @ ce.T
    ndup[a:b] = (S >= 0.95).sum(1) - 1
    if hb > ha:
        he = E[np.maximum(V['h_eidx'][ha:hb], 0)].astype(np.float32) / 256
        he[V['h_eidx'][ha:hb] < 0] = 0
        Sh = ce @ he.T
        mcall[a:b] = Sh.max(1)
        mc5[a:b] = Sh[:, :5].max(1)
        mc20[a:b] = Sh[:, :20].max(1)
        meanc20[a:b] = Sh[:, :20].mean(1)
feats.update(
    {
        'cos user_emb': cu,
        'cos feed centroid': ccent,
        'cos cat centroid in feed': ccat,
        'maxcos hist newest5': mc5,
        'maxcos hist newest20': mc20,
        'maxcos hist all': mcall,
        'meancos hist20': meanc20,
        'n near-dups in feed': np.log1p(ndup),
        'maxcos5 - maxcos all': mc5 - mcall,
        'cos user - cos centroid': cu - ccent,
    }
)
np.savez(
    os.path.join(os.environ.get('LEAK_CACHE', 'cache'), 'l19_feats.npz'),
    **{k.replace(' ', '_'): v for k, v in feats.items()},
)
res = []
for k, x in feats.items():
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    t, c = logit_t(zf(x))
    res.append((abs(t), k, t, c))
    print(f'{k:>30s}  t {t:+7.2f}  coef {c:+.4f}', flush=True)
res.sort(reverse=True)
print('TOP:', [(k, round(t, 1)) for _, k, t, _ in res[:8]])
for _, k, t, _ in res[:6]:
    if abs(t) > 4:
        L5.honest(k, zf(np.nan_to_num(np.asarray(feats[k], dtype=np.float64))))
