import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl

import l5_incr as L5
from lib import load
from l19_helpers import logit_t

V, y, code = L5.V, L5.y, L5.code
T = load('test')
nf = len(V['M'])
n = len(y)
z = L5.base['k7']
L5.W = (-0.1, -0.05, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.05, 0.1)
E = np.memmap('/ephemeral/avito_v3/competition/val/item_embeddings/data.memmap', dtype=np.int8, mode='r').reshape(
    -1, 128
)


def check(name, x, mask=None):
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    if x.std() == 0:
        print(f'{name}: constant')
        return
    t, _ = logit_t(z, y, L5.zfeed(x))
    print(f'   -> {name}: residual t {t:+.2f}', flush=True)
    if abs(t) > 2.5:
        L5.honest(name, L5.zfeed(x))


c0 = np.zeros(n)
c1 = np.zeros(n)
c24 = np.zeros(n)
for i in range(nf):
    a, b = V['coff'][i], V['coff'][i + 1]
    ha, hb = V['hoff'][i], V['hoff'][i + 1]
    if hb - ha < 5:
        continue
    ce = E[np.maximum(V['eidx'][a:b], 0)].astype(np.float32) / 256
    he = E[np.maximum(V['h_eidx'][ha : ha + 5], 0)].astype(np.float32) / 256
    he[V['h_eidx'][ha : ha + 5] < 0] = 0
    S = ce @ he.T
    c0[a:b], c1[a:b], c24[a:b] = S[:, 0], S[:, 1], S[:, 2:5].max(1)
for thr in (0.9, 0.95):
    print(
        f'#7 near-copy cos>={thr}: of h[0] CTR {y[c0 >= thr].mean():.4f} ({(c0 >= thr).sum()}), of h[1] {y[c1 >= thr].mean():.4f} ({(c1 >= thr).sum()}), '
        f'of h[2..4] {y[c24 >= thr].mean():.4f} ({(c24 >= thr).sum()})'
    )
h0t = np.where(V['H'] > 0, V['h_type'][np.minimum(V['hoff'][:-1], len(V['h_type']) - 1)], 0)[code]
h0s = np.where(V['H'] > 0, V['h_src'][np.minimum(V['hoff'][:-1], len(V['h_src']) - 1)], -1)[code]
for nm, m in (('h[0] is feed click (t1,s1)', (h0t == 1) & (h0s == 1)), ('h[0] other', ~((h0t == 1) & (h0s == 1)))):
    mm = m & (c0 >= 0.9)
    print(f'   {nm}: near-copy-of-h0 CTR {y[mm].mean():.4f} rows {mm.sum()}')
check('#7 cos to h[0] minus cos to h[1]', c0 - c1)


miss_items = np.unique(np.r_[V['h_item'][V['h_eidx'] < 0], T['h_item'][T['h_eidx'] < 0]])
rem = np.isin(V['item'], miss_items)
print(
    f'#17 candidate seen as removed in some history: rows {rem.sum()} CTR {y[rem].mean() if rem.any() else float("nan"):.4f} vs {y[~rem].mean():.4f}'
)
if rem.sum() > 50:
    check('#17 removed flag', rem.astype(float))


ts_row = np.repeat(V['ts'], V['M']).astype(np.int64)
app = pl.concat(
    [
        pl.DataFrame({'it': V['item'].astype(np.int64), 't': ts_row}),
        pl.DataFrame({'it': V['h_item'].astype(np.int64), 't': V['ts'][V['hcode']].astype(np.int64)}),
    ]
)
last = app.group_by('it').agg(pl.col('t').max().alias('last'))
q = pl.DataFrame({'it': V['item'].astype(np.int64), 't': ts_row}).with_row_index('i').join(last, on='it').sort('i')
since_last = (q['last'] - q['t']).to_numpy() / 3600
to_end = (V['ts'].max() - ts_row) / 3600
for lo, hi in ((0, 0.01), (0.01, 6), (6, 24), (24, 1e9)):
    m = (since_last >= lo) & (since_last < hi) & (to_end > 30)
    print(f'#18 last seen {lo}-{hi} h after feed (feeds with >30 h of horizon): rows {m.sum()} CTR {y[m].mean():.4f}')
check('#18 hours until last seen (censored)', np.minimum(since_last, to_end))


day = (ts_row + 3 * 3600) // 86400
fday = (V['ts'].astype(np.int64) + 3 * 3600) // 86400
hours_to_midnight = (86400 - ((V['ts'].astype(np.int64) + 3 * 3600) % 86400)) / 3600
npos = np.bincount(code, weights=y, minlength=nf)
from lib import auc_within

for lo, hi in ((0, 1), (1, 3), (3, 24)):
    m = (hours_to_midnight >= lo) & (hours_to_midnight < hi)
    rows = m[code]
    cc = np.unique(code[rows], return_inverse=True)[1]
    print(
        f'#21 hours to midnight {lo}-{hi}: feeds {m.sum()} npos mean {npos[m].mean():.3f} AUC f1 {auc_within(cc, y[rows], V["f"][rows, 0].astype(float))[0]:.4f}'
    )


for j in range(5):
    v, c = np.unique(V['f'][:, j], return_counts=True)
    top = np.argsort(-c)[:4]
    s = ' '.join(f'{v[k]:.6f}:{c[k]}/CTR {y[V["f"][:, j] == v[k]].mean():.4f}' for k in top)
    print(f'#22 f{j + 1} distinct {len(v)} top values {s}')


zmap = np.load(os.path.join(os.environ.get('LEAK_CACHE', 'cache'), 'f4_age_map.npz'))
kn, gg = zmap['knots'], zmap['g']


def age_of(f4):
    j = np.clip(np.searchsorted(kn, f4) - 1, 0, len(kn) - 2)
    t = np.clip((f4 - kn[j]) / (kn[j + 1] - kn[j]), 0, 1)
    return gg[j] * (1 - t) + gg[j + 1] * t


offT = nf
allA = pl.DataFrame(
    {
        'src': np.r_[np.zeros(n, np.int8), np.ones(len(T['item']), np.int8)],
        'r': np.r_[np.arange(n), np.arange(len(T['item']))],
        'it': np.r_[V['item'], T['item']].astype(np.int64),
        't': np.r_[ts_row, np.repeat(T['ts'], T['M']).astype(np.int64)],
        'cr': np.r_[
            ts_row - age_of(V['f'][:, 3].astype(float)), np.repeat(T['ts'], T['M']) - age_of(T['f'][:, 3].astype(float))
        ],
    }
)
allA = allA.sort(['it', 't']).with_columns(
    pl.col('cr').shift(1).over('it').alias('cr_p'), pl.col('cr').cum_max().over('it').alias('cr_max')
)
allA = allA.with_columns(((pl.col('cr') - pl.col('cr_p')) > 3600).alias('reset_now'))
rs = allA.group_by('it').agg(pl.col('reset_now').sum().alias('nreset'))
vr = allA.filter(pl.col('src') == 0).sort('r')
reset_now = vr['reset_now'].fill_null(False).to_numpy()
print(
    f'#25 f4 reset at this appearance (creation time jumped > 1 h later): rows {reset_now.sum()} CTR {y[reset_now].mean() if reset_now.any() else float("nan"):.4f}'
)
nres = (
    pl.DataFrame({'it': V['item'].astype(np.int64)})
    .with_row_index('i')
    .join(rs, on='it', how='left')
    .sort('i')['nreset']
    .fill_null(0)
    .to_numpy()
)
print(f'    items with any reset in the period: rows {(nres > 0).sum()} CTR {y[nres > 0].mean():.4f}')
if reset_now.sum() > 50:
    check('#25 reset now', reset_now.astype(float))


f1all = pl.DataFrame({'it': np.r_[V['item'], T['item']].astype(np.int64), 'f1': np.r_[V['f'][:, 0], T['f'][:, 0]]})
sd = (
    f1all.group_by('it')
    .agg(pl.col('f1').std().alias('sd'), pl.col('f1').n_unique().alias('nu'), pl.len().alias('k'))
    .filter(pl.col('k') >= 3)
)
q = pl.DataFrame({'it': V['item'].astype(np.int64)}).with_row_index('i').join(sd, on='it', how='left').sort('i')
nu = q['nu'].fill_null(0).to_numpy()
kk = q['k'].fill_null(0).to_numpy()
const = (kk >= 3) & (nu == 1)
print(
    f'#26 f1 identical across >=3 feeds: rows {const.sum()} CTR {y[const].mean() if const.any() else float("nan"):.4f}; varying: {y[(kk >= 3) & (nu > 1)].mean():.4f}'
)
if const.sum() > 50:
    check('#26 f1 constant across users', const.astype(float))


vu = set(V['user_id'][V['user_id'] > 0].tolist())
parts = []
for f in sorted(glob.glob('/ephemeral/avito_v3/competition/train/impressions/*.parquet')):
    d = pl.read_parquet(f, columns=['user_id', 'history__item_id']).filter(pl.col('user_id').is_in(list(vu)))
    if d.height:
        parts.append(d.explode('history__item_id').rename({'history__item_id': 'it'}).unique())
OH = pl.concat(parts).unique().with_columns(pl.col('it').cast(pl.Int64), pl.col('user_id').cast(pl.Int64))
cand = pl.DataFrame(
    {'i': np.arange(n), 'u': np.repeat(V['user_id'], V['M']).astype(np.int64), 'it': V['item'].astype(np.int64)}
)
old = (
    cand.join(OH.with_columns(pl.lit(True).alias('old')), left_on=['u', 'it'], right_on=['user_id', 'it'], how='left')
    .sort('i')['old']
    .fill_null(False)
    .to_numpy()
)
print(
    f"#8 candidate in the user's OLD train histories (not in current): rows {old.sum()} CTR {y[old].mean() if old.any() else float('nan'):.4f} vs {y[~old].mean():.4f}"
)
if old.sum() > 50:
    check('#8 in old history', old.astype(float))


d = pl.concat(
    [
        pl.read_parquet(f, columns=['pos', 'target'])
        for f in sorted(glob.glob('/ephemeral/avito_v3/competition/train/impressions/*.parquet'))[::32]
    ]
)
d = d.with_columns(pl.col('pos').list.max().alias('mx'), pl.col('pos').list.len().alias('M')).explode(['pos', 'target'])
d = d.with_columns((pl.col('mx') - pl.col('pos')).alias('fromend'))
tab = (
    d.filter(pl.col('M') >= 50)
    .with_columns(pl.col('fromend').clip(0, 30).alias('fe'))
    .group_by('fe')
    .agg(pl.col('target').mean())
    .sort('fe')
)
print(
    '#1 train CTR by distance from the end of the logged list (M>=50):',
    [round(v, 4) for v in tab['target'].to_list()[:12]],
    '... 30+:',
    round(tab['target'].to_list()[-1], 4),
)
Mv = d.group_by('mx').len().sort('mx')
cnt = dict(zip(Mv['mx'].to_list(), Mv['len'].to_list()))
print('#3 max pos histogram peaks:', sorted(cnt.items(), key=lambda t: -t[1])[:10])
