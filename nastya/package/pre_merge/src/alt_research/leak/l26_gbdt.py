import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lightgbm as lgb
import numpy as np
import polars as pl

import l5_incr as L5
from lib import ndcg_feed

V, y, code = L5.V, L5.y, L5.code
nf = len(V['M'])
n = len(y)
ts_row = np.repeat(V['ts'], V['M']).astype(np.int64)
cache = os.environ.get('LEAK_CACHE', 'cache')


F = {}
for f, pref in (('l19_feats.npz', 's_'), ('l22_seed.npz', 'seed_'), ('l16_feats.npz', 'ev_')):
    zz = np.load(f'{cache}/{f}')
    for k in zz.files:
        if zz[k].shape[0] == n:
            F[pref + k] = np.nan_to_num(zz[k].astype(np.float32))
for j in range(5):
    F[f'f{j + 1}'] = V['f'][:, j].astype(np.float32)
F['M'] = V['M'][code].astype(np.float32)
F['H'] = V['H'][code].astype(np.float32)
F['uid0'] = (V['user_id'][code] == 0).astype(np.float32)
F['cat'] = V['cat'].astype(np.float32)

A = pl.DataFrame(
    {
        'r': np.arange(n),
        'g': code,
        'it': V['item'].astype(np.int64),
        'ts': ts_row,
        'f1': V['f'][:, 0],
        'f3': V['f'][:, 2],
        'f5': V['f'][:, 4],
    }
).sort(['it', 'ts', 'g'])
A = A.with_columns(
    [pl.col(c).shift(-1).over('it').alias(c + '_n') for c in ('ts', 'f1', 'f3', 'f5')]
    + [pl.col(c).shift(1).over('it').alias(c + '_p') for c in ('ts', 'f5')]
    + [pl.len().over('it').alias('n_it'), pl.col('ts').rank('ordinal').over('it').alias('k_it')]
).sort('r')
a = lambda c: A[c].to_numpy().astype(np.float64)
has_n = ~np.isnan(a('ts_n'))
has_p = ~np.isnan(a('ts_p'))
F['fut_gap_h'] = np.where(has_n, (a('ts_n') - a('ts')) / 3600, -1).astype(np.float32)
F['fut_d5'] = np.where(has_n, a('f5_n') - a('f5'), 0).astype(np.float32)
F['fut_d1'] = np.where(has_n, a('f1_n') - a('f1'), 0).astype(np.float32)
F['past_gap_h'] = np.where(has_p, (a('ts') - a('ts_p')) / 3600, -1).astype(np.float32)
F['past_d5'] = np.where(has_p, a('f5') - a('f5_p'), 0).astype(np.float32)
F['n_later'] = (a('n_it') - a('k_it')).astype(np.float32)
F['n_earlier'] = (a('k_it') - 1).astype(np.float32)
Hh = pl.DataFrame({'g2': V['hcode'], 'it': V['h_item'].astype(np.int64), 'ty': V['h_type']}).with_columns(
    pl.Series('hts', V['ts'][V['hcode']].astype(np.int64))
)
C = pl.DataFrame({'r': np.arange(n), 'g': code, 'it': V['item'].astype(np.int64), 'ts': ts_row})
Jh = C.join(Hh, on='it').filter(pl.col('g') != pl.col('g2'))
for nm, cond in (
    ('hist_later_t1', (pl.col('hts') > pl.col('ts')) & (pl.col('ty') == 1)),
    ('hist_later_any', pl.col('hts') > pl.col('ts')),
    ('hist_earlier_any', pl.col('hts') <= pl.col('ts')),
):
    cnt = Jh.filter(cond).group_by('r').len()
    x = np.zeros(n, np.float32)
    x[cnt['r'].to_numpy()] = cnt['len'].to_numpy()
    F[nm] = x

Cb = pl.DataFrame({'r': np.arange(n), 'g': code, 'it': V['item'].astype(np.int64)})
fr = Cb.group_by('it').agg(pl.len().alias('freq'))
Cb = Cb.join(fr, on='it')
R = Cb.filter(pl.col('freq') <= 5)
P = R.join(R.select('g', 'it'), on='it', suffix='_b').filter(pl.col('g') != pl.col('g_b'))
P = P.join(P.group_by(['g', 'g_b']).len().rename({'len': 'sh'}), on=['g', 'g_b'])
bs = P.group_by('r').agg(pl.col('sh').max().alias('bshare'))
Cb = Cb.join(bs, on='r', how='left').sort('r')
F['freq_split'] = Cb['freq'].to_numpy().astype(np.float32)
F['bshare'] = np.nan_to_num(Cb['bshare'].to_numpy()).astype(np.float32)
S7 = np.load(f'{cache}/l7_val_session.npz')
F['sess_ub_h'] = np.where(np.isinf(S7['UB']), -1, S7['UB'] / 3600)[code].astype(np.float32)
names = sorted(F)
X = np.column_stack([F[k] for k in names]).astype(np.float32)
twin_names = ['f1', 'f2', 'f3', 'f4', 'f5', 'M', 'H', 'uid0', 'cat']
Xt = np.column_stack([F[k] for k in twin_names]).astype(np.float32)
print('features', len(names), flush=True)

folds = (np.abs(L5.pid * 2654435761 + 12345) // 11) % 5
GRID = (0, 25, 50, 100, 200, 400)
params = dict(
    objective='lambdarank',
    learning_rate=0.03,
    num_leaves=15,
    min_data_in_leaf=300,
    feature_fraction=0.7,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=10.0,
    num_threads=6,
    verbose=-1,
    lambdarank_truncation_level=40,
    label_gain=[0, 1],
)


def oof_scores(Xm, r):
    init = 1.2 * L5.base[r]
    out = {k: np.zeros(n) for k in GRID}
    for fk in range(5):
        tr = folds[code] != fk
        te = ~tr

        gtr = np.bincount(code[tr])[np.unique(code[tr])]
        ds = lgb.Dataset(Xm[tr], y[tr], group=gtr, init_score=init[tr], free_raw_data=False)
        bst = lgb.train(params, ds, num_boost_round=max(GRID))
        for k in GRID:
            out[k][te] = init[te] + (bst.predict(Xm[te], num_iteration=k) if k > 0 else 0)
    return out


for r in ('k4', 'k7'):
    full = oof_scores(X, r)
    twin = oof_scores(Xt, r)
    for label, sc_ in (('ALL features', full), ('twin (base+raw f)', twin)):
        tab = np.stack([ndcg_feed(code, y, sc_[k]) for k in GRID])
        g = []
        for fit, held in L5.halves:
            ki = int(np.argmax(tab[:, fit].mean(1)))
            g.append(tab[ki, held].mean() - L5.nd_base[r][held].mean())
        g = np.array(g)
        fixed = {k: round(tab[i, L5.scored].mean() - L5.nd_base[r][L5.scored].mean(), 5) for i, k in enumerate(GRID)}
        print(f'[{r}] {label:>20s}: honest vs base {g.mean():+.5f} ({(g > 0).sum()}/6) | by rounds {fixed}', flush=True)

    d = {k: round((ndcg_feed(code, y, full[k]) - ndcg_feed(code, y, twin[k]))[L5.scored].mean(), 5) for k in GRID}
    print(f'[{r}] ALL minus twin by rounds: {d}', flush=True)

gall = np.bincount(code)
bst = lgb.train(params, lgb.Dataset(X, y, group=gall, init_score=1.2 * L5.base['k7']), num_boost_round=100)
imp = sorted(zip(bst.feature_importance('gain'), names), reverse=True)[:15]
print('top gain:', [(k, round(v, 1)) for v, k in imp])
