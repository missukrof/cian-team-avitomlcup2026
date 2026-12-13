import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl

from lib import load

V = load('val')
T = load('test')
offT = len(V['M'])
nV = len(V['item'])
y = V['tgt'].astype(np.int64)
uid_all = np.r_[V['user_id'], T['user_id']]
ts_all = np.r_[V['ts'], T['ts']].astype(np.int64)
H_all = np.r_[V['H'], T['H']]
for nm, D in (('val', V), ('test', T)):
    u0 = D['user_id'] == 0
    print(
        f'{nm}: uid0 feeds {u0.sum()}, of them H=0 {(u0 & (D["H"] == 0)).sum()}; named H=0 {(~u0 & (D["H"] == 0)).sum()}'
    )

C = pl.DataFrame(
    {
        'r': np.arange(nV + len(T['item']), dtype=np.int64),
        'g': np.r_[V['code'], T['code'] + offT],
        'it': np.r_[V['item'], T['item']].astype(np.int64),
        'f1': np.r_[V['f'][:, 0], T['f'][:, 0]],
        'f3': np.r_[V['f'][:, 2], T['f'][:, 2]],
    }
)
P = C.join(C, on=['it', 'f1', 'f3'], suffix='_b').filter(pl.col('g') != pl.col('g_b'))
pairs = P.group_by(['g', 'g_b']).agg(pl.len().alias('n'))
pairs = pairs.with_columns(
    pl.Series('uid', uid_all[pairs['g'].to_numpy()]),
    pl.Series('uid_b', uid_all[pairs['g_b'].to_numpy()]),
    pl.Series('ts', ts_all[pairs['g'].to_numpy()]),
    pl.Series('ts_b', ts_all[pairs['g_b'].to_numpy()]),
)
print('pairs', pairs.height)
for k in (1, 2, 3, 5, 10):
    p = pairs.filter(pl.col('n') >= k)
    print(
        f'n>={k}: pairs {p.height} same uid {p.filter(pl.col("uid") == pl.col("uid_b")).height} '
        f'uid0 side {p.filter((pl.col("uid") == 0) | (pl.col("uid_b") == 0)).height} '
        f'diff named {p.filter((pl.col("uid") != pl.col("uid_b")) & (pl.col("uid") > 0) & (pl.col("uid_b") > 0)).height}'
    )
pairs.write_parquet(os.path.join(os.environ.get('LEAK_CACHE', 'cache'), 'l4_pairs.parquet'))


L = pairs.filter((pl.col('g') < offT) & (pl.col('ts_b') > pl.col('ts')) & (pl.col('n') >= 2))
reappear = np.zeros(nV, bool)
inhist = np.zeros(nV, bool)
hoff_all = np.r_[V['hoff'][:-1], T['hoff'] + V['hoff'][-1]]
Hit = np.r_[V['h_item'], T['h_item']]
Cit = np.r_[V['item'], T['item']]
coff_all = np.r_[V['coff'][:-1], T['coff'] + V['coff'][-1]]
for g, gb in L.select('g', 'g_b').iter_rows():
    ca, cb = V['coff'][g], V['coff'][g + 1]
    items = V['item'][ca:cb]
    reappear[ca:cb] |= np.isin(items, Cit[coff_all[gb] : coff_all[gb + 1]])
    inhist[ca:cb] |= np.isin(items, Hit[hoff_all[gb] : hoff_all[gb + 1]])
fl = np.isin(V['code'], L['g'].unique().to_numpy())
print(
    f'val A with later f-linked B: {L["g"].n_unique()} (uid0 A {L.filter(pl.col("uid") == 0)["g"].n_unique()}, '
    f'diff-uid links {L.filter(pl.col("uid") != pl.col("uid_b"))["g"].n_unique()})'
)
print(
    f'rows in linked {fl.sum()}: reappear {reappear.sum()} CTR {y[reappear].mean():.4f}; in later hist {inhist.sum()} CTR {y[inhist].mean() if inhist.any() else float("nan"):.4f}; '
    f'other {y[fl & ~reappear & ~inhist].mean():.4f}'
)
LD = L.filter(pl.col('uid') != pl.col('uid_b'))
print('diff-uid linked examples:', LD.sort('n', descending=True).head(10))

lastmask = np.zeros(len(T['M']), bool)
tdf = pl.DataFrame({'i': np.arange(len(T['M'])), 'u': T['user_id'], 'ts': T['ts']})
last = tdf.filter(pl.col('u') > 0).sort('ts').group_by('u').agg(pl.col('i').last())['i'].to_numpy()
lastmask[last] = True
lastmask[T['user_id'] == 0] = True
LT = pairs.filter((pl.col('g') >= offT) & (pl.col('ts_b') > pl.col('ts')) & (pl.col('n') >= 2))
gt = LT['g'].unique().to_numpy() - offT
print(
    f'test A with later f-linked B: {len(gt)}; of them SCORED: {lastmask[gt].sum()}; scored uid0: {(lastmask[gt] & (T["user_id"][gt] == 0)).sum()}'
)
