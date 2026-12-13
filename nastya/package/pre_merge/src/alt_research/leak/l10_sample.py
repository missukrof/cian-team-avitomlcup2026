import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, polars as pl
from lib import load, rank_in_group

T = load('test')
S = pl.read_parquet(os.path.join(os.environ.get('LEAK_CACHE', 'cache'), 'sample_submission.parquet'))
print(S.schema, S.height)
print(S.head(5))
S = S.with_row_index('srow')
K = pl.DataFrame(
    {
        'feed_id': np.repeat(T['feed_id'], T['M']),
        'item_id': T['item'],
        'lidx': T['idx'],
        'code': T['code'],
        **{f'f{j + 1}': T['f'][:, j] for j in range(5)},
    }
).with_row_index('r')
J = K.join(
    S.select('feed_id', 'item_id', 'srow', *[c for c in S.columns if c not in ('feed_id', 'item_id', 'srow')]),
    on=['feed_id', 'item_id'],
    how='left',
).sort('r')
print('unmatched', J['srow'].null_count())
code = J['code'].to_numpy()
srank = rank_in_group(code, J['srow'].to_numpy().astype(float))
lidx = J['lidx'].to_numpy().astype(float)
print('share rows with sample pos == list idx', np.mean(srank == lidx))

fo = J.group_by('code').agg(pl.col('srow').min()).sort('code')['srow'].to_numpy()
print(
    'feeds contiguous in sample?',
    J.group_by('code').agg((pl.col('srow').max() - pl.col('srow').min() + 1 == pl.len()).alias('c'))['c'].mean(),
)
from scipy.stats import spearmanr

fids = T['feed_id']
print('spearman(feed sample order, feed_id)', spearmanr(fo, fids)[0], ' vs ts', spearmanr(fo, T['ts'])[0])

M = T['M'][code]
rel = srank / np.maximum(M - 1, 1)
for c in ('f1', 'f2', 'f3', 'f4', 'f5'):
    x = J[c].to_numpy().astype(float)
    xr = rank_in_group(code, x) / np.maximum(M - 1, 1)
    print(
        f'corr(sample pos rel, rank {c}) {np.corrcoef(rel, xr)[0, 1]:+.4f}   corr(list idx rel, rank {c}) {np.corrcoef(lidx / np.maximum(M - 1, 1), xr)[0, 1]:+.4f}'
    )
ir = rank_in_group(code, J['item_id'].to_numpy().astype(float)) / np.maximum(M - 1, 1)
print('corr(sample pos rel, item_id rank)', np.corrcoef(rel, ir)[0, 1])
