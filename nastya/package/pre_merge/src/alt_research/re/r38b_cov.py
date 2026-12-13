import sys

sys.path.insert(0, 're')
from stackjudge import *

tr = (
    pl.read_parquet('analysis/cache/train_feeds_valtest_users.parquet')
    .select('user_id', pl.col('timestamp').alias('ts_tr'), 'item_id', 'target')
    .explode(['item_id', 'target'])
)
past = tr.group_by('user_id', 'item_id').agg(
    pl.len().alias('n_shown'), pl.col('target').sum().alias('n_clk'), pl.col('ts_tr').max().alias('last_ts')
)
row = (
    e.with_row_index('_r')
    .select('_r', pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int32))
    .join(f.select(pl.col('feed_id').cast(pl.Int64), pl.col('user_id').cast(pl.Int32), 'timestamp'), on='feed_id')
    .join(past, on=['user_id', 'item_id'], how='left')
    .sort('_r')
)
sk = (
    ((row['last_ts'].fill_null(2**31 - 1) < row['timestamp']) & (row['n_clk'].fill_null(0) == 0))
    .to_numpy()
    .astype(float)
)
j10 = member(H + 'e10_results/x/e5j_e10_s80_{}.parquet')
e11j = member(H + 'e11_results/x/e5j_e11_s82_{}.parquet')
LONG = (Mf[code] > 120).astype(float)
S = {rg: A[rg] + 0.05 * j10[rg] + 0.2 * LONG * e11j[rg] for rg in RG}
N10 = {rg: ndcg(S[rg]) for rg in RG}
var = {f'skip@{w}': {rg: ndcg(S[rg] - w * sk) - N10[rg] for rg in RG} for w in (0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)}
for k in var:
    print(f'  {k:9s} {fmt(summary(var[k]))}')
h, picks = honest(var)
print('  honest class:', {rg: (round(h[rg][0], 5), h[rg][1]) for rg in RG}, picks)

te = pl.concat(
    [
        pl.read_parquet(x, columns=['feed_id', 'user_id', 'timestamp', 'item_id'])
        for x in sorted(glob.glob('data/test/impressions/*.parquet'))
    ]
)
lastf = (
    te.filter(pl.col('user_id') != 0).sort('timestamp').group_by('user_id').agg(pl.col('feed_id').last().alias('lf'))
)
sc = (
    te.join(lastf, on='user_id', how='left')
    .filter((pl.col('user_id') == 0) | (pl.col('feed_id') == pl.col('lf')))
    .filter(pl.col('user_id') != 0)
    .select('feed_id', 'user_id', 'timestamp', 'item_id')
    .explode('item_id')
)
tot = te.filter(pl.col('user_id') == 0).select(pl.col('item_id').list.len().sum()).item() + sc.height
vv = (
    pl.concat(
        [
            pl.read_parquet(x, columns=['user_id', 'timestamp', 'item_id', 'target'])
            for x in sorted(glob.glob('data/val/impressions/*.parquet'))
        ]
    )
    .filter(pl.col('user_id') != 0)
    .explode('item_id', 'target')
)
tearly = (
    te.filter(pl.col('user_id') != 0)
    .join(lastf, on='user_id')
    .filter(pl.col('feed_id') != pl.col('lf'))
    .select('user_id', 'timestamp', 'item_id')
    .explode('item_id')
)
for nm, src in [
    ('train', tr.filter(pl.col('target') == 0).select('user_id', pl.col('ts_tr').alias('ts'), 'item_id')),
    ('val (skipped)', vv.filter(pl.col('target') == 0).select('user_id', pl.col('timestamp').alias('ts'), 'item_id')),
    ('earlier test feeds', tearly.select('user_id', pl.col('timestamp').alias('ts'), 'item_id')),
]:
    s2 = (
        src.with_columns(pl.col('user_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32))
        .group_by('user_id', 'item_id')
        .agg(pl.col('ts').min())
    )
    j = (
        sc.with_columns(pl.col('user_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32))
        .join(s2, on=['user_id', 'item_id'])
        .filter(pl.col('ts') < pl.col('timestamp'))
    )
    print(
        f'  test scored rows re-shown from {nm:20s}: {j.height:7d} = {j.height / tot:.3%} of all scored test rows; feeds touched {j["feed_id"].n_unique()}'
    )
print(
    f'  (val: re-shown from train = {sk[keep[code]].mean():.3%} of scored val rows; test scored feeds {te.filter(pl.col("user_id") == 0).height + lastf.height}, named users with >1 test feed: {te.filter(pl.col("user_id") != 0).group_by("user_id").len().filter(pl.col("len") > 1).height})'
)
