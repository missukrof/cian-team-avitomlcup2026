import sys

sys.path.insert(0, 're')
from stackjudge import *

j10 = member(H + 'e10_results/x/e5j_e10_s80_{}.parquet')
e11j = member(H + 'e11_results/x/e5j_e11_s82_{}.parquet')
LONG = (Mf[code] > 120).astype(float)
S = {rg: A[rg] + 0.05 * j10[rg] + 0.2 * LONG * e11j[rg] for rg in RG}
sk = col('deliveries/skipmem/skipmem_val.parquet')
d = {rg: ndcg(S[rg] + 0.75 * sk) - ndcg(S[rg]) for rg in RG}
s = summary(d)
print('alt11 - alt10 on val:', fmt(s))
print('z pub', round(s['pub'][0] / s['pub'][1], 2), 'z priv', round(s['priv'][0] / s['priv'][1], 2))
a = pl.read_parquet('submissions/alt11_alt10_skipmem075.parquet')
b = pl.read_parquet('submissions/alt10_alt09_e11jlong20.parquet')
dd = a.with_columns(b['score'].alias('s10')).with_columns((pl.col('score') != pl.col('s10')).alias('ch'))
pubf = (
    pl.read_parquet(H + 'solution/artifacts/public_feed_ids_guess.parquet')
    .select(pl.col('feed_id').cast(pl.Int32))
    .with_columns(pl.lit(True).alias('pub'))
)
fc = (
    dd.group_by('feed_id')
    .agg(pl.col('ch').any().alias('ch'), ((pl.col('score') == 1) & (pl.col('s10') != 1)).any().alias('top'))
    .join(pubf, on='feed_id', how='left')
    .with_columns(pl.col('pub').fill_null(False))
)
print(
    'test: rows changed',
    int(dd['ch'].sum()),
    '| feeds changed Public',
    round(fc.filter('pub')['ch'].mean(), 4),
    'Private',
    round(fc.filter(~pl.col('pub'))['ch'].mean(), 4),
    '| top-1 changed Public',
    round(fc.filter('pub')['top'].mean(), 4),
    'Private',
    round(fc.filter(~pl.col('pub'))['top'].mean(), 4),
)
