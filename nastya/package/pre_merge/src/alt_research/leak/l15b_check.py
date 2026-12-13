import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, polars as pl
from lib import load

T = load('test')
C = os.environ.get('LEAK_CACHE', 'cache')
b = pl.read_parquet(f'{C}/final6_v2_record_verified.parquet')
n = pl.read_parquet(f'{C}/final6_v2_record_verified_anonlink.parquet')
j = b.with_columns(n['score'].alias('s2')).with_columns(
    pl.col('score').rank('ordinal', descending=True).over('feed_id').alias('r0'),
    pl.col('s2').rank('ordinal', descending=True).over('feed_id').alias('r1'),
)
ch = j.filter(pl.col('r0') != pl.col('r1'))
fids = ch['feed_id'].unique().to_numpy()
meta = pl.DataFrame({'feed_id': T['feed_id'], 'ts': T['ts'], 'uid': T['user_id'], 'M': T['M']})
mm = meta.filter(pl.col('feed_id').is_in(fids)).with_columns((pl.col('ts') <= 1790497920).alias('public'))
print(mm.sort('ts'))

mv = ch.filter((pl.col('r0') - pl.col('r1')).abs() > 1).select('feed_id', 'item_id', 'r0', 'r1')
print(mv.sort(['feed_id', 'r1']))
