import sys, numpy as np, polars as pl
from pathlib import Path

val, test, pref = sys.argv[1], sys.argv[2], Path(sys.argv[3])
pref.parent.mkdir(parents=True, exist_ok=True)


def tab(p):
    z = np.load(p)
    d = pl.DataFrame(
        {
            'feed_id': z['feed_id'].astype(np.int64),
            'item_id': z['item_id'].astype(np.int64),
            'score': z['score'].astype(np.float32),
        }
    )
    assert d['score'].is_finite().all() and d.select(pl.struct('feed_id', 'item_id').n_unique()).item() == d.height, (
        'non-finite scores or duplicate keys'
    )
    return d


v = tab(val)
for suf in ('val', 'val_k4', 'val_k7'):
    v.write_parquet(f'{pref}_{suf}.parquet', compression='zstd')
t = tab(test)
s = pl.read_parquet('data/sample_submission.parquet').select(
    pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64)
)
assert t.height == s.height and t.join(s, on=['feed_id', 'item_id'], how='inner').height == s.height, (
    'test keys differ from the sample submission'
)
t.write_parquet(f'{pref}_test.parquet', compression='zstd')
print('val rows', v.height, '| test rows', t.height, '->', pref)
