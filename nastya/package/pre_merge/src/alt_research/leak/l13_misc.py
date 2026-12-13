import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl

from lib import load

V = load('val')
T = load('test')
ts_tr = (
    pl.scan_parquet(sorted(glob.glob('/ephemeral/avito_v3/competition/train/impressions/*.parquet')))
    .select('timestamp', 'user_id')
    .collect()
)
tt = ts_tr['timestamp'].to_numpy().astype(np.int64)
day = lambda t: (t + 3 * 3600) // 86400
for nm, t in (('train', tt), ('val', V['ts'].astype(np.int64)), ('test', T['ts'].astype(np.int64))):
    d, c = np.unique(day(t), return_counts=True)
    print(f'{nm}: ts {t.min()}..{t.max()} MSK days {dict(zip(d.tolist(), c.tolist()))}')
print('train feeds with ts >= val min:', int((tt >= V['ts'].min()).sum()))
tu = set(ts_tr['user_id'].unique().to_list())
print(
    'val users in train',
    np.mean([u in tu for u in V['user_id'] if u > 0]),
    ' test users in train',
    np.mean([u in tu for u in T['user_id'] if u > 0]),
)


C = pl.DataFrame({'g': V['code'], 'it': V['item'].astype(np.int64), 'y': V['tgt'].astype(np.int8)})
fr = C.group_by('it').len().filter(pl.col('len') <= 5)
R = C.join(fr.select('it'), on='it')
P = R.join(R, on='it', suffix='_b').filter(pl.col('g') < pl.col('g_b'))
sh = P.group_by(['g', 'g_b']).len().rename({'len': 'sh'})
P = P.join(sh, on=['g', 'g_b'])
uid, ts = V['user_id'], V['ts'].astype(np.int64)
P = P.with_columns(
    pl.Series('diff', uid[P['g'].to_numpy()] != uid[P['g_b'].to_numpy()]),
    pl.Series('dt', np.abs(ts[P['g'].to_numpy()] - ts[P['g_b'].to_numpy()])),
)
for k in (1, 3, 5):
    q = P.filter((pl.col('sh') >= k) & pl.col('diff'))
    ya, yb = q['y'].to_numpy(), q['y_b'].to_numpy()
    print(
        f'shared>={k} diff-uid item pairs {q.height}: P(yB|yA=1) {yb[ya == 1].mean() if (ya == 1).any() else float("nan"):.3f}  P(yB) {yb.mean():.4f}  '
        f'dt median h {np.median(q["dt"].to_numpy()) / 3600:.1f}, share dt==0 {np.mean(q["dt"].to_numpy() == 0):.3f}'
    )
