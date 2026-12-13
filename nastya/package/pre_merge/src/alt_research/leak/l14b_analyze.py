import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl
from scipy import stats

from lib import load, auc_within

F = pl.read_parquet(os.path.join(os.environ.get('LEAK_CACHE', 'cache'), 'l14_train_feeds.parquet'))
print('feeds', F.height)
sp = ['sp_f1', 'sp_f2', 'sp_f3', 'sp_f4', 'sp_f5', 'sp_hm']
for c in sp:
    x = F.filter(pl.col('M') >= 50)[c].drop_nulls().drop_nans().to_numpy()
    print(
        f'{c}: M>=50 mean {x.mean():+.4f} sd {x.std():.4f} (random sd ~{1 / np.sqrt(np.median(F.filter(pl.col("M") >= 50)["M"].to_numpy()) - 1):.4f}) '
        f'q01 {np.quantile(x, 0.01):+.3f} q50 {np.quantile(x, 0.5):+.3f} q99 {np.quantile(x, 0.99):+.3f}'
    )
M = F['M'].to_numpy().astype(float)
chi = np.zeros(F.height)
dfree = np.zeros(F.height)
for c in sp:
    r = np.nan_to_num(F[c].to_numpy().astype(float), nan=np.nan)
    ok = ~np.isnan(r)
    z = np.arctanh(np.clip(r, -0.999, 0.999)) * np.sqrt(np.maximum(M - 3, 1))
    chi[ok] += z[ok] ** 2
    dfree[ok] += 1
adj, adje = F['adj'].to_numpy(), F['adj_exp'].to_numpy()

za = (adj - adje) / np.sqrt(np.maximum(adje * (1 - adje), 1e-6) / np.maximum(M - 1, 1))
chi_all = chi + za**2
p = stats.chi2.sf(chi_all, dfree + 1)
F = F.with_columns(pl.Series('p_rand', p), pl.Series('za', za))
for mlo, mhi in ((5, 20), (20, 50), (50, 120), (120, 400)):
    m = (M >= mlo) & (M < mhi)
    pm = p[m]
    pi0 = {lam: np.mean(pm > lam) / (1 - lam) for lam in (0.5, 0.8)}
    print(
        f'M {mlo}-{mhi}: feeds {m.sum()}  share p<0.001 {np.mean(pm < 1e-3):.3f}  Storey pi0(random) {pi0}  adj z mean {za[m].mean():+.2f}'
    )
F.write_parquet(os.path.join(os.environ.get('LEAK_CACHE', 'cache'), 'l14_train_feeds_p.parquet'))


cls = np.where(p > 0.5, 'rand', np.where(p < 1e-4, 'prod', 'mid'))
F = F.with_columns(pl.Series('cls', cls))
print(
    F.filter(pl.col('M') >= 50)
    .group_by('cls')
    .agg(
        pl.len(),
        pl.col('npos').mean(),
        pl.col('posrel_mean').mean(),
        pl.col('M').mean(),
        pl.col('sp_f1').mean(),
        pl.col('za').mean(),
    )
    .sort('cls')
)

F = F.with_columns(((pl.col('timestamp') + 3 * 3600) // 86400).alias('day'))
print(
    F.filter(pl.col('M') >= 50)
    .group_by('day')
    .agg((pl.col('p_rand') > 0.5).mean().alias('share_p>0.5'), pl.len())
    .sort('day')
)


files = sorted(glob.glob('/ephemeral/avito_v3/competition/train/impressions/*.parquet'))[::16]
C = pl.concat(
    [
        pl.read_parquet(f, columns=['feed_id', 'f1', 'f3', 'f5', 'pos', 'target']).explode(
            ['f1', 'f3', 'f5', 'pos', 'target']
        )
        for f in files
    ]
)
C = C.join(F.select('feed_id', 'cls', 'M'), on='feed_id').filter(pl.col('M') >= 50)
for k in ('rand', 'prod', 'mid'):
    Ck = C.filter(pl.col('cls') == k)
    if Ck.height < 1000:
        continue
    code = np.unique(Ck['feed_id'].to_numpy(), return_inverse=True)[1]
    yk = Ck['target'].to_numpy()
    posb = np.minimum(Ck['pos'].to_numpy() // 10, 15)
    ctr = [round(float(yk[posb == b].mean()), 4) for b in range(0, 16, 3)]
    aucs = {c: round(auc_within(code, yk, Ck[c].to_numpy().astype(float))[0], 4) for c in ('f1', 'f3', 'f5', 'pos')}
    print(f'class {k}: feeds {code.max() + 1} CTR by pos bucket (0,30,60,90,120,150+) {ctr}  within-feed AUC {aucs}')
V = load('val')
print(
    'val within-feed AUC:',
    {
        c: round(auc_within(V['code'], V['tgt'], V['f'][:, j].astype(float))[0], 4)
        for c, j in (('f1', 0), ('f3', 2), ('f5', 4))
    },
)
