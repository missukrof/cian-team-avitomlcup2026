import os
import sys, glob, json

sys.path.insert(0, 're')
from stackjudge import *

OUT = sys.argv[1]
j10 = member(H + 'e10_results/x/e5j_e10_s80_{}.parquet')
e11j = member(H + 'e11_results/x/e5j_e11_s82_{}.parquet')
LONG = (Mf[code] > 120).astype(float)
S10 = {rg: zf(B[rg] + 0.3 * LAY + 0.05 * j10[rg] + 0.2 * LONG * e11j[rg]) for rg in RG}


def read(p, name):
    return pl.read_parquet(p).select(
        pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col('score').cast(pl.Float64).alias(name)
    )


T = read(H + 'submissions/alt10_alt09_e11jlong20.parquet', 'alt10').with_row_index('_r')
tf = T['feed_id'].to_numpy()
tu, tcode = np.unique(tf, return_inverse=True)
tn = len(tu)
tcnt = np.bincount(tcode, minlength=tn).astype(float)


def tz(x):
    mu = np.bincount(tcode, x, minlength=tn) / tcnt
    sd = np.sqrt(np.maximum(np.bincount(tcode, (x - mu[tcode]) ** 2, minlength=tn) / tcnt, 0))
    return (x - mu[tcode]) / np.where(sd[tcode] > 0, sd[tcode], 1), sd > 1e-9


A10 = tz(T['alt10'].to_numpy())[0]
pub = set(pl.read_parquet(H + 'solution/artifacts/public_feed_ids_guess.parquet').to_series().cast(pl.Int64).to_list())
tpub = np.array([x in pub for x in tu.tolist()])[tcode]


def vsd(x):
    mu = np.bincount(code, x, minlength=n) / cnt
    return np.sqrt(np.maximum(np.bincount(code, (x - mu[code]) ** 2, minlength=n) / cnt, 0)) > 1e-9


skip = ('tmp/', '/alt_results/f5t2/', '/alt_results/e10j80/', '/alt_results/e11j82/', 'pop6_age/e4_s17')
lib = sorted(
    {
        p[: -len('_val_k7.parquet')]
        for p in glob.glob(H + '*/*/*_val_k7.parquet') + glob.glob(H + '*/*/*/*_val_k7.parquet')
        if not any(s in p for s in skip)
    }
) + sorted(p[: -len('_val_k7.parquet')] for p in glob.glob('deliveries/*/*_val_k7.parquet'))
res = {}
for p in lib:
    if not glob.glob(p + '_test.parquet'):
        print(f'{p}: no test file')
        continue
    try:
        r4, r7 = col(p + '_val_k4.parquet'), col(p + '_val_k7.parquet')
        x = T.join(read(p + '_test.parquet', 'x'), on=['feed_id', 'item_id'], how='left').sort('_r')['x']
        assert x.null_count() == 0
        z, nct = tz(x.to_numpy())
    except Exception as ex:
        print(f'{p}: skip {type(ex).__name__}')
        continue
    rr = {
        'cv_pub': float(np.corrcoef(zf(r4), S10['pub'])[0, 1]),
        'ct_pub': float(np.corrcoef(z[tpub], A10[tpub])[0, 1]),
        'cv_priv': float(np.corrcoef(zf(r7), S10['priv'])[0, 1]),
        'ct_priv': float(np.corrcoef(z[~tpub], A10[~tpub])[0, 1]),
        'nc_val': float(vsd(r4).mean()),
        'nc_test': float(nct.mean()),
    }
    nm = p.replace(H, 'H/')
    res[nm] = rr
    print(
        f'{nm:60s} corr val/test pub {rr["cv_pub"]:.3f}/{rr["ct_pub"]:.3f} priv {rr["cv_priv"]:.3f}/{rr["ct_priv"]:.3f} | non-const feeds val {rr["nc_val"]:.3f} test {rr["nc_test"]:.3f}',
        flush=True,
    )
json.dump(res, open(OUT, 'w'), indent=1)
