import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl
from scipy.stats import ks_2samp

from lib import load


def feats(D, emb_path):
    n = len(D['item'])
    nf = len(D['M'])
    code = D['code']
    ts_row = np.repeat(D['ts'], D['M']).astype(np.int64)
    A = pl.DataFrame(
        {'r': np.arange(n), 'g': code, 'it': D['item'].astype(np.int64), 'ts': ts_row, 'f5': D['f'][:, 4]}
    ).sort(['it', 'ts', 'g'])
    A = A.with_columns(
        pl.col('ts').shift(-1).over('it').alias('ts_n'),
        pl.col('f5').shift(-1).over('it').alias('f5_n'),
        pl.len().over('it').alias('k'),
        pl.col('ts').rank('ordinal').over('it').alias('kk'),
    ).sort('r')
    has_n = A['ts_n'].is_not_null().to_numpy()
    out = {
        'has_next_in_split': has_n.astype(float),
        'next_gap_h': np.where(has_n, (A['ts_n'].fill_null(0).to_numpy() - ts_row) / 3600, np.nan),
        'f5_up_next': np.where(has_n, (A['f5_n'].fill_null(0).to_numpy() > D['f'][:, 4]).astype(float), np.nan),
        'n_later': (A['k'] - A['kk']).to_numpy().astype(float),
    }
    Hh = pl.DataFrame({'g2': D['hcode'], 'it': D['h_item'].astype(np.int64), 'ty': D['h_type']}).with_columns(
        pl.Series('hts', D['ts'][D['hcode']].astype(np.int64))
    )
    C = pl.DataFrame({'r': np.arange(n), 'g': code, 'it': D['item'].astype(np.int64), 'ts': ts_row})
    J = (
        C.join(Hh.filter(pl.col('ty') == 1), on='it')
        .filter((pl.col('g') != pl.col('g2')) & (pl.col('hts') > pl.col('ts')))
        .group_by('r')
        .len()
    )
    x = np.zeros(n)
    x[J['r'].to_numpy()] = 1
    out['in_later_hist_t1'] = x
    E = np.memmap(emb_path, dtype=np.int8, mode='r').reshape(-1, 128)
    mc = np.zeros(n)
    gs = np.zeros(n)
    for i in range(nf):
        a, b = D['coff'][i], D['coff'][i + 1]
        ha, hb = D['hoff'][i], D['hoff'][i + 1]
        if hb == ha:
            continue
        ce = E[np.maximum(D['eidx'][a:b], 0)].astype(np.float32) / 256
        hi = D['h_eidx'][ha:hb]
        he = E[np.maximum(hi, 0)].astype(np.float32) / 256
        S = ce @ he.T
        S[:, hi < 0] = -1
        j = S.argmax(1)
        mc[a:b] = S[np.arange(b - a), j]
        _, inv, cnt = np.unique(j, return_inverse=True, return_counts=True)
        gs[a:b] = cnt[inv]
    out['maxcos_hist'] = mc
    out['seed_group_size'] = gs
    return out, ts_row


V = load('val')
T = load('test')
fv, tsv = feats(V, '/ephemeral/avito_v3/competition/val/item_embeddings/data.memmap')
ft, tst = feats(T, '/ephemeral/avito_v3/competition/test/item_embeddings/data.memmap')
dayt = (tst + 3 * 3600) // 86400
pub = tst <= 1790497920
print(
    f'{"feature":>20s} | {"val":>8s} | {"test":>8s} | {"Public":>8s} | {"Private":>8s} | per test day 26/27/28/29 | KS val-test'
)
for k in fv:
    a, b = fv[k], ft[k]
    am, bm = np.nanmean(a), np.nanmean(b)
    days = [np.nanmean(b[dayt == d]) for d in (20722, 20723, 20724, 20725)]
    ks = ks_2samp(a[~np.isnan(a)][::5], b[~np.isnan(b)][::5]).statistic
    print(
        f'{k:>20s} | {am:8.4f} | {bm:8.4f} | {np.nanmean(b[pub]):8.4f} | {np.nanmean(b[~pub]):8.4f} | '
        + ' '.join(f'{v:.4f}' for v in days)
        + f' | {ks:.3f}'
    )

dv = (tsv + 3 * 3600) // 86400
y = V['tgt']
for d in (20718, 20720):
    m = dv == d
    hn = fv['has_next_in_split'] == 1
    print(
        f'val day {d}: has_next {hn[m].mean():.3f}; CTR has_next&f5_up {y[m & hn & (fv["f5_up_next"] == 1)].mean():.4f}, has_next&not_up {y[m & hn & (fv["f5_up_next"] == 0)].mean():.4f}, no next {y[m & ~hn].mean():.4f}'
    )
