from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get('WORK_ROOT', '.'))
sys.path.insert(0, str(ROOT))

from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import ndcg_pessimistic_per_feed, zfeed

R6 = ROOT / 'r6_prelim_work'
STORE = R6 / 'store'


def main():
    with np.load(STORE / 'test/cand.npz') as c:
        print('test/cand.npz keys:', {k: (c[k].shape, str(c[k].dtype)) for k in c.keys()})
        if 'pos' in c:
            print('  test pos min/max/sample:', c['pos'].min(), c['pos'].max(), c['pos'][:20])
    with np.load(STORE / 'val/cand.npz') as c:
        va_item, va_cat, va_f, va_tgt, va_pos = (
            c['item'],
            c['cat'],
            c['f'].astype(np.float64),
            c['tgt'].astype(np.float64),
            c['pos'],
        )
        print('  val pos min/max/sample:', va_pos.min(), va_pos.max(), va_pos[:20])
    with np.load(STORE / 'val/feeds.npz') as f:
        va_fid, va_uid, va_ts, va_coff, va_hoff, va_uemb = (
            f['feed_id'],
            f['user_id'],
            f['ts'],
            f['c_off'],
            f['h_off'],
            f['uemb'],
        )

    va_M = np.diff(va_coff).astype(np.int64)
    va_code = np.repeat(np.arange(len(va_fid), dtype=np.int64), va_M)
    va_sc = scored_feed_mask(va_fid, va_uid, va_ts)
    y = (va_tgt > 0.5).astype(np.int32)

    print(
        f'  val pos: global AUC={roc_auc_score(y, -va_pos):.5f}, within-feed z(pos) AUC={roc_auc_score(y, zfeed(va_code, -va_pos.astype(np.float64))):.5f}'
    )

    print('\n=== TEST A: Leave-One-Out Item-Centered Personal Affinity (f1, f2, f3, f4, f5) ===')
    uid_r = np.repeat(va_uid, va_M)
    df = pl.DataFrame(
        {
            'row': np.arange(len(va_item)),
            'item': va_item,
            'uid': uid_r,
            'f1': va_f[:, 0],
            'f2': va_f[:, 1],
            'f3': va_f[:, 2],
            'f4': va_f[:, 3],
            'f5': va_f[:, 4],
        }
    )

    it_agg = df.group_by('item').agg(
        [
            pl.len().alias('cnt'),
            *[pl.col(f'f{k}').sum().alias(f's{k}') for k in range(1, 6)],
            *[pl.col(f'f{k}').std().fill_null(0.0).alias(f'std{k}') for k in range(1, 6)],
        ]
    )
    j = df.join(it_agg, on='item', how='left').sort('row')
    cnt = j['cnt'].to_numpy()
    cov = cnt >= 2
    print(f'  Items appearing >=2 times in val: {cov.sum():,} rows ({cov.mean() * 100:.2f}% of val!)')
    for k in range(1, 6):
        fk = va_f[:, k - 1]
        sk = j[f's{k}'].to_numpy()
        loo_mean = np.where(cov, (sk - fk) / np.maximum(cnt - 1, 1), fk)
        pers = fk - loo_mean

        auc_raw = roc_auc_score(y[cov], fk[cov])
        auc_item = roc_auc_score(y[cov], loo_mean[cov])
        auc_pers = roc_auc_score(y[cov], pers[cov])

        auc_zf_raw = roc_auc_score(y, zfeed(va_code, fk))
        auc_zf_pers = roc_auc_score(y[cov], zfeed(va_code, pers)[cov])
        print(
            f'  f{k}: cov_AUC raw={auc_raw:.5f} | item_mean={auc_item:.5f} | PERSONAL_RESID={auc_pers:.5f} | zfeed(pers)={auc_zf_pers:.5f} (vs zfeed(raw)={auc_zf_raw:.5f})'
        )

    with np.load(STORE / 'test/cand.npz') as tc:
        te_item = tc['item']
    te_cnt = pl.DataFrame({'item': te_item}).with_columns(pl.len().over('item').alias('c'))['c'].to_numpy()
    print(
        f'  Items appearing >=2 times in test: {(te_cnt >= 2).sum():,} rows ({(te_cnt >= 2).mean() * 100:.2f}% of test!!)'
    )
    print(
        f'  Items appearing >=5 times in test: {(te_cnt >= 5).sum():,} rows ({(te_cnt >= 5).mean() * 100:.2f}% of test!!)'
    )

    print('\n=== TEST B: Item Appearance Count & f4-Normalized Velocity in val ===')

    cnt_other = np.maximum(cnt - 1, 0)
    print(
        f'  log1p(cnt_other in val): global AUC={roc_auc_score(y, np.log1p(cnt_other)):.5f}, zfeed AUC={roc_auc_score(y, zfeed(va_code, np.log1p(cnt_other))):.5f}'
    )

    print('\n=== TEST C: uemb (128D) Variance, Norm, PCA & Feed-level Predictability ===')
    u = va_uemb.astype(np.float32)
    u_norm = np.linalg.norm(u, axis=1)
    u_std_dims = u.std(axis=0)
    print(f'  uemb dim std: min={u_std_dims.min():.3f}, median={np.median(u_std_dims):.3f}, max={u_std_dims.max():.3f}')

    va_H = np.diff(va_hoff).astype(np.int64)
    print(
        f'  corr(||uemb||, log1p(H))={np.corrcoef(u_norm, np.log1p(va_H))[0, 1]:.4f}, corr(||uemb||, log1p(M))={np.corrcoef(u_norm, np.log1p(va_M))[0, 1]:.4f}'
    )

    print('\n=== TEST D: Within-Feed Category Share & Within-Category f1/f3/f5 Z-Scores ===')
    cat_share = np.zeros(len(va_item), dtype=np.float64)
    for i in range(len(va_fid)):
        a, b = int(va_coff[i]), int(va_coff[i + 1])
        cats = va_cat[a:b]
        u_c, inv_c, cnt_c = np.unique(cats, return_inverse=True, return_counts=True)
        cat_share[a:b] = cnt_c[inv_c] / float(b - a)
    print(
        f'  cat_share_in_feed: global AUC={roc_auc_score(y, cat_share):.5f}, zfeed AUC={roc_auc_score(y, zfeed(va_code, cat_share)):.5f}'
    )

    fc_key = va_code * 10000 + va_cat.astype(np.int64)
    _, fc_inv = np.unique(fc_key, return_inverse=True)
    for k, nm in [(0, 'f1'), (2, 'f3'), (4, 'f5')]:
        z_fc = zfeed(fc_inv, va_f[:, k])
        print(f'  within-(feed,cat) z({nm}): global AUC={roc_auc_score(y, z_fc):.5f}')


if __name__ == '__main__':
    main()
