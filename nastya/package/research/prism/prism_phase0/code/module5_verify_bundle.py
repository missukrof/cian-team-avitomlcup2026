from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np

from common import (
    OUT_ROOT,
    STORE_ROOT,
    exact_feed_ndcg,
    load_split_store,
    log,
    upload_to_gdrive,
    within_feed_auc,
    within_feed_cat_auc,
)


def make_user_folds(user_ids: np.ndarray, n_folds: int = 5) -> np.ndarray:
    """Deterministic user-grouped 5-fold split matching competition stacker convention."""
    u = np.abs(user_ids.astype(np.int64))
    return ((u * 2654435761) % 1000003) % n_folds


def eval_5fold_lgb(
    X: np.ndarray,
    feat_names: List[str],
    y: np.ndarray,
    c_off: np.ndarray,
    folds_feed: np.ndarray,
    tag: str,
) -> Tuple[np.ndarray, Dict[str, float], List[Tuple[str, float]]]:
    """Strict 5-fold user-grouped LightGBM LambdaRank OOF evaluation on val."""
    M = np.diff(c_off)
    n_f = len(M)
    row_fold = np.repeat(folds_feed, M)
    oof = np.zeros(len(y), dtype=np.float32)
    imp = np.zeros(X.shape[1], dtype=np.float64)

    params = {
        'objective': 'lambdarank',
        'metric': 'ndcg',
        'ndcg_eval_at': [10, 30],
        'learning_rate': 0.05,
        'num_leaves': 63,
        'min_child_samples': 100,
        'subsample': 0.8,
        'subsample_freq': 1,
        'colsample_bytree': 0.8,
        'reg_lambda': 5.0,
        'n_jobs': 4,
        'verbose': -1,
        'random_state': 42,
    }

    for k in range(5):
        va_f = folds_feed == k
        tr_f = ~va_f
        tr_r = row_fold != k
        va_r = row_fold == k

        dtr = lgb.Dataset(X[tr_r], label=y[tr_r], group=M[tr_f], feature_name=feat_names, free_raw_data=False)
        dva = lgb.Dataset(
            X[va_r], label=y[va_r], group=M[va_f], feature_name=feat_names, reference=dtr, free_raw_data=False
        )
        bst = lgb.train(
            params,
            dtr,
            num_boost_round=600,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        oof[va_r] = bst.predict(X[va_r], num_iteration=bst.best_iteration).astype(np.float32)
        imp += bst.feature_importance(importance_type='gain') / 5.0

    ndcg, n_sc = exact_feed_ndcg(oof, y, c_off)
    wf_auc, _ = within_feed_auc(oof, y, c_off)
    top_imp = sorted([(feat_names[i], round(float(imp[i]), 1)) for i in range(len(feat_names))], key=lambda x: -x[1])[
        :25
    ]
    log(f'  [{tag:28s}] 5-fold OOF Val NDCG={ndcg:.5f} (n={n_sc}) | wf_AUC={wf_auc:.5f}')
    return oof, {'ndcg': round(ndcg, 5), 'wf_auc': round(wf_auc, 5)}, top_imp


def main() -> None:
    t0 = time.time()
    out_dir = OUT_ROOT / 'bundle'
    out_dir.mkdir(parents=True, exist_ok=True)

    m1_val = np.load(OUT_ROOT / 'disentangle' / 'prism_m1_disentangle_val.npy')
    m1_test = np.load(OUT_ROOT / 'disentangle' / 'prism_m1_disentangle_test.npy')
    m1_names = json.loads((OUT_ROOT / 'disentangle' / 'feature_names.json').read_text())

    m3_val = np.load(OUT_ROOT / 'avibe' / 'prism_m3_avibe_val.npy')
    m3_test = np.load(OUT_ROOT / 'avibe' / 'prism_m3_avibe_test.npy')
    m3_names = json.loads((OUT_ROOT / 'avibe' / 'feature_names.json').read_text())

    m4_val = np.load(OUT_ROOT / 'behavior_bridge' / 'prism_m4_bbridge_val.npy')
    m4_test = np.load(OUT_ROOT / 'behavior_bridge' / 'prism_m4_bbridge_test.npy')
    m4_names = json.loads((OUT_ROOT / 'behavior_bridge' / 'feature_names.json').read_text())

    all_names = m1_names + m3_names + m4_names
    bundle_val = np.concatenate([m1_val, m3_val, m4_val], axis=1).astype(np.float32)
    bundle_test = np.concatenate([m1_test, m3_test, m4_test], axis=1).astype(np.float32)
    assert np.isfinite(bundle_val).all(), 'NaN/Inf in bundle_val!'
    assert np.isfinite(bundle_test).all(), 'NaN/Inf in bundle_test!'
    np.save(out_dir / 'prism_phase0_70d_val.npy', bundle_val)
    np.save(out_dir / 'prism_phase0_70d_test.npy', bundle_test)
    (out_dir / 'prism_phase0_70d_names.json').write_text(json.dumps(all_names, indent=2))
    log(f'Unified PRISM Phase 0 bundle saved: val={bundle_val.shape}, test={bundle_test.shape}, finite=OK!')

    val_store = load_split_store(STORE_ROOT / 'val', load_hist=True)
    c_off = val_store['f_c_off']
    h_off = val_store['f_h_off']
    y = (val_store['c_tgt'] > 0).astype(np.int32)
    c_cat = val_store['c_cat'].astype(np.float32)
    h_cat = val_store['h_cat']
    folds_feed = make_user_folds(val_store['f_user_id'], n_folds=5)

    raw_hist_max = (m1_val[:, 0] - m1_val[:, 6]).astype(np.float32)
    X_base = np.column_stack([np.nan_to_num(val_store['c_f'], nan=0.0), c_cat, raw_hist_max]).astype(np.float32)
    base_names = ['f1', 'f2', 'f3', 'f4', 'f5', 'cat', 'raw128_hist_max']

    cold_z = np.load(OUT_ROOT / 'val_cold_mask.npz')
    cold_strict = cold_z['cold_strict']
    zero_any_hist = m4_val[:, 23] == 0.0
    cold_zero_hist = cold_strict & zero_any_hist
    nohist_cat_mask = np.zeros(len(y), dtype=bool)
    for f in range(len(c_off) - 1):
        ca, cb = int(c_off[f]), int(c_off[f + 1])
        ha, hb = int(h_off[f]), int(h_off[f + 1])
        u_hc = np.unique(h_cat[ha:hb])
        nohist_cat_mask[ca:cb] = ~np.isin(val_store['c_cat'][ca:cb], u_hc)

    log('Running strict 5-fold user-grouped LightGBM LambdaRank ablation on val...')
    configs = [
        ('0_base_f5_cat_raw128', X_base, base_names),
        ('1_base_plus_M1_disentangle', np.concatenate([X_base, m1_val], axis=1), base_names + m1_names),
        ('2_base_plus_M1_M3_avibe', np.concatenate([X_base, m1_val, m3_val], axis=1), base_names + m1_names + m3_names),
        ('3_full_PRISM_M1_M3_M4', np.concatenate([X_base, bundle_val], axis=1), base_names + all_names),
    ]

    results = {}
    top_imp_full = []
    for tag, Xc, nms in configs:
        oof, met, top_imp = eval_5fold_lgb(Xc, nms, y, c_off, folds_feed, tag)

        wcat_all, _ = within_feed_cat_auc(oof, y, val_store['c_cat'], c_off)
        wcat_cold, _ = within_feed_cat_auc(oof, y, val_store['c_cat'], c_off, mask=cold_strict)
        wcat_cold0, _ = within_feed_cat_auc(oof, y, val_store['c_cat'], c_off, mask=cold_zero_hist)
        wf_nohist, _ = within_feed_auc(oof, y, c_off, mask=nohist_cat_mask)
        met.update(
            {
                'wcat_auc_ALL': round(wcat_all, 5),
                'wcat_auc_COLD_train': round(wcat_cold, 5),
                'wcat_auc_COLD_zero_any_hist': round(wcat_cold0, 5),
                'wf_auc_nohist_cat_rows': round(wf_nohist, 5),
            }
        )
        results[tag] = met
        if tag.startswith('3_full'):
            top_imp_full = top_imp
        log(
            f'     segments: wcat_ALL={wcat_all:.5f} | wcat_COLD={wcat_cold:.5f} | '
            f'wcat_COLD0={wcat_cold0:.5f} | wf_nohist_cat={wf_nohist:.5f}'
        )

    summary = {
        'bundle_val_shape': list(bundle_val.shape),
        'bundle_test_shape': list(bundle_test.shape),
        'lgb_5fold_ablation': results,
        'top25_feature_gain_full': top_imp_full,
        'elapsed_sec': round(time.time() - t0, 1),
    }
    (out_dir / 'prism_phase0_bundle_audit.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log(f'Top-10 gain features: {top_imp_full[:10]}')
    log('Uploading unified bundle to Google Drive...')
    upload_to_gdrive(out_dir, 'bundle')


if __name__ == '__main__':
    main()
