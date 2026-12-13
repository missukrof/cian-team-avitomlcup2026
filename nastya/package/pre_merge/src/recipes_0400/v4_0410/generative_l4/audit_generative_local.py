from __future__ import annotations

import os
import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

ROOT = Path(os.environ.get('WORK_ROOT', '.'))
sys.path.insert(0, str(ROOT))

from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import break_ties_fp32, verify_submission_frame, zfeed
from recipes_0400.v2_0406.build_final6_trust_region import R6, STORE, SUB_DIR, _audit_6h, _load_split, _make_segments
from recipes_0400.v3_0410.forensic_041_deep_audit import _reproduce_real_final6
from recipes_0400.v4_0410.quick_wins_d15.eval_d1_d2_d4_over_final6 import make_user_folds


def _fit_res_lgbm(X_va, X_te, base_z, va_coff, va_tgt, va_uid, va_fid, kappa=1.5):
    folds = make_user_folds(va_uid, va_fid, 5)
    lens = np.diff(va_coff).astype(np.int32)
    y_all = (va_tgt > 0.5).astype(np.int32)
    oof_d = np.zeros(len(va_tgt), dtype=np.float64)
    te_d = np.zeros(len(X_te), dtype=np.float64)
    params = {
        'objective': 'rank_xendcg',
        'metric': 'ndcg',
        'ndcg_eval_at': [10, 30],
        'learning_rate': 0.03,
        'num_leaves': 11,
        'max_depth': 4,
        'min_child_samples': 150,
        'subsample': 0.8,
        'subsample_freq': 1,
        'colsample_bytree': 0.8,
        'reg_alpha': 5.0,
        'reg_lambda': 30.0,
        'n_jobs': 4,
        'verbose': -1,
        'seed': 82,
    }
    iters = []
    for fk in range(5):
        tr_f = np.flatnonzero(folds != fk)
        va_f = np.flatnonzero(folds == fk)
        tr_r = np.repeat(folds != fk, lens)
        va_r = np.repeat(folds == fk, lens)
        X_tr = np.vstack([X_va[tr_r], X_va[tr_r]])
        y_tr = np.concatenate([y_all[tr_r], y_all[tr_r]])
        init_tr = np.concatenate([kappa * base_z['pub_k4'][tr_r], kappa * base_z['priv_k7'][tr_r]])
        g_tr = np.concatenate([lens[tr_f], lens[tr_f]])
        dtr = lgb.Dataset(X_tr, label=y_tr, group=g_tr, init_score=init_tr, free_raw_data=True)
        dva = lgb.Dataset(
            X_va[va_r],
            label=y_all[va_r],
            group=lens[va_f],
            init_score=kappa * base_z['priv_k7'][va_r],
            reference=dtr,
            free_raw_data=True,
        )
        b = lgb.train(
            params, dtr, num_boost_round=300, valid_sets=[dva], callbacks=[lgb.early_stopping(30, verbose=False)]
        )
        iters.append(int(b.best_iteration))
        oof_d[va_r] = b.predict(X_va[va_r], num_iteration=b.best_iteration)
        te_d += b.predict(X_te, num_iteration=b.best_iteration) / 5.0
    return oof_d, te_d, iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gen-dir', required=True, help='Local dir containing tiger/ and/or cfm/ feature parquets')
    ap.add_argument('--export-name', default='final11_gen_verified.parquet')
    args = ap.parse_args()

    t0 = time.time()
    gdir = Path(args.gen_dir)

    with np.load(STORE / 'val/feeds.npz') as f:
        va_fid, va_uid, va_ts, va_coff, va_hoff = f['feed_id'], f['user_id'], f['ts'], f['c_off'], f['h_off']
    with np.load(STORE / 'val/cand.npz') as c:
        va_item, va_tgt = c['item'], c['tgt'].astype(np.float64)
    va_M, va_H = np.diff(va_coff).astype(np.int64), np.diff(va_hoff).astype(np.int64)
    va_code = np.repeat(np.arange(len(va_fid), dtype=np.int64), va_M)
    va_M_row, va_H_row = np.repeat(va_M, va_M), np.repeat(va_H, va_M)
    va_u0_row = np.repeat((va_uid == 0).astype(np.float32), va_M)
    va_seg_f = _make_segments(va_M, va_H, va_uid)
    va_seg_row = np.repeat(va_seg_f, va_M)
    va_sc = scored_feed_mask(va_fid, va_uid, va_ts)
    va_key = pl.DataFrame({'feed_id': np.repeat(va_fid, va_M), 'item_id': va_item}).with_row_index('_r')

    with np.load(STORE / 'test/feeds.npz') as f:
        te_fid, te_coff = f['feed_id'], f['c_off']
    with np.load(STORE / 'test/cand.npz') as c:
        te_item = c['item']
    te_M = np.diff(te_coff).astype(np.int64)
    te_code = np.repeat(np.arange(len(te_fid), dtype=np.int64), te_M)
    te_fids = np.repeat(te_fid, te_M)
    te_key = pl.DataFrame({'feed_id': te_fids, 'item_id': te_item})

    reg_map = {'fresh': 'val', 'pub_k4': 'val_k4', 'priv_k7': 'val_k7', 'x2off_k7': 'val_k7_x2off'}
    V = {r: _load_split(va_key, va_code, va_M_row, va_seg_row, suf) for r, suf in reg_map.items()}
    real_f6 = _reproduce_real_final6(
        V,
        va_fid,
        va_uid,
        va_ts,
        va_coff,
        va_M,
        va_H,
        va_code,
        va_M_row,
        va_H_row,
        va_u0_row,
        va_seg_f,
        va_seg_row,
        va_tgt,
    )
    f6_z = {r: zfeed(va_code, real_f6[r]) for r in reg_map}

    ev_v = pl.read_parquet(R6 / 'run_ease_v2/out/ease_v2_delta_val.parquet').with_columns(
        [pl.col('feed_id').cast(va_key.schema['feed_id']), pl.col('item_id').cast(va_key.schema['item_id'])]
    )
    sc_v = pl.read_parquet(R6 / 'run_sc_ease/out/sc_ease_delta_val.parquet').with_columns(
        [pl.col('feed_id').cast(va_key.schema['feed_id']), pl.col('item_id').cast(va_key.schema['item_id'])]
    )
    d_ev = np.nan_to_num(
        va_key.join(ev_v, on=['feed_id', 'item_id'], how='left')['ease_v2_delta'].to_numpy().astype(np.float64), nan=0.0
    )
    d_sc = np.nan_to_num(
        va_key.join(sc_v, on=['feed_id', 'item_id'], how='left')['sc_ease_delta'].to_numpy().astype(np.float64), nan=0.0
    )
    f10 = {r: 1.5 * f6_z[r] + d_ev + 1.0 * d_sc for r in reg_map}
    f10_z = {r: zfeed(va_code, f10[r]) for r in reg_map}

    def _load_xy(va_p: Path, te_p: Path):
        dv = pl.read_parquet(va_p).with_columns(
            [pl.col('feed_id').cast(va_key.schema['feed_id']), pl.col('item_id').cast(va_key.schema['item_id'])]
        )
        dt = pl.read_parquet(te_p).with_columns(
            [pl.col('feed_id').cast(te_key.schema['feed_id']), pl.col('item_id').cast(te_key.schema['item_id'])]
        )
        cols = [c for c in dv.columns if c not in ('feed_id', 'item_id')]
        jv = va_key.join(dv, on=['feed_id', 'item_id'], how='left')
        jt = te_key.join(dt, on=['feed_id', 'item_id'], how='left')
        Xv = np.nan_to_num(np.column_stack([jv[c].to_numpy().astype(np.float32) for c in cols]), nan=0.0)
        Xt = np.nan_to_num(np.column_stack([jt[c].to_numpy().astype(np.float32) for c in cols]), nan=0.0)
        return Xv, Xt, cols

    parts = {}
    if (gdir / 'tiger/tiger_rq4_feats_val.parquet').exists():
        parts['G1_TIGER_RQ4'] = _load_xy(
            gdir / 'tiger/tiger_rq4_feats_val.parquet', gdir / 'tiger/tiger_rq4_feats_test.parquet'
        )
    if (gdir / 'cfm/cfm_dreamrec_feats_val.parquet').exists():
        parts['G2_CFM_CFG_LLR'] = _load_xy(
            gdir / 'cfm/cfm_dreamrec_feats_val.parquet', gdir / 'cfm/cfm_dreamrec_feats_test.parquet'
        )
    if len(parts) == 2:
        p1, p2 = parts['G1_TIGER_RQ4'], parts['G2_CFM_CFG_LLR']
        parts['G12_COMBINED'] = (np.hstack([p1[0], p2[0]]), np.hstack([p1[1], p2[1]]), p1[2] + p2[2])

    for name, (Xv, Xt, cols) in parts.items():
        oof_d6, te_d6, it6 = _fit_res_lgbm(Xv, Xt, f6_z, va_coff, va_tgt, va_uid, va_fid)
        c6 = {r: 1.5 * f6_z[r] + oof_d6 for r in reg_map}
        r6 = _audit_6h(f'{name}_vs_f6', c6, real_f6, va_code, va_tgt, va_sc, va_uid, va_fid, va_ts, va_seg_f, va_coff)
        rg6 = r6['regimes']
        print(
            f'[{name:15s} vs final6 ] it={it6} k4={rg6["pub_k4"]["delta"]:+.6f}({rg6["pub_k4"]["halves_won"]}/6) k7={rg6["priv_k7"]["delta"]:+.6f}({rg6["priv_k7"]["halves_won"]}/6) x2off={rg6["x2off_k7"]["delta"]:+.6f} J={r6["J_delta"]:+.6f}',
            flush=True,
        )

        oof_d10, te_d10, it10 = _fit_res_lgbm(Xv, Xt, f10_z, va_coff, va_tgt, va_uid, va_fid)
        c10 = {r: 1.5 * f10_z[r] + oof_d10 for r in reg_map}
        r10 = _audit_6h(f'{name}_vs_f10', c10, f10, va_code, va_tgt, va_sc, va_uid, va_fid, va_ts, va_seg_f, va_coff)
        rg10 = r10['regimes']
        print(
            f'[{name:15s} vs final10] it={it10} k4={rg10["pub_k4"]["delta"]:+.6f}({rg10["pub_k4"]["halves_won"]}/6) k7={rg10["priv_k7"]["delta"]:+.6f}({rg10["priv_k7"]["halves_won"]}/6) x2off={rg10["x2off_k7"]["delta"]:+.6f} J={r10["J_delta"]:+.6f}',
            flush=True,
        )

        if r10['J_delta'] > 0.00005 and rg10['pub_k4']['halves_won'] >= 5 and rg10['priv_k7']['halves_won'] >= 5:
            f10_df = pl.read_parquet(SUB_DIR / 'final10_dec6_champion_verified.parquet')
            f10_te = te_key.join(f10_df, on=['feed_id', 'item_id'], how='left')['score'].to_numpy().astype(np.float64)
            s_te = 1.5 * zfeed(te_code, f10_te) + te_d10
            sample = pl.read_parquet(R6 / 'sample_submission.parquet').select('feed_id', 'item_id')
            sub = sample.join(
                pl.DataFrame(
                    {'feed_id': te_fids, 'item_id': te_item, 'score': break_ties_fp32(te_fids, te_item, s_te)}
                ),
                on=['feed_id', 'item_id'],
                how='left',
            )
            out_p = SUB_DIR / f'{name.lower()}_{args.export_name}'
            sub.write_parquet(out_p)
            print(f'  [SAVED] {out_p} verify={verify_submission_frame(sub, sample)}', flush=True)


if __name__ == '__main__':
    main()
