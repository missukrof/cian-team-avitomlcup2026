from __future__ import annotations

import os
import glob
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

DATA = Path(os.environ.get('AVITO_RAW', 'data/competition'))
STORE = Path(os.environ.get('TMP_ROOT', 'tmp')) / 'avito_v2/store'
DIAG_PARQ = Path(os.environ.get('TMP_ROOT', 'tmp')) / 'avito_v2/final4_val_diag.parquet'
KIT = Path(os.environ.get('WORK_ROOT', '.')) / 'v2_work/kits/v2_kit'
sys.path.insert(0, str(KIT))
sys.path.insert(0, os.path.join(os.environ.get('TMP_ROOT', 'tmp'), 'avito_v2'))

from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import ndcg_pessimistic_per_feed, zfeed
from recipes_0400.r6_ensemble_submit.judge_0400 import make_six_user_halves
import berkson_and_041_lab as lab


def eval_vs_base(code, tgt, cand, base, va_sc, M, hm6, days3, label=''):
    b_nd = ndcg_pessimistic_per_feed(code, tgt, base, cast_fp32=False)
    c_nd = ndcg_pessimistic_per_feed(code, tgt, cand, cast_fp32=False)
    d_all = float(c_nd[va_sc].mean() - b_nd[va_sc].mean())
    d_sh = float(c_nd[va_sc & (M <= 78)].mean() - b_nd[va_sc & (M <= 78)].mean())
    d_dp = float(c_nd[va_sc & (M > 78)].mean() - b_nd[va_sc & (M > 78)].mean())
    hw = sum(float(c_nd[m].mean() - b_nd[m].mean()) > 0 for m in hm6)
    dw = sum(float(c_nd[m].mean() - b_nd[m].mean()) > 0 for m in days3)
    print(
        f'    {label:32s}: ndcg={c_nd[va_sc].mean():.6f} delta={d_all:+.6f} (M<=78:{d_sh:+.6f}, M>78:{d_dp:+.6f}) halves={hw}/6 days={dw}/3',
        flush=True,
    )
    return d_all, hw, dw


def main():
    t0 = time.time()
    print('=== LOADING TRAIN (20k), VAL (all), TEST (12k) ===', flush=True)
    tr_parts = [
        lab.extract_store_features(t, 'train', max_feeds=5000, seed=42 + i)
        for i, t in enumerate(['train_0_32', 'train_128_160', 'train_256_288', 'train_448_480'])
    ]
    tr = {}
    off_f = 0
    for k in tr_parts[0].keys():
        if k == 'code':
            cs = []
            for p in tr_parts:
                cs.append(p['code'] + off_f)
                off_f += len(p['fid'])
            tr[k] = np.concatenate(cs)
        else:
            tr[k] = np.concatenate([p[k] for p in tr_parts], axis=0)

    va = lab.extract_store_features('val', 'val', max_feeds=None)
    te = lab.extract_store_features('test', 'test', max_feeds=12000, seed=99)

    tr_X = lab.make_candidate_matrix(tr, 'cp')
    va_X = lab.make_candidate_matrix(va, 'cp_k4')
    va_X7 = lab.make_candidate_matrix(va, 'cp_k7')
    te_X = lab.make_candidate_matrix(te, 'cp')

    va_sc = scored_feed_mask(va['fid'], va['uid'], va['ts'])
    va_sc_row = va_sc[va['code']]
    halves = make_six_user_halves(va['uid'], va['fid'])
    hm6 = [va_sc & (~h) for h in halves] + [va_sc & h for h in halves]
    ts_sc = va['ts'][va_sc]
    q33, q66 = np.quantile(ts_sc, [1 / 3, 2 / 3])
    days3 = [va_sc & (va['ts'] <= q33), va_sc & (va['ts'] > q33) & (va['ts'] <= q66), va_sc & (va['ts'] > q66)]

    diag = pl.read_parquet(DIAG_PARQ)
    f4_k4 = diag['final4_val_k4'].to_numpy().astype(np.float64)
    f4_k7 = diag['final4_val_k7'].to_numpy().astype(np.float64)
    r3_k4 = diag['r3_val_k4'].to_numpy().astype(np.float64)
    r3_k7 = diag['r3_val_k7'].to_numpy().astype(np.float64)

    print('\n================ TEST 1: TIME-INVARIANT BERKSON PROPENSITY CLASSIFIERS ================', flush=True)
    clean_cols = [
        'f1',
        'f2',
        'f3',
        'f5',
        'has_emb',
        'cos_uemb',
        'cat_in_hist',
        'cat_hist_cnt',
        'cat_hist_rec',
        'h_max_cos',
        'h_mean5_cos',
        'h_samecat_max_cos',
        'h_hi_intent_max_cos',
        'h_recent10_max_cos',
        'uemb_perp_cos',
        'z_f1',
        'z_f2',
        'z_f3',
        'z_f4',
        'z_f5',
        'z_cos_uemb',
        'z_h_max_cos',
        'z_uemb_perp_cos',
        'r_f1',
        'r_f2',
        'r_f3',
        'r_f4',
        'r_f5',
        'r_cos_uemb',
        'r_h_max_cos',
        'cat_pool_share',
        'zcat_f1',
        'zcat_f3',
        'zcat_f4',
        'zcat_f5',
        'zcat_cos_uemb',
    ]
    tr_prod_row = (tr['dom'] < 0.1)[tr['code']]
    tr_vlike_row = (tr['dom'] > 0.5)[tr['code']]
    rng = np.random.default_rng(11)
    X_va_clean = np.column_stack([va_X[c] for c in clean_cols]).astype(np.float32)

    for cname, idx_pos, idx_neg in [
        (
            'A_pos<78_vs_>=78_in_train_prod',
            np.flatnonzero(tr_prod_row & (tr['pos'] < 78)),
            np.flatnonzero(tr_prod_row & (tr['pos'] >= 78)),
        ),
        ('B_train_prod_vs_train_vlike', np.flatnonzero(tr_prod_row), np.flatnonzero(tr_vlike_row)),
        ('C_train_prod_vs_test_NO_CP', np.flatnonzero(tr_prod_row), np.arange(len(te['item']))),
    ]:
        ip = rng.choice(idx_pos, size=min(250000, len(idx_pos)), replace=False)
        ineg = rng.choice(idx_neg, size=min(250000, len(idx_neg)), replace=False)
        if cname.startswith('C_'):
            X_c = np.vstack(
                [
                    np.column_stack([tr_X[c][ip] for c in clean_cols]),
                    np.column_stack([te_X[c][ineg] for c in clean_cols]),
                ]
            ).astype(np.float32)
        else:
            X_c = np.vstack(
                [
                    np.column_stack([tr_X[c][ip] for c in clean_cols]),
                    np.column_stack([tr_X[c][ineg] for c in clean_cols]),
                ]
            ).astype(np.float32)
        y_c = np.r_[np.ones(len(ip), dtype=np.int8), np.zeros(len(ineg), dtype=np.int8)]
        perm = rng.permutation(len(y_c))
        sp = int(0.8 * len(y_c))
        clf = lgb.LGBMClassifier(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            min_child_samples=200,
            n_jobs=16,
            random_state=42,
            verbose=-1,
        )
        clf.fit(X_c[perm[:sp]], y_c[perm[:sp]])
        adv = roc_auc_score(y_c[perm[sp:]], clf.predict_proba(X_c[perm[sp:]])[:, 1])
        sc_va = clf.predict_proba(X_va_clean, raw_score=True).astype(np.float64)
        auc_all = lab.per_feed_auc(va['code'], va['tgt'], sc_va, va_sc)
        auc_dp = lab.per_feed_auc(va['code'], va['tgt'], sc_va, va_sc & (va['M'] > 78))
        print(
            f'\n  [{cname}] adv_AUC={adv:.4f} | ZERO-SHOT val click AUC: all={auc_all:.4f}, M>78={auc_dp:.4f}',
            flush=True,
        )
        z_sc = zfeed(va['code'], sc_va)
        for alpha in [-0.05, -0.02, 0.02, 0.05]:
            eval_vs_base(
                va['code'], va['tgt'], f4_k4 + alpha * z_sc, f4_k4, va_sc, va['M'], hm6, days3, f'k4 alpha={alpha:+.2f}'
            )

    print('\n================ TEST 2: ANTI-BERKSON TRAINING A/B (ZERO VAL LABELS!) ================', flush=True)

    ab_cols = [
        'f1',
        'f2',
        'f3',
        'f4',
        'f5',
        'cp0',
        'cp1',
        'cp2',
        'is_cold',
        'has_emb',
        'cos_uemb',
        'cat_in_hist',
        'cat_hist_cnt',
        'cat_hist_rec',
        'h_max_cos',
        'h_mean5_cos',
        'h_samecat_max_cos',
        'h_hi_intent_max_cos',
        'h_recent10_max_cos',
        'uemb_perp_cos',
        'z_f1',
        'z_f2',
        'z_f3',
        'z_f4',
        'z_f5',
        'z_cp0',
        'z_cos_uemb',
        'z_h_max_cos',
        'z_uemb_perp_cos',
        'cat_pool_share',
        'zcat_f1',
        'zcat_f3',
        'zcat_f4',
        'zcat_f5',
        'zcat_cos_uemb',
    ]

    nf_tr = len(tr['fid'])
    tr_cnt = np.bincount(tr['code'], minlength=nf_tr)
    tr_pos_cnt = np.bincount(tr['code'], weights=(tr['tgt'] > 0.5), minlength=nf_tr)
    tr_starts = np.zeros(nf_tr + 1, dtype=np.int64)
    tr_starts[1:] = np.cumsum(tr_cnt)
    tr_valid_f = np.flatnonzero(tr_pos_cnt > 0)

    X_tr_all = np.column_stack([tr_X[c] for c in ab_cols]).astype(np.float32)
    X_va_ab4 = np.column_stack([va_X[c] for c in ab_cols]).astype(np.float32)
    X_va_ab7 = np.column_stack([va_X7[c] for c in ab_cols]).astype(np.float32)

    p_clip = np.clip(tr['pos'], 0, 299)
    pos_cnts = np.bincount(p_clip[tr_prod_row], minlength=300).astype(np.float64) + 50.0
    pos_clks = np.bincount(p_clip[tr_prod_row], weights=tr['tgt'][tr_prod_row], minlength=300) + 1.0
    ctr_pos = pos_clks / pos_cnts

    log_exam = np.log(np.clip(ctr_pos / ctr_pos[0], 0.05, 1.0))

    tr_row_mask = np.isin(tr['code'], tr_valid_f)
    X_tr_v = X_tr_all[tr_row_mask]
    y_tr_v = (tr['tgt'][tr_row_mask] > 0.5).astype(int)
    grp_tr_v = tr_cnt[tr_valid_f].tolist()
    dom_tr_v = tr['dom'][tr_valid_f]
    pos_tr_v = p_clip[tr_row_mask]
    off_tr_v = log_exam[pos_tr_v]

    def train_and_eval_ab(name, X_fit, y_fit, grp_fit, init_sc=None, feed_w=None):
        m = lgb.LGBMRanker(
            objective='rank_xendcg',
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            n_jobs=16,
            random_state=42,
            verbose=-1,
        )
        kw = {'group': grp_fit}
        if init_sc is not None:
            kw['init_score'] = init_sc
        if feed_w is not None:
            kw['sample_weight'] = np.repeat(feed_w, grp_fit)
        m.fit(X_fit, y_fit, **kw)
        p4 = m.predict(X_va_ab4)
        p7 = m.predict(X_va_ab7)
        n4 = ndcg_pessimistic_per_feed(va['code'], va['tgt'], p4, cast_fp32=False)
        n7 = ndcg_pessimistic_per_feed(va['code'], va['tgt'], p7, cast_fp32=False)
        print(
            f'  [{name:34s}] val_k4={n4[va_sc].mean():.6f} (<=78:{n4[va_sc & (va["M"] <= 78)].mean():.6f} >78:{n4[va_sc & (va["M"] > 78)].mean():.6f}) | val_k7={n7[va_sc].mean():.6f}',
            flush=True,
        )
        return p4, p7

    p4_t0, p7_t0 = train_and_eval_ab('T0_baseline_standard', X_tr_v, y_tr_v, grp_tr_v)

    p4_t1, p7_t1 = train_and_eval_ab('T1_PAL_exposure_offset', X_tr_v, y_tr_v, grp_tr_v, init_sc=off_tr_v)

    p4_t1b, p7_t1b = train_and_eval_ab('T1b_PAL_half_offset(0.5)', X_tr_v, y_tr_v, grp_tr_v, init_sc=0.5 * off_tr_v)

    w_dom = np.clip(dom_tr_v / np.maximum(1.0 - dom_tr_v, 0.05), 0.25, 4.0)
    p4_t2, p7_t2 = train_and_eval_ab('T2_domain_reweight(dom)', X_tr_v, y_tr_v, grp_tr_v, feed_w=w_dom)

    print('  Building T3 Anti-Berkson Deep-Pool Injected training set...', flush=True)

    deep_pool_rows = np.flatnonzero((tr['pos'] >= 78) & (tr['tgt'] < 0.5))
    inj_X_list, inj_y_list, inj_grp_list, inj_off_list = [], [], [], []

    cur_v = 0
    for fi_idx, fi in enumerate(tr_valid_f):
        m = int(tr_cnt[fi])
        Xm = X_tr_v[cur_v : cur_v + m]
        ym = y_tr_v[cur_v : cur_v + m]
        om = off_tr_v[cur_v : cur_v + m]
        cur_v += m
        k_inj = min(40, max(10, m // 3))
        samp = rng.choice(deep_pool_rows, size=k_inj, replace=False)
        X_inj = X_tr_all[samp].copy()

        for cname_c in (
            'cos_uemb',
            'h_max_cos',
            'h_mean5_cos',
            'h_samecat_max_cos',
            'h_hi_intent_max_cos',
            'h_recent10_max_cos',
            'uemb_perp_cos',
            'z_cos_uemb',
            'z_h_max_cos',
            'z_uemb_perp_cos',
        ):
            ci = ab_cols.index(cname_c)
            X_inj[:, ci] *= 0.35
        ci_cat = ab_cols.index('cat_in_hist')
        X_inj[:, ci_cat] *= 0.25
        inj_X_list.append(np.vstack([Xm, X_inj]))
        inj_y_list.append(np.r_[ym, np.zeros(k_inj, dtype=int)])
        inj_grp_list.append(m + k_inj)
        inj_off_list.append(np.r_[om, np.full(k_inj, log_exam[120], dtype=np.float64)])
    X_tr_inj = np.vstack(inj_X_list)
    y_tr_inj = np.concatenate(inj_y_list)
    off_tr_inj = np.concatenate(inj_off_list)
    p4_t3, p7_t3 = train_and_eval_ab('T3_AntiBerkson_DeepNegInject', X_tr_inj, y_tr_inj, inj_grp_list)
    p4_t4, p7_t4 = train_and_eval_ab(
        'T4_DeepNegInject+PAL0.5+DomW', X_tr_inj, y_tr_inj, inj_grp_list, init_sc=0.5 * off_tr_inj, feed_w=w_dom
    )

    print('\n  -- Paired 6-halves x 3-days vs T0_baseline_standard (val_k4) --', flush=True)
    for nm, p4 in [
        ('T1_PAL_offset', p4_t1),
        ('T1b_PAL_0.5', p4_t1b),
        ('T2_dom_reweight', p4_t2),
        ('T3_DeepNegInject', p4_t3),
        ('T4_Combo', p4_t4),
    ]:
        eval_vs_base(va['code'], va['tgt'], p4, p4_t0, va_sc, va['M'], hm6, days3, nm)

    print('\n================ TEST 3: EVENT-TYPED HISTORY GRAPH + 32x4 EMBEDDING GEOMETRY ================', flush=True)
    val_df = pl.concat(
        [
            pl.read_parquet(
                f,
                columns=[
                    'feed_id',
                    'user_id',
                    'timestamp',
                    'item_id',
                    'history__item_id',
                    'history__event_type',
                    'target',
                ],
            )
            for f in sorted(glob.glob(str(DATA / 'val/impressions/*.parquet')))
        ]
    )
    h_u = (
        val_df.select(['user_id', 'history__item_id', 'history__event_type'])
        .explode(['history__item_id', 'history__event_type'])
        .unique()
    )
    item_et_agg = (
        h_u.group_by('history__item_id')
        .agg(
            [
                pl.len().alias('h_u_tot'),
                (pl.col('history__event_type') == 1).sum().alias('h_et1'),
                (pl.col('history__event_type') == 2).sum().alias('h_et2'),
                (pl.col('history__event_type') == 3).sum().alias('h_et3'),
                (pl.col('history__event_type') >= 4).sum().alias('h_et4p'),
            ]
        )
        .rename({'history__item_id': 'item_id'})
        .with_columns(pl.col('item_id').cast(pl.Int64))
    )
    va_tbl = (
        pl.DataFrame(
            {
                'feed_id': np.repeat(va['fid'], va['M']),
                'item_id': va['item'].astype(np.int64),
                'tgt': va['tgt'],
                'sc': va_sc_row,
            }
        )
        .join(item_et_agg, on='item_id', how='left')
        .fill_null(0)
    )
    sc_tbl = va_tbl.filter(pl.col('sc'))
    print(f'  Val base CTR = {float(sc_tbl["tgt"].mean()) * 100:.3f}%')
    for col in ['h_u_tot', 'h_et1', 'h_et2', 'h_et3', 'h_et4p']:
        m1 = sc_tbl.filter(pl.col(col) >= 1)
        m3 = sc_tbl.filter(pl.col(col) >= 3)
        print(
            f'    {col:8s} >=1: cov={m1.height / sc_tbl.height * 100:5.2f}%, CTR={m1["tgt"].mean() * 100 if m1.height else 0:5.2f}% | >=3: cov={m3.height / sc_tbl.height * 100:5.2f}%, CTR={m3["tgt"].mean() * 100 if m3.height else 0:5.2f}%'
        )

    emb_va = lab.load_emb_memmap('val')

    sample_e = emb_va[:100000].astype(np.float32)
    ch0, ch1, ch2, ch3 = (sample_e[:, k::4].ravel() for k in range(4))
    c01 = np.corrcoef(ch0, ch1)[0, 1]
    c02 = np.corrcoef(ch0, ch2)[0, 1]
    c03 = np.corrcoef(ch0, ch3)[0, 1]
    c23 = np.corrcoef(ch2, ch3)[0, 1]

    def _fit_quad_sign_axis(sample: np.ndarray) -> np.ndarray:
        blocks = sample.reshape(-1, 4).astype(np.float64)
        _, vecs = np.linalg.eigh((blocks.T @ blocks) / len(blocks))
        axis = np.where(vecs[:, -1] >= 0.0, 0.5, -0.5).astype(np.float32)
        return -axis if axis[0] < 0.0 else axis

    quad_w = _fit_quad_sign_axis(sample_e)

    def _project_quad_blocks(arr: np.ndarray, w: np.ndarray = quad_w) -> np.ndarray:
        a = arr.astype(np.float32)
        return w[0] * a[:, 0::4] + w[1] * a[:, 1::4] + w[2] * a[:, 2::4] + w[3] * a[:, 3::4]

    with np.load(STORE / 'val/cand.npz') as cc:
        va_eidx = cc['eidx'].astype(np.int64)
    with np.load(STORE / 'val/feeds.npz') as ff:
        va_uemb = ff['uemb'].astype(np.float32)
    has_e = (va_eidx >= 0) & (va_eidx < len(emb_va))
    c32 = np.zeros((len(va_eidx), 32), dtype=np.float32)
    c32[has_e] = _project_quad_blocks(emb_va[va_eidx[has_e]])
    c32 /= np.maximum(np.linalg.norm(c32, axis=1, keepdims=True), 1e-8)
    u32 = _project_quad_blocks(va_uemb)
    u32 /= np.maximum(np.linalg.norm(u32, axis=1, keepdims=True), 1e-8)
    cos32 = (c32 * u32[va['code']]).sum(axis=1)

    print(f'  128D->(32,4) inner-quad correlations: c01={c01:+.4f}, c02={c02:+.4f}, c03={c03:+.4f}, c23={c23:+.4f}')
    print(
        f'  per-feed AUC on val: cos128={lab.per_feed_auc(va["code"], va["tgt"], va_X["cos_uemb"], va_sc):.4f} | cos32={lab.per_feed_auc(va["code"], va["tgt"], cos32, va_sc):.4f} | diff={lab.per_feed_auc(va["code"], va["tgt"], cos32 - va_X["cos_uemb"], va_sc):.4f}',
        flush=True,
    )

    print(
        '\n================ TEST 4: 5-FOLD USER-OOF rank_xendcg(init_score=final4) OVER FINAL4 ================',
        flush=True,
    )
    nf_v = len(va['fid'])
    cnt_v = np.bincount(va['code'], minlength=nf_v)
    starts_v = np.zeros(nf_v + 1, dtype=np.int64)
    starts_v[1:] = np.cumsum(cnt_v)
    uid_key = np.where(va['uid'] != 0, va['uid'], -va['fid'])
    fold_feed = (np.abs(uid_key * np.int64(2654435761)) % 5).astype(np.int32)
    fold_row = fold_feed[va['code']]

    for reg_name, va_Xd, base_sc, r3_sc, ab_p in [
        ('val_k4', va_X, f4_k4, r3_k4, p4_t4),
        ('val_k7', va_X7, f4_k7, r3_k7, p7_t4),
    ]:
        z_b = zfeed(va['code'], base_sc)
        r_b = lab.group_pct_rank(va['code'], base_sc, nf_v)
        fc_key = va['code'] * 100000 + (va['cat'].astype(np.int64) % 100000)
        _, fc_inv = np.unique(fc_key, return_inverse=True)
        n_fc = int(fc_inv.max()) + 1
        zcat_b = lab.group_z(fc_inv, base_sc, n_fc)
        z_ab = zfeed(va['code'], ab_p)
        z_r3 = zfeed(va['code'], r3_sc)
        z_c32 = zfeed(va['code'], cos32)

        s2_feats = [
            'f1',
            'f2',
            'f3',
            'f4',
            'f5',
            'cp0',
            'cp1',
            'is_cold',
            'cos_uemb',
            'cat_in_hist',
            'h_max_cos',
            'h_samecat_max_cos',
            'h_hi_intent_max_cos',
            'uemb_perp_cos',
            'z_f1',
            'z_f3',
            'z_f4',
            'z_f5',
            'z_cp0',
            'z_cos_uemb',
            'z_h_max_cos',
            'z_uemb_perp_cos',
            'cat_pool_share',
            'zcat_f1',
            'zcat_f4',
            'zcat_f5',
            'zcat_cos_uemb',
        ]
        X_s2 = np.column_stack(
            [va_Xd[c] for c in s2_feats]
            + [
                z_b,
                r_b,
                zcat_b,
                z_r3,
                z_ab,
                z_c32,
                z_c32 - va_Xd['z_cos_uemb'],
                np.log1p(va['M'][va['code']]),
                np.log1p(va['H'][va['code']]),
            ]
        ).astype(np.float32)
        names_s2 = s2_feats + [
            'z_base',
            'r_base',
            'zcat_base',
            'z_r3',
            'z_anti_berkson_tr',
            'z_cos32',
            'cos32_diff',
            'logM',
            'logH',
        ]

        oof_sc = np.zeros(len(base_sc), dtype=np.float64)
        for fk in range(5):
            tr_fids = np.flatnonzero(va_sc & (fold_feed != fk))
            tr_idx_l, tr_grp = [], []
            for fi in tr_fids:
                a, b = starts_v[fi], starts_v[fi + 1]
                tr_idx_l.append(np.arange(a, b))
                tr_grp.append(b - a)
            tr_idx = np.concatenate(tr_idx_l)
            te_m = fold_row == fk
            rk = lgb.LGBMRanker(
                objective='rank_xendcg',
                n_estimators=120,
                learning_rate=0.03,
                num_leaves=15,
                max_depth=4,
                min_child_samples=200,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.7,
                reg_lambda=20.0,
                n_jobs=16,
                random_state=42 + fk,
                verbose=-1,
            )
            rk.fit(X_s2[tr_idx], (va['tgt'][tr_idx] > 0.5).astype(int), group=tr_grp, init_score=1.5 * z_b[tr_idx])
            oof_sc[te_m] = 1.5 * z_b[te_m] + rk.predict(X_s2[te_m])

        print(f'\n  [{reg_name}] rank_xendcg(init=1.5*z_final4) 5-fold User-OOF:', flush=True)
        eval_vs_base(va['code'], va['tgt'], oof_sc, base_sc, va_sc, va['M'], hm6, days3, 'OOF_xendcg_full')
        for alpha in [0.25, 0.50]:
            bl = 1.5 * z_b + alpha * (oof_sc - 1.5 * z_b)
            eval_vs_base(
                va['code'], va['tgt'], bl, base_sc, va_sc, va['M'], hm6, days3, f'OOF_xendcg_damped_{alpha:.2f}'
            )
        imp = sorted(zip(rk.feature_importances_, names_s2), reverse=True)[:12]
        print('    Top residual features:', ', '.join(f'{c}({v})' for v, c in imp), flush=True)

    print(f'\nALL PART 2 DONE in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
