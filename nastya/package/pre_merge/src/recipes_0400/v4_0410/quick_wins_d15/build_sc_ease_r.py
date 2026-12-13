from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from recipes_0400.v4_0410.quick_wins_d15.build_orthogonal_features_d23 import (
    _zfeed_vec,
    compute_ease_r_matrix,
)
from recipes_0400.v4_0410.quick_wins_d15.eval_d1_d2_d4_over_final6 import (
    audit_vs_ref,
    make_user_folds,
    zfeed_coff,
)


def fit_spherical_kmeans(
    X: np.ndarray, k: int, n_iters: int = 15, seed: int = 42, batch_size: int = 32768
) -> np.ndarray:
    """Fast vectorized mini-batch spherical k-means returning L2-normalized (k, d) centroids."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    idx = rng.choice(n, size=min(k, n), replace=False)
    C = X[idx].astype(np.float32, copy=True)
    C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-8)

    for it in range(n_iters):
        b_idx = rng.choice(n, size=min(batch_size, n), replace=False)
        Xb = X[b_idx]

        assign = np.argmax(Xb @ C.T, axis=1)
        new_C = np.zeros_like(C)
        counts = np.bincount(assign, minlength=k)
        np.add.at(new_C, assign, Xb)
        non_empty = counts > 0

        new_C[non_empty] /= np.maximum(np.linalg.norm(new_C[non_empty], axis=1, keepdims=True), 1e-8)
        C[non_empty] = 0.25 * C[non_empty] + 0.75 * new_C[non_empty]
        C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-8)
    return C


def fit_rq2_codebooks(X: np.ndarray, k1: int = 64, k2: int = 64, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Fit 2-level Residual Spherical Quantization (k1 x k2 = 4096 semantic clusters)."""
    C1 = fit_spherical_kmeans(X, k=k1, n_iters=18, seed=seed, batch_size=65536)
    a1 = np.argmax(X @ C1.T, axis=1)
    R = X - C1[a1]
    R /= np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-8)
    C2 = fit_spherical_kmeans(R, k=k2, n_iters=18, seed=seed + 1, batch_size=65536)
    return C1, C2


def assign_clusters_memmap(
    emb_path: str,
    C_flat: np.ndarray,
    C1: np.ndarray,
    C2: np.ndarray,
    chunk: int = 131072,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign every vector in an int8 (N, 128) memmap to flat (K=1024) and RQ2 (K=4096) cluster IDs."""
    sz = os.path.getsize(emb_path)
    N = sz // 128
    E = np.memmap(emb_path, dtype=np.int8, mode='r', shape=(N, 128))
    cid_flat = np.empty(N, dtype=np.int16)
    cid_rq2 = np.empty(N, dtype=np.int16)
    k2 = C2.shape[0]
    C_flat_T = C_flat.T.copy()
    C1_T = C1.T.copy()
    C2_T = C2.T.copy()

    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        X = E[a:b].astype(np.float32)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
        cid_flat[a:b] = np.argmax(X @ C_flat_T, axis=1).astype(np.int16)
        a1 = np.argmax(X @ C1_T, axis=1)
        R = X - C1[a1]
        R /= np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-8)
        a2 = np.argmax(R @ C2_T, axis=1)
        cid_rq2[a:b] = (a1 * k2 + a2).astype(np.int16)
    return cid_flat, cid_rq2


def accumulate_gram_batched(
    gram: np.ndarray,
    lists_of_cids: list[np.ndarray],
    weight: float = 1.0,
    batch_size: int = 2048,
) -> None:
    """Fast BLAS SGEMM accumulation of G += w * X^T X for binary user-cluster incidence rows."""
    k = gram.shape[0]
    n = len(lists_of_cids)
    X_buf = np.zeros((batch_size, k), dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        bs = end - start
        X = X_buf[:bs]
        X.fill(0.0)
        for r, cids in enumerate(lists_of_cids[start:end]):
            if len(cids) > 0:
                X[r, cids] = 1.0
        gram += (weight * (X.T @ X)).astype(np.float32)


def _score_sc_ease_split(
    comp_dir: str,
    split: str,
    cid_flat_map: np.ndarray,
    cid_rq2_map: np.ndarray,
    B_1024_s: np.ndarray,
    B_1024_m: np.ndarray,
    B_4096_s: np.ndarray,
    B_4096_m: np.ndarray,
) -> pl.DataFrame:
    files = sorted(glob.glob(f'{comp_dir}/{split}/impressions/*.parquet'))
    cols = ['feed_id', 'item_id', 'item_id__embedding_idx', 'history__item_id__embedding_idx', 'history__event_type']
    df_f = pl.scan_parquet(files).select(cols).collect().sort('feed_id')

    h_eidxs = [
        np.asarray(x if x is not None else [], dtype=np.int32)
        for x in df_f['history__item_id__embedding_idx'].to_list()
    ]
    h_typs = [np.asarray(x if x is not None else [], dtype=np.int8) for x in df_f['history__event_type'].to_list()]
    lens = df_f['item_id'].list.len().to_numpy().astype(np.int64)
    coff = np.zeros(len(lens) + 1, dtype=np.int64)
    np.cumsum(lens, out=coff[1:])

    flat = df_f.drop(['history__item_id__embedding_idx', 'history__event_type']).explode(
        ['item_id', 'item_id__embedding_idx']
    )
    c_eidx = flat['item_id__embedding_idx'].to_numpy().astype(np.int64)
    c_f = cid_flat_map[c_eidx]
    c_q = cid_rq2_map[c_eidx]
    n = len(c_eidx)

    out = {
        'sc1k_s_sum': np.zeros(n, dtype=np.float32),
        'sc1k_s_max': np.zeros(n, dtype=np.float32),
        'sc1k_s_rec': np.zeros(n, dtype=np.float32),
        'sc1k_s_min': np.zeros(n, dtype=np.float32),
        'sc1k_m_sum': np.zeros(n, dtype=np.float32),
        'sc1k_m_rec': np.zeros(n, dtype=np.float32),
        'sc1k_self_cnt': np.zeros(n, dtype=np.float32),
        'sc1k_self_rec': np.zeros(n, dtype=np.float32),
        'sc4k_s_sum': np.zeros(n, dtype=np.float32),
        'sc4k_s_max': np.zeros(n, dtype=np.float32),
        'sc4k_s_rec': np.zeros(n, dtype=np.float32),
        'sc4k_s_min': np.zeros(n, dtype=np.float32),
        'sc4k_m_sum': np.zeros(n, dtype=np.float32),
        'sc4k_m_rec': np.zeros(n, dtype=np.float32),
        'sc4k_self_cnt': np.zeros(n, dtype=np.float32),
        'sc4k_self_rec': np.zeros(n, dtype=np.float32),
    }

    max_eidx = len(cid_flat_map)
    for fi in range(len(coff) - 1):
        a, b = int(coff[fi]), int(coff[fi + 1])
        he = h_eidxs[fi]
        if len(he) == 0:
            continue
        valid = (he >= 0) & (he < max_eidx)
        if not valid.any():
            continue
        he = he[valid]
        ht = h_typs[fi][valid] if len(h_typs[fi]) == len(valid) else np.zeros(len(he), dtype=np.int8)
        hlen = len(he)
        rec_w = np.exp(-0.04 * (hlen - 1 - np.arange(hlen, dtype=np.float32))) * np.where(ht > 0, 1.4, 1.0).astype(
            np.float32
        )

        hf = cid_flat_map[he]
        hq = cid_rq2_map[he]
        cf = c_f[a:b]
        cq = c_q[a:b]

        uhf = np.unique(hf)
        uhq = np.unique(hq)

        M1s = B_1024_s[np.ix_(uhf, cf)]
        M1m = B_1024_m[np.ix_(uhf, cf)]
        out['sc1k_s_sum'][a:b] = M1s.sum(axis=0)
        out['sc1k_s_max'][a:b] = M1s.max(axis=0)
        out['sc1k_s_min'][a:b] = M1s.min(axis=0)
        out['sc1k_m_sum'][a:b] = M1m.sum(axis=0)

        w1 = np.zeros(len(uhf), dtype=np.float32)
        pos1 = np.searchsorted(uhf, hf)
        np.add.at(w1, pos1, rec_w)
        out['sc1k_s_rec'][a:b] = w1 @ M1s
        out['sc1k_m_rec'][a:b] = w1 @ M1m

        cnt1 = np.bincount(pos1, minlength=len(uhf)).astype(np.float32)
        idx_self1 = np.searchsorted(uhf, cf)
        hit1 = (idx_self1 < len(uhf)) & (uhf[np.minimum(idx_self1, len(uhf) - 1)] == cf)
        out['sc1k_self_cnt'][a:b] = np.where(hit1, np.log1p(cnt1[np.minimum(idx_self1, len(uhf) - 1)]), 0.0)
        out['sc1k_self_rec'][a:b] = np.where(hit1, w1[np.minimum(idx_self1, len(uhf) - 1)], 0.0)

        M4s = B_4096_s[np.ix_(uhq, cq)]
        M4m = B_4096_m[np.ix_(uhq, cq)]
        out['sc4k_s_sum'][a:b] = M4s.sum(axis=0)
        out['sc4k_s_max'][a:b] = M4s.max(axis=0)
        out['sc4k_s_min'][a:b] = M4s.min(axis=0)
        out['sc4k_m_sum'][a:b] = M4m.sum(axis=0)

        w4 = np.zeros(len(uhq), dtype=np.float32)
        pos4 = np.searchsorted(uhq, hq)
        np.add.at(w4, pos4, rec_w)
        out['sc4k_s_rec'][a:b] = w4 @ M4s
        out['sc4k_m_rec'][a:b] = w4 @ M4m
        cnt4 = np.bincount(pos4, minlength=len(uhq)).astype(np.float32)
        idx_self4 = np.searchsorted(uhq, cq)
        hit4 = (idx_self4 < len(uhq)) & (uhq[np.minimum(idx_self4, len(uhq) - 1)] == cq)
        out['sc4k_self_cnt'][a:b] = np.where(hit4, np.log1p(cnt4[np.minimum(idx_self4, len(uhq) - 1)]), 0.0)
        out['sc4k_self_rec'][a:b] = np.where(hit4, w4[np.minimum(idx_self4, len(uhq) - 1)], 0.0)

    for k in ('sc1k_s_sum', 'sc1k_s_rec', 'sc4k_s_sum', 'sc4k_s_rec', 'sc4k_m_rec', 'sc4k_s_min'):
        out[f'{k}_z'] = _zfeed_vec(out[k], coff)

    return pl.DataFrame({'feed_id': flat['feed_id'], 'item_id': flat['item_id'], **out})


def _eval_res_lgbm(X_va, X_te, b, tag: str, kappa: float = 1.5):
    va_fid, va_uid, va_ts, va_coff = b['va_fid'], b['va_uid'], b['va_ts'], b['va_coff']
    va_tgt = b['va_tgt']
    va_sc = b['va_sc'].astype(bool) if 'va_sc' in b else None
    te_coff = b['te_coff']
    f6_z = {r: zfeed_coff(va_coff, b[f'f6_{r}']) for r in ('fresh', 'pub_k4', 'priv_k7', 'x2off_k7')}

    folds = make_user_folds(va_uid, va_fid, 5)
    lens = np.diff(va_coff).astype(np.int32)
    y_all = (va_tgt > 0.5).astype(np.int32)

    oof_delta = {r: np.zeros(len(va_tgt), dtype=np.float64) for r in f6_z}
    test_delta = np.zeros(len(b['f6_test']), dtype=np.float64)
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
    best_iters = []
    for fk in range(5):
        tr_f = np.flatnonzero(folds != fk)
        va_f = np.flatnonzero(folds == fk)
        tr_r = np.repeat(folds != fk, lens)
        va_r = np.repeat(folds == fk, lens)

        X_tr = np.vstack([X_va[tr_r], X_va[tr_r]])
        y_tr = np.concatenate([y_all[tr_r], y_all[tr_r]])
        init_tr = np.concatenate([kappa * f6_z['pub_k4'][tr_r], kappa * f6_z['priv_k7'][tr_r]])
        g_tr = np.concatenate([lens[tr_f], lens[tr_f]])

        dtr = lgb.Dataset(X_tr, label=y_tr, group=g_tr, init_score=init_tr, free_raw_data=True)
        dva = lgb.Dataset(
            X_va[va_r],
            label=y_all[va_r],
            group=lens[va_f],
            init_score=kappa * f6_z['priv_k7'][va_r],
            reference=dtr,
            free_raw_data=True,
        )
        booster = lgb.train(
            params, dtr, num_boost_round=300, valid_sets=[dva], callbacks=[lgb.early_stopping(30, verbose=False)]
        )
        best_iters.append(int(booster.best_iteration))
        pv = booster.predict(X_va[va_r], num_iteration=booster.best_iteration)
        for r in f6_z:
            oof_delta[r][va_r] = pv
        test_delta += booster.predict(X_te, num_iteration=booster.best_iteration) / 5.0

    cand = {r: kappa * f6_z[r] + oof_delta[r] for r in f6_z}
    aud = audit_vs_ref(va_coff, va_tgt, va_uid, va_fid, va_ts, cand, f6_z, scored_mask=va_sc)
    print(f'\n=== [{tag} OVER REAL final6] (iters={best_iters}) ===', flush=True)
    for r, m in aud.items():
        print(
            f'  {r:10s}: ndcg={m["ndcg"]:.6f} ref={m["ref"]:.6f} delta={m["delta"]:+.6f} halves={m["halves_pos"]} days={m["days_pos"]}',
            flush=True,
        )
    return oof_delta['priv_k7'].astype(np.float32), test_delta.astype(np.float32), aud, best_iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--bundle', required=True)
    ap.add_argument(
        '--ease-v2-dir', default='', help='Optional dir with ease_v2_feats_{val,test}.parquet for combined audit'
    )
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--train-only-features', action='store_true')
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    comp = args.data

    print('[SC-EASE] Step 1: Sampling 300k embeddings & fitting K=1024 + RQ2(64x64=4096) codebooks...', flush=True)
    rng = np.random.default_rng(42)
    samples = []
    for sp, n_s in (('train', 150000), ('val', 75000), ('test', 75000)):
        if args.train_only_features and sp != 'train':
            continue
        p = f'{comp}/{sp}/item_embeddings/data.memmap'
        N = os.path.getsize(p) // 128
        E = np.memmap(p, dtype=np.int8, mode='r', shape=(N, 128))
        idx = rng.choice(N, size=min(n_s, N), replace=False)
        X = E[idx].astype(np.float32)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
        samples.append(X)
    X_samp = np.vstack(samples)
    del samples
    C_flat = fit_spherical_kmeans(X_samp, k=1024, n_iters=16, seed=42, batch_size=65536)
    C1, C2 = fit_rq2_codebooks(X_samp, k1=64, k2=64, seed=42)
    del X_samp
    gc.collect()
    print(f'[SC-EASE] Fitted codebooks in {time.time() - t0:.1f}s', flush=True)

    print('[SC-EASE] Step 2: Assigning all train/val/test embeddings to K=1024 & K=4096...', flush=True)
    cid_maps = {}
    for sp in ('train', 'val') if args.train_only_features else ('train', 'val', 'test'):
        cf, cq = assign_clusters_memmap(f'{comp}/{sp}/item_embeddings/data.memmap', C_flat, C1, C2)
        cid_maps[sp] = (cf, cq)
        print(
            f'  assigned {sp}: N={len(cf):,} unique_1k={len(np.unique(cf))} unique_4k={len(np.unique(cq))} [{time.time() - t0:.1f}s]',
            flush=True,
        )

    print('[SC-EASE] Step 3: Accumulating BLAS Gram matrices (K=1024 & K=4096)...', flush=True)
    G_1024 = np.zeros((1024, 1024), dtype=np.float32)
    G_4096 = np.zeros((4096, 4096), dtype=np.float32)

    plan = (
        [(f, 'train', 1.0) for f in sorted(glob.glob(f'{comp}/train/impressions/*.parquet'))[::2]]
        + [
            (f, 'val', 2.0)
            for f in sorted(glob.glob(f'{comp}/val/impressions/*.parquet'))
            if not args.train_only_features
        ]
        + [
            (f, 'test', 2.0)
            for f in sorted(glob.glob(f'{comp}/test/impressions/*.parquet'))
            if not args.train_only_features
        ]
    )
    buf_1k, buf_4k = [], []
    last_w = 1.0
    for i, (fpath, sp, w) in enumerate(plan):
        if w != last_w and buf_1k:
            accumulate_gram_batched(G_1024, buf_1k, weight=last_w)
            accumulate_gram_batched(G_4096, buf_4k, weight=last_w)
            buf_1k.clear()
            buf_4k.clear()
        last_w = w
        cf_map, cq_map = cid_maps[sp]
        max_e = len(cf_map)
        df = pl.read_parquet(fpath, columns=['history__item_id__embedding_idx'])
        for he in df['history__item_id__embedding_idx'].to_list():
            if not he:
                continue
            arr = np.asarray(he, dtype=np.int32)
            arr = arr[(arr >= 0) & (arr < max_e)]
            if len(arr) == 0:
                continue
            buf_1k.append(np.unique(cf_map[arr]))
            buf_4k.append(np.unique(cq_map[arr]))
        if len(buf_1k) >= 8192:
            accumulate_gram_batched(G_1024, buf_1k, weight=w)
            accumulate_gram_batched(G_4096, buf_4k, weight=w)
            buf_1k.clear()
            buf_4k.clear()
        if (i + 1) % 64 == 0 or (i + 1) == len(plan):
            print(f'  [gram] {i + 1}/{len(plan)} files [{time.time() - t0:.1f}s]', flush=True)
    if buf_1k:
        accumulate_gram_batched(G_1024, buf_1k, weight=last_w)
        accumulate_gram_batched(G_4096, buf_4k, weight=last_w)

    print('[SC-EASE] Step 4: Solving 4 closed-form EASE^R matrices (1024 & 4096, sharp & smooth)...', flush=True)
    B_1024_s = compute_ease_r_matrix(G_1024, reg=500.0)
    B_1024_m = compute_ease_r_matrix(G_1024, reg=5000.0)
    B_4096_s = compute_ease_r_matrix(G_4096, reg=300.0)
    B_4096_m = compute_ease_r_matrix(G_4096, reg=3000.0)
    del G_1024, G_4096
    gc.collect()
    print(f'[SC-EASE] Solved all 4 matrices in {time.time() - t0:.1f}s', flush=True)

    print('[SC-EASE] Step 5: Scoring val & test (100% warm + cold coverage)...', flush=True)
    val_df = _score_sc_ease_split(
        comp, 'val', cid_maps['val'][0], cid_maps['val'][1], B_1024_s, B_1024_m, B_4096_s, B_4096_m
    )
    if args.train_only_features:
        val_df.write_parquet(out_dir / 'sc_ease_feats_val.parquet')
        return
    test_df = _score_sc_ease_split(
        comp, 'test', cid_maps['test'][0], cid_maps['test'][1], B_1024_s, B_1024_m, B_4096_s, B_4096_m
    )
    val_df.write_parquet(out_dir / 'sc_ease_feats_val.parquet')
    test_df.write_parquet(out_dir / 'sc_ease_feats_test.parquet')
    cov_v = float((val_df['sc4k_s_sum'].to_numpy() != 0).mean() * 100)
    cov_t = float((test_df['sc4k_s_sum'].to_numpy() != 0).mean() * 100)
    print(
        f'[SC-EASE] Saved features ({len(val_df.columns) - 2} cols): val_cov={cov_v:.1f}%, test_cov={cov_t:.1f}% [{time.time() - t0:.1f}s]',
        flush=True,
    )

    b = np.load(args.bundle)
    va_fid, va_M, va_iid = b['va_fid'], b['va_M'], b['va_iid']
    te_fid, te_M, te_iid = b['te_fid'], b['te_M'], b['te_iid']
    va_key = pl.DataFrame({'feed_id': np.repeat(va_fid, va_M), 'item_id': va_iid})
    te_key = pl.DataFrame({'feed_id': np.repeat(te_fid, te_M), 'item_id': te_iid})

    sc_cols = [c for c in val_df.columns if c not in ('feed_id', 'item_id')]
    jv = va_key.join(
        val_df.with_columns([pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32)]),
        on=['feed_id', 'item_id'],
        how='left',
    )
    jt = te_key.join(
        test_df.with_columns([pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32)]),
        on=['feed_id', 'item_id'],
        how='left',
    )
    X_sc_va = np.nan_to_num(np.column_stack([jv[c].to_numpy().astype(np.float32) for c in sc_cols]), nan=0.0)
    X_sc_te = np.nan_to_num(np.column_stack([jt[c].to_numpy().astype(np.float32) for c in sc_cols]), nan=0.0)

    sc_dv, sc_dt, aud_sc, it_sc = _eval_res_lgbm(X_sc_va, X_sc_te, b, 'PURE SC-EASE^R (100% cov)')
    pl.DataFrame({'feed_id': np.repeat(va_fid, va_M), 'item_id': va_iid, 'sc_ease_delta': sc_dv}).write_parquet(
        out_dir / 'sc_ease_delta_val.parquet'
    )
    pl.DataFrame({'feed_id': np.repeat(te_fid, te_M), 'item_id': te_iid, 'sc_ease_delta': sc_dt}).write_parquet(
        out_dir / 'sc_ease_delta_test.parquet'
    )

    report = {
        'val_cov_pct': round(cov_v, 2),
        'test_cov_pct': round(cov_t, 2),
        'sc_ease_n_feats': len(sc_cols),
        'sc_ease_iters': it_sc,
        'sc_ease_audit': aud_sc,
        'combined_audit': None,
    }

    if args.ease_v2_dir and (Path(args.ease_v2_dir) / 'ease_v2_feats_val.parquet').exists():
        ev_f = pl.read_parquet(Path(args.ease_v2_dir) / 'ease_v2_feats_val.parquet').with_columns(
            [pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32)]
        )
        et_f = pl.read_parquet(Path(args.ease_v2_dir) / 'ease_v2_feats_test.parquet').with_columns(
            [pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32)]
        )
        ev_cols = [c for c in ev_f.columns if c not in ('feed_id', 'item_id')]
        jev = va_key.join(ev_f, on=['feed_id', 'item_id'], how='left')
        jet = te_key.join(et_f, on=['feed_id', 'item_id'], how='left')
        X_ev_va = np.nan_to_num(np.column_stack([jev[c].to_numpy().astype(np.float32) for c in ev_cols]), nan=0.0)
        X_ev_te = np.nan_to_num(np.column_stack([jet[c].to_numpy().astype(np.float32) for c in ev_cols]), nan=0.0)
        cb_dv, cb_dt, aud_cb, it_cb = _eval_res_lgbm(
            np.hstack([X_ev_va, X_sc_va]),
            np.hstack([X_ev_te, X_sc_te]),
            b,
            'COMBINED Item-EASE^R v2 + SC-EASE^R',
        )
        pl.DataFrame(
            {'feed_id': np.repeat(va_fid, va_M), 'item_id': va_iid, 'combined_ease_delta': cb_dv}
        ).write_parquet(out_dir / 'combined_ease_delta_val.parquet')
        pl.DataFrame(
            {'feed_id': np.repeat(te_fid, te_M), 'item_id': te_iid, 'combined_ease_delta': cb_dt}
        ).write_parquet(out_dir / 'combined_ease_delta_test.parquet')
        report['combined_iters'] = it_cb
        report['combined_audit'] = aud_cb

    report['elapsed_sec'] = round(time.time() - t0, 1)
    (out_dir / 'sc_ease_report.json').write_text(json.dumps(report, indent=2))
    print(f'[SC-EASE] ALL DONE in {time.time() - t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
