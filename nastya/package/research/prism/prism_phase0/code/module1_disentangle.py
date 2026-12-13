from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import nnls

from common import (
    OUT_ROOT,
    STORE_ROOT,
    exact_feed_ndcg,
    fetch_unit_emb,
    list_train_shards,
    load_split_store,
    log,
    open_embeddings,
    upload_to_gdrive,
    within_feed_auc,
    within_feed_cat_auc,
)


def check_quad_block_structure(emb_unit: np.ndarray) -> Dict[str, float]:
    """Check 4-channel periodic block structure in 128D embeddings (32 x 4 covariance and leading component)."""
    X = emb_unit[: min(len(emb_unit), 300_000)].astype(np.float64)
    B = X.reshape(-1, 4)
    cov4 = (B.T @ B) / len(B)
    eigvals, eigvecs = np.linalg.eigh(cov4)
    order = np.argsort(-eigvals)
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    top_eig = eigvecs[:, 0]
    quad_dir = np.where(top_eig >= 0.0, 0.5, -0.5).astype(np.float64)
    if quad_dir[0] < 0.0:
        quad_dir = -quad_dir

    var_total = float(np.trace(cov4))
    var_quad = float(quad_dir @ cov4 @ quad_dir)

    top_cos = float(abs(top_eig @ quad_dir))

    per_block_top_share = []
    for j in range(32):
        Bj = X[:, 4 * j : 4 * j + 4]
        Cj = (Bj.T @ Bj) / len(Bj)
        ev = np.linalg.eigvalsh(Cj)
        per_block_top_share.append(float(ev[-1] / max(ev.sum(), 1e-12)))

    d6 = X[:, 6]
    return {
        'cov4_eigvals': [round(float(x), 6) for x in eigvals],
        'cov4_top_share': round(float(eigvals[0] / max(var_total, 1e-12)), 4),
        'quad_axis_var_share': round(float(var_quad / max(var_total, 1e-12)), 4),
        'quad_axis_cos_top_eig': round(top_cos, 4),
        'per_block_top_share_mean': round(float(np.mean(per_block_top_share)), 4),
        'per_block_top_share_max': round(float(np.max(per_block_top_share)), 4),
        'dim6_mean': round(float(d6.mean()), 4),
        'dim6_std': round(float(d6.std()), 4),
        'dim6_q10_q50_q90': [round(float(q), 4) for q in np.quantile(d6, [0.1, 0.5, 0.9])],
        'dim6_gt_0_15_frac': round(float((d6 > 0.15).mean()), 4),
        'dim6_lt_neg0_15_frac': round(float((d6 < -0.15).mean()), 4),
    }


def fit_f4_to_age_knots(train_shards: List[Path], n_knots: int = 384) -> Dict[str, np.ndarray]:
    """Recover exact monotone age_sec(f4) via NNLS on duplicate (item_id, ts, f4) pairs across train."""
    log('Fitting exact monotone f4 -> age_sec knots from duplicate item_id pairs across train...')
    selected = train_shards[::2]
    items_l, ts_l, f4_l = [], [], []
    rng = np.random.default_rng(42)
    for sh in selected:
        with np.load(sh / 'cand.npz') as c:
            it = c['item']
            f4 = c['f'][:, 3]
        with np.load(sh / 'feeds.npz') as f:
            fts = f['ts']
            c_off = f['c_off']
        M = np.diff(c_off)
        row_ts = np.repeat(fts, M)
        keep = (it > 0) & ((it & 7) == 0) & np.isfinite(f4)
        items_l.append(it[keep])
        ts_l.append(row_ts[keep])
        f4_l.append(f4[keep])
    items = np.concatenate(items_l)
    ts = np.concatenate(ts_l)
    f4 = np.concatenate(f4_l)
    log(f'  Collected {len(items):,} candidate observations (1/8 item hash across 8 train shards)')

    order = np.lexsort((ts, items))
    items, ts, f4 = items[order], ts[order], f4[order]
    same = (items[1:] == items[:-1]) & ((ts[1:] - ts[:-1]) >= 60)
    idx = np.nonzero(same)[0]
    dt = (ts[idx + 1] - ts[idx]).astype(np.float64)
    f4_a = f4[idx].astype(np.float64)
    f4_b = f4[idx + 1].astype(np.float64)
    df4 = f4_b - f4_a
    sign = 1.0 if np.median(df4) >= 0 else -1.0

    z_all = sign * f4.astype(np.float64)
    za = sign * f4_a
    zb = sign * f4_b
    clean = (zb > za + 1e-9) & (dt <= 14 * 86400)
    za, zb, dt = za[clean], zb[clean], dt[clean]
    ratio = dt / (zb - za)
    log(
        f'  Clean pairs: {len(za):,} | dt/dz quantiles [p10, p50, p90] = '
        f'[{np.quantile(ratio, 0.1):.2f}, {np.quantile(ratio, 0.5):.2f}, {np.quantile(ratio, 0.9):.2f}] '
        f'| z min/p01/p50/max = [{z_all.min():.6g}, {np.quantile(z_all, 0.01):.6g}, {np.quantile(z_all, 0.5):.6g}, {z_all.max():.6g}]'
    )

    if len(za) > 400_000:
        sub = rng.choice(len(za), 400_000, replace=False)
        za, zb, dt = za[sub], zb[sub], dt[sub]

    scale_med = float(np.median(dt / (zb - za)))
    lin_err = np.abs(scale_med * (zb - za) - dt)
    log(
        f'  Linear test (age = {scale_med:.2f} * (z - z0)): med_err={np.median(lin_err):.2f}s, p90={np.quantile(lin_err, 0.9):.2f}s'
    )

    z_mid = 0.5 * (za + zb)
    log_r = np.log(np.maximum(dt / (zb - za), 1e-6))

    A_exp = np.column_stack([np.ones_like(z_mid), z_mid])
    coef_exp, _, _, _ = np.linalg.lstsq(A_exp, log_r, rcond=None)
    c0, c1 = float(coef_exp[0]), float(coef_exp[1])
    if abs(c1) > 1e-4:
        pred_exp = (np.exp(c0) / c1) * (np.exp(np.clip(c1 * zb, -50, 50)) - np.exp(np.clip(c1 * za, -50, 50)))
        exp_err = np.abs(pred_exp - dt)
        log(
            f'  Exp test (c0={c0:.4f}, c1={c1:.6f}): med_err={np.median(exp_err):.2f}s, p90={np.quantile(exp_err, 0.9):.2f}s'
        )

    qs = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, 0.05, 48),
                np.linspace(0.05, 0.95, n_knots - 80),
                np.linspace(0.95, 1.0, 32),
            ]
        )
    )
    knots = np.unique(np.quantile(z_all, qs))
    K = len(knots) - 1
    dz = np.diff(knots)

    AtA = np.zeros((K, K), dtype=np.float64)
    Atb = np.zeros(K, dtype=np.float64)
    chunk_sz = 20_000
    for s in range(0, len(za), chunk_sz):
        e = min(s + chunk_sz, len(za))
        za_c = za[s:e, None]
        zb_c = zb[s:e, None]
        dt_c = dt[s:e]
        lo = np.maximum(za_c, knots[None, :-1])
        hi = np.minimum(zb_c, knots[None, 1:])
        A_c = np.maximum(0.0, hi - lo) / np.maximum(dz[None, :], 1e-12)
        w_c = 1.0 / np.sqrt(np.maximum(dt_c, 300.0))
        Aw = A_c * w_c[:, None]
        AtA += Aw.T @ Aw
        Atb += Aw.T @ (dt_c * w_c)

    reg_lam = 1e-4
    for k in range(K - 1):
        a0 = reg_lam / max(dz[k], 1e-9)
        a1 = -reg_lam / max(dz[k + 1], 1e-9)
        AtA[k, k] += a0 * a0
        AtA[k + 1, k + 1] += a1 * a1
        AtA[k, k + 1] += a0 * a1
        AtA[k + 1, k] += a0 * a1

    eigv, eigu = np.linalg.eigh(AtA)
    eigv = np.maximum(eigv, 1e-12)
    R_fac = np.sqrt(eigv)[:, None] * eigu.T
    rhs_fac = (eigu.T @ Atb) / np.sqrt(eigv)
    delta_age, _ = nnls(R_fac, rhs_fac)
    age_knots = np.concatenate([[0.0], np.cumsum(delta_age)])

    pred_dt = np.interp(zb, knots, age_knots) - np.interp(za, knots, age_knots)
    err = np.abs(pred_dt - dt)
    log(
        f'  f4->age 384-knot NNLS train-pair |err|: median={np.median(err):.2f}s, p90={np.quantile(err, 0.9):.2f}s, '
        f'RMSE={np.sqrt(np.mean(err**2)):.2f}s | max_age={age_knots[-1] / 86400:.1f}d'
    )

    if abs(c1) > 1e-4 and float(np.median(exp_err)) < 0.5 * float(np.median(err)):
        log('  -> Exact exponential analytical curve beats NNLS! Evaluating exact curve on dense 2048-point table...')
        knots_dense = np.linspace(float(z_all.min()), float(z_all.max()), 2048)
        age_dense = (np.exp(c0) / c1) * (
            np.exp(np.clip(c1 * knots_dense, -50, 50)) - np.exp(np.clip(c1 * knots_dense[0], -50, 50))
        )
        knots, age_knots = knots_dense, np.maximum(0.0, age_dense)
    return {
        'sign': np.array(sign, dtype=np.float64),
        'z_knots': knots.astype(np.float64),
        'age_knots': age_knots.astype(np.float64),
        'train_med_err_sec': np.array(float(np.median(err)), dtype=np.float64),
        'train_rmse_sec': np.array(float(np.sqrt(np.mean(err**2))), dtype=np.float64),
    }


def apply_f4_to_age(f4: np.ndarray, knot_dict: Dict[str, np.ndarray]) -> np.ndarray:
    """Convert raw f4 array to estimated age in seconds."""
    sign = float(knot_dict['sign'])
    z = sign * f4.astype(np.float64)
    age = np.interp(z, knot_dict['z_knots'], knot_dict['age_knots'])
    return age.astype(np.float32)


def validate_f4_age_on_val(val_store: Dict[str, np.ndarray], knot_dict: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Validate f4 -> age_sec reconstruction error on held-out duplicate item_ids in val."""
    it = val_store['c_item']
    f4 = val_store['c_f'][:, 3]
    M = np.diff(val_store['f_c_off'])
    ts = np.repeat(val_store['f_ts'], M)
    age = apply_f4_to_age(f4, knot_dict).astype(np.float64)
    keep = (it > 0) & np.isfinite(f4)
    it, ts, age = it[keep], ts[keep], age[keep]
    order = np.lexsort((ts, it))
    it, ts, age = it[order], ts[order], age[order]
    same = (it[1:] == it[:-1]) & ((ts[1:] - ts[:-1]) >= 60)
    idx = np.nonzero(same)[0]
    dt = (ts[idx + 1] - ts[idx]).astype(np.float64)
    dage = age[idx + 1] - age[idx]

    ok = dage >= -300.0
    err = np.abs(dage[ok] - dt[ok])
    return {
        'n_val_dup_pairs': int(ok.sum()),
        'val_med_abs_err_sec': round(float(np.median(err)), 2) if len(err) else -1.0,
        'val_p90_abs_err_sec': round(float(np.quantile(err, 0.9)), 2) if len(err) else -1.0,
        'val_p95_abs_err_sec': round(float(np.quantile(err, 0.95)), 2) if len(err) else -1.0,
        'val_frac_err_lt_5s': round(float((err < 5.0).mean()), 4) if len(err) else -1.0,
        'val_frac_err_lt_60s': round(float((err < 60.0).mean()), 4) if len(err) else -1.0,
    }


def fit_subspaces_on_train(
    train_shards: List[Path],
    emb_tr: np.memmap,
    knot_dict: Dict[str, np.ndarray],
    feeds_per_shard: int = 12_000,
) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """Fit category centroids, Q_cat, Q_reg (24D), and Q_attr (8D) strictly on train (zero labels!)."""
    log(f'Fitting 128D disentanglement subspaces across {len(train_shards)} train shards...')
    rng = np.random.default_rng(123)

    cat_sum = np.zeros((54, 128), dtype=np.float64)
    cat_cnt = np.zeros(54, dtype=np.int64)
    tot_sum = np.zeros(128, dtype=np.float64)
    tot_cnt = 0

    sampled_emb_list = []
    sampled_cat_list = []
    sampled_f_list = []
    sampled_home_mask_list = []
    sampled_feed_id_list = []
    sampled_uemb_list = []
    feed_global_idx = 0

    for s_idx, sh in enumerate(train_shards):
        st = load_split_store(sh, load_hist=False)
        n_f = len(st['f_feed_id'])
        pick_f = np.sort(rng.choice(n_f, min(feeds_per_shard, n_f), replace=False))
        c_off = st['f_c_off']
        c_eidx = st['c_eidx']
        c_cat = st['c_cat']
        c_f = st['c_f']
        uemb_raw = st['f_uemb']

        row_starts = c_off[pick_f]
        row_ends = c_off[pick_f + 1]
        lens = row_ends - row_starts
        total_r = int(lens.sum())
        rows = np.empty(total_r, dtype=np.int64)
        f_local = np.empty(total_r, dtype=np.int32)
        pos = 0
        for fi, (a, b) in enumerate(zip(row_starts, row_ends)):
            L = int(b - a)
            rows[pos : pos + L] = np.arange(a, b, dtype=np.int64)
            f_local[pos : pos + L] = fi
            pos += L

        eidx_sub = c_eidx[rows]
        cat_sub = c_cat[rows]
        f_sub = c_f[rows]
        emb_u, valid = fetch_unit_emb(emb_tr, eidx_sub)

        vc = cat_sub[valid]
        ve = emb_u[valid]
        np.add.at(cat_sum, vc, ve)
        np.add.at(cat_cnt, vc, 1)
        tot_sum += ve.sum(axis=0)
        tot_cnt += len(ve)

        if s_idx % 2 == 0:
            home_mask = np.zeros(total_r, dtype=bool)
            p0 = 0
            for fi, L in enumerate(lens):
                L = int(L)
                f2 = f_sub[p0 : p0 + L, 1]
                pos_f2 = f2[f2 > 0]
                if len(pos_f2) >= 5:
                    q_f2 = np.round(pos_f2 * 10000.0).astype(np.int64)
                    u_vals, cnts = np.unique(q_f2, return_counts=True)
                    mode_q = u_vals[np.argmax(cnts)]
                    home_mask[p0 : p0 + L] = np.round(f2 * 10000.0).astype(np.int64) == mode_q
                p0 += L

            keep_r = valid & (cat_sub >= 1) & (cat_sub <= 53)

            if keep_r.sum() > 0:
                sampled_emb_list.append(emb_u[keep_r].astype(np.float16))
                sampled_cat_list.append(cat_sub[keep_r])
                sampled_f_list.append(f_sub[keep_r])
                sampled_home_mask_list.append(home_mask[keep_r])
                sampled_feed_id_list.append(f_local[keep_r] + feed_global_idx)

                uu = uemb_raw[pick_f].astype(np.float32)
                un = np.linalg.norm(uu, axis=1, keepdims=True)
                uu = np.divide(uu, np.maximum(un, 1e-6))
                sampled_uemb_list.append(uu.astype(np.float16))
                feed_global_idx += len(pick_f)

        if (s_idx + 1) % 4 == 0:
            log(f'  Processed {s_idx + 1}/{len(train_shards)} shards | valid rows={tot_cnt:,}')

    global_mean = (tot_sum / max(tot_cnt, 1)).astype(np.float64)
    cat_means = np.zeros((54, 128), dtype=np.float64)
    for c in range(54):
        if cat_cnt[c] > 0:
            cat_means[c] = cat_sum[c] / cat_cnt[c]
        else:
            cat_means[c] = global_mean

    present = np.arange(1, 54)[cat_cnt[1:54] > 0]
    w_cat = np.sqrt(cat_cnt[present].astype(np.float64))
    M_cat = (cat_means[present] - global_mean[None, :]) * w_cat[:, None]
    _, s_cat, Vt_cat = np.linalg.svd(M_cat, full_matrices=False)
    energy_cat = np.cumsum(s_cat**2) / np.sum(s_cat**2)
    r_cat_99 = int(np.searchsorted(energy_cat, 0.99) + 1)
    r_cat_995 = int(np.searchsorted(energy_cat, 0.995) + 1)
    Q_cat = Vt_cat[: min(48, len(Vt_cat))].T.copy()

    E = np.concatenate(sampled_emb_list, axis=0).astype(np.float32)
    C = np.concatenate(sampled_cat_list, axis=0)
    F = np.concatenate(sampled_f_list, axis=0)
    H_mask = np.concatenate(sampled_home_mask_list, axis=0)
    FID = np.concatenate(sampled_feed_id_list, axis=0)
    U_all = np.concatenate(sampled_uemb_list, axis=0).astype(np.float32)
    del (
        sampled_emb_list,
        sampled_cat_list,
        sampled_f_list,
        sampled_home_mask_list,
        sampled_feed_id_list,
        sampled_uemb_list,
    )
    log(f'  Sampled matrix for Q_reg & Q_attr: {E.shape[0]:,} rows across {feed_global_idx:,} feeds')

    diag_32d = check_quad_block_structure(E)
    log(f'  32D block check: {diag_32d}')

    var_raw = float(np.mean(np.sum((E - global_mean.astype(np.float32)) ** 2, axis=1)))
    E_c = E - cat_means[C].astype(np.float32)
    var_after_cat = float(np.mean(np.sum(E_c**2, axis=1)))
    cat_var_pct = 100.0 * (1.0 - var_after_cat / max(var_raw, 1e-12))
    log(f'  Category variance explained: {cat_var_pct:.2f}% (r_cat_99={r_cat_99}, r_cat_995={r_cat_995})')

    n_feeds_tot = feed_global_idx
    home_sum = np.zeros((n_feeds_tot, 128), dtype=np.float64)
    home_cnt = np.zeros(n_feeds_tot, dtype=np.int32)
    h_idx = np.nonzero(H_mask)[0]
    np.add.at(home_sum, FID[h_idx], E_c[h_idx].astype(np.float64))
    np.add.at(home_cnt, FID[h_idx], 1)

    order_f = np.argsort(FID[h_idx], kind='mergesort')
    hf_sorted = FID[h_idx][order_f]
    hc_sorted = C[h_idx][order_f]

    bounds = np.searchsorted(hf_sorted, np.arange(n_feeds_tot + 1))
    n_cats_home = np.zeros(n_feeds_tot, dtype=np.int32)
    for fi in range(n_feeds_tot):
        a, b = bounds[fi], bounds[fi + 1]
        if b - a >= 10:
            n_cats_home[fi] = len(np.unique(hc_sorted[a:b]))

    good_f = (home_cnt >= 12) & (n_cats_home >= 3)
    log(f'  Feeds with >=12 home-region items & >=3 cats: {int(good_f.sum()):,} / {n_feeds_tot:,}')
    feed_means = home_sum[good_f] / home_cnt[good_f, None]
    feed_means -= feed_means.mean(axis=0, keepdims=True)

    _, s_reg, Vt_reg = np.linalg.svd(feed_means, full_matrices=False)
    Q_reg = Vt_reg[:48].T.copy()

    reg_var_pcts = {}
    for r in [4, 8, 12, 16, 24, 32, 40, 48]:
        proj = E_c @ Q_reg[:, :r].astype(np.float32)
        v_reg = float(np.mean(np.sum(proj**2, axis=1)))
        reg_var_pcts[str(r)] = round(100.0 * v_reg / max(var_after_cat, 1e-12), 2)

    dim_energy = np.sum(Q_reg[:, :12] ** 2, axis=1)
    top_reg_dims = [int(x) for x in np.argsort(-dim_energy)[:12]]
    log(f'  Post-cat variance explained by Q_reg: {reg_var_pcts}')
    log(f'  Top loading raw dims in Q_reg[:12]: {top_reg_dims}')

    u_good = U_all[good_f].astype(np.float64)
    u_good_c = u_good - u_good.mean(axis=0, keepdims=True)
    u_reg = u_good_c @ Q_reg[:, :16]
    f_reg = feed_means @ Q_reg[:, :16]
    un_r = np.linalg.norm(u_reg, axis=1)
    fn_r = np.linalg.norm(f_reg, axis=1)
    valid_uf = (un_r > 1e-6) & (fn_r > 1e-6)
    cos_u_f_reg = float(np.mean(np.sum(u_reg[valid_uf] * f_reg[valid_uf], axis=1) / (un_r[valid_uf] * fn_r[valid_uf])))

    n_g = len(u_good_c)
    n_tr_g = int(0.8 * n_g)
    XtX = u_good_c[:n_tr_g].T @ u_good_c[:n_tr_g] + 10.0 * np.eye(128)
    W_u2reg = np.linalg.solve(XtX, u_good_c[:n_tr_g].T @ f_reg[:n_tr_g])
    pred_f_reg = u_good_c[n_tr_g:] @ W_u2reg
    true_f_reg = f_reg[n_tr_g:]
    r2_u2reg = 1.0 - float(np.sum((pred_f_reg - true_f_reg) ** 2) / max(np.sum(true_f_reg**2), 1e-12))
    pn = np.linalg.norm(pred_f_reg, axis=1)
    tn = np.linalg.norm(true_f_reg, axis=1)
    ok_pt = (pn > 1e-6) & (tn > 1e-6)
    cos_u2reg_val = float(np.mean(np.sum(pred_f_reg[ok_pt] * true_f_reg[ok_pt], axis=1) / (pn[ok_pt] * tn[ok_pt])))
    log(
        f'  User<->Region alignment: direct cos={cos_u_f_reg:.4f}, Ridge(uemb->e_reg) R2={r2_u2reg:.4f}, cos={cos_u2reg_val:.4f}'
    )

    Q_reg16 = Q_reg[:, :16].astype(np.float32)
    E_after_reg = E_c - (E_c @ Q_reg16) @ Q_reg16.T

    age_s = apply_f4_to_age(F[:, 3], knot_dict)

    sub_n = min(400_000, len(E_after_reg))
    Xs = E_after_reg[:sub_n].astype(np.float64)
    Y = np.column_stack(
        [
            E[:sub_n, 6].astype(np.float64),
            np.log1p(np.maximum(age_s[:sub_n], 0.0)),
            np.nan_to_num(F[:sub_n, 0], nan=0.0),
            np.nan_to_num(F[:sub_n, 1], nan=0.0),
            np.nan_to_num(F[:sub_n, 2], nan=0.0),
            np.log1p(np.maximum(np.nan_to_num(F[:sub_n, 4], nan=0.0), 0.0)),
            (F[:sub_n, 4] > 0).astype(np.float64),
            (F[:sub_n, 1] == 0).astype(np.float64),
        ]
    )
    Y = (Y - Y.mean(axis=0, keepdims=True)) / np.maximum(Y.std(axis=0, keepdims=True), 1e-6)
    W_attr = np.linalg.solve(Xs.T @ Xs + 100.0 * np.eye(128), Xs.T @ Y)

    W_attr = W_attr - Q_reg[:, :16] @ (Q_reg[:, :16].T @ W_attr)
    Q_attr, _ = np.linalg.qr(W_attr)
    attr_r2 = {}
    t_names = ['dim6', 'log_age', 'f1', 'f2', 'f3', 'log_f5', 'has_f5', 'f2_zero']
    Y_hat = Xs @ W_attr
    for j, nm in enumerate(t_names):
        attr_r2[nm] = round(float(np.corrcoef(Y[:, j], Y_hat[:, j])[0, 1] ** 2), 4)
    log(f'  Post-reg attribute Ridge R2: {attr_r2}')

    n_probe = min(300_000, len(E))
    Xp = E[:n_probe].astype(np.float64)
    Yp = np.zeros((n_probe, 54), dtype=np.float64)
    Yp[np.arange(n_probe), C[:n_probe]] = 1.0
    W_cat_probe = np.linalg.solve(Xp.T @ Xp + 10.0 * np.eye(128), Xp.T @ Yp)

    basis = {
        'global_mean': global_mean.astype(np.float32),
        'cat_means': cat_means.astype(np.float32),
        'cat_cnt': cat_cnt,
        'Q_cat': Q_cat.astype(np.float32),
        's_cat': s_cat.astype(np.float32),
        'Q_reg': Q_reg.astype(np.float32),
        's_reg': s_reg.astype(np.float32),
        'Q_attr': Q_attr.astype(np.float32),
        'W_u2reg': W_u2reg.astype(np.float32),
        'W_cat_probe': W_cat_probe.astype(np.float32),
    }
    diag = {
        'diag_32d': diag_32d,
        'cat_var_pct': round(cat_var_pct, 2),
        'r_cat_99': r_cat_99,
        'r_cat_995': r_cat_995,
        'reg_var_pcts': reg_var_pcts,
        'top_reg_dims': top_reg_dims,
        'u_reg_direct_cos': round(cos_u_f_reg, 4),
        'u2reg_ridge_r2': round(r2_u2reg, 4),
        'u2reg_ridge_cos': round(cos_u2reg_val, 4),
        'attr_ridge_r2': attr_r2,
    }
    return basis, diag


def transform_embeddings(
    emb_u: np.ndarray,
    valid: np.ndarray,
    cat: np.ndarray,
    basis: Dict[str, np.ndarray],
    mode: str = 'cent_r16',
) -> np.ndarray:
    """Transform unit 128D embeddings into disentangled unit vectors according to `mode`."""
    cat_means = basis['cat_means']
    Q_cat = basis['Q_cat']
    Q_reg = basis['Q_reg']
    Q_attr = basis['Q_attr']
    out = np.zeros_like(emb_u, dtype=np.float32)
    v = valid
    if not v.any():
        return out
    x = emb_u[v]
    c = np.clip(cat[v], 0, 53)
    if mode == 'raw':
        y = x
    elif mode.startswith('raw_r'):
        r = int(mode.split('_r')[1])
        Qr = Q_reg[:, :r]
        y = x - (x @ Qr) @ Qr.T
    elif mode.endswith('_noattr'):
        r = int(mode.split('_r')[1].split('_')[0])
        xc = x - cat_means[c]
        Qr = Q_reg[:, :r]
        xa = xc - (xc @ Qr) @ Qr.T
        y = xa - (xa @ Q_attr) @ Q_attr.T
    elif mode.startswith('cent_r'):
        r = int(mode.split('_r')[1])
        xc = x - cat_means[c]
        if r > 0:
            Qr = Q_reg[:, :r]
            y = xc - (xc @ Qr) @ Qr.T
        else:
            y = xc
    elif mode.startswith('proj_r'):
        r = int(mode.split('_r')[1])
        xc = x - (x @ Q_cat) @ Q_cat.T
        Qr = Q_reg[:, :r]
        y = xc - (xc @ Qr) @ Qr.T
    elif mode == 'reg16':
        xc = x - cat_means[c]
        Qr = Q_reg[:, :16]
        y = xc @ Qr
    else:
        raise ValueError(f'Unknown mode {mode}')
    nrm = np.linalg.norm(y, axis=1, keepdims=True)
    y = np.divide(y, np.maximum(nrm, 1e-6))
    if y.shape[1] != 128:
        out_s = np.zeros((len(emb_u), y.shape[1]), dtype=np.float32)
        out_s[v] = y
        return out_s
    out[v] = y
    return out


def compute_hist_sims_for_space(
    store: Dict[str, np.ndarray],
    c_vec: np.ndarray,
    c_val: np.ndarray,
    h_vec: np.ndarray,
    h_val: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-candidate (sim_max, sim_decay, sim_samecat_max) against feed history."""
    c_off = store['f_c_off']
    h_off = store['f_h_off']
    c_cat = store['c_cat']
    h_cat = store['h_cat']
    n_c = len(c_cat)
    n_f = len(c_off) - 1

    sim_max = np.full(n_c, -2.0, dtype=np.float32)
    sim_decay = np.full(n_c, -2.0, dtype=np.float32)
    sim_samecat = np.full(n_c, -2.0, dtype=np.float32)

    decay_w = np.exp(-np.arange(256, dtype=np.float32) / 16.0)

    for f in range(n_f):
        ca, cb = int(c_off[f]), int(c_off[f + 1])
        ha, hb = int(h_off[f]), int(h_off[f + 1])
        if hb <= ha or cb <= ca:
            continue
        hv_mask = h_val[ha:hb]
        cv_mask = c_val[ca:cb]
        if not hv_mask.any() or not cv_mask.any():
            continue
        hv_idx = np.nonzero(hv_mask)[0]
        cv_idx = np.nonzero(cv_mask)[0]
        H = h_vec[ha + hv_idx]
        C = c_vec[ca + cv_idx]
        S = C @ H.T
        sim_max[ca + cv_idx] = S.max(axis=1)
        w = decay_w[hv_idx]
        w = w / w.sum()
        sim_decay[ca + cv_idx] = S @ w

        cc = c_cat[ca + cv_idx]
        hc = h_cat[ha + hv_idx]
        same_m = cc[:, None] == hc[None, :]
        has_sc = same_m.any(axis=1)
        if has_sc.any():
            S_sc = np.where(same_m, S, -2.0)
            sim_samecat[ca + cv_idx[has_sc]] = S_sc[has_sc].max(axis=1)

    return sim_max, sim_decay, sim_samecat


def extract_m1_features(
    split: str,
    store: Dict[str, np.ndarray],
    emb_mm: np.memmap,
    basis: Dict[str, np.ndarray],
    knot_dict: Dict[str, np.ndarray],
    best_mode: str,
    best_r_reg: int,
) -> Tuple[np.ndarray, List[str], Dict[str, float]]:
    """Compute 28 compact disentangled & physics features per candidate for a split (val/test)."""
    t0 = time.time()
    c_off = store['f_c_off']
    h_off = store['f_h_off']
    c_cat = store['c_cat']
    h_cat = store['h_cat']
    h_typ = store['h_typ']
    c_f = store['c_f']
    f_ts = store['f_ts']
    uemb_raw = store['f_uemb']
    n_c = len(c_cat)
    n_f = len(c_off) - 1

    log(
        f'Extracting M1 features for split={split} ({n_f:,} feeds, {n_c:,} cands) using mode={best_mode}, r_reg={best_r_reg}...'
    )
    c_u, c_val = fetch_unit_emb(emb_mm, store['c_eidx'])
    h_u, h_val = fetch_unit_emb(emb_mm, store['h_eidx'])

    c_pure = transform_embeddings(c_u, c_val, c_cat, basis, mode=best_mode)
    h_pure = transform_embeddings(h_u, h_val, h_cat, basis, mode=best_mode)

    Qr = basis['Q_reg'][:, :best_r_reg]
    cat_means = basis['cat_means']
    c_ec = np.where(c_val[:, None], c_u - cat_means[np.clip(c_cat, 0, 53)], 0.0)
    h_ec = np.where(h_val[:, None], h_u - cat_means[np.clip(h_cat, 0, 53)], 0.0)

    c_reg_raw = c_ec @ Qr
    c_reg_norm = np.linalg.norm(c_reg_raw, axis=1, keepdims=True)
    c_reg_u = np.divide(c_reg_raw, np.maximum(c_reg_norm, 1e-6))

    h_reg_raw = h_ec @ Qr
    h_reg_norm = np.linalg.norm(h_reg_raw, axis=1, keepdims=True)
    h_reg_u = np.divide(h_reg_raw, np.maximum(h_reg_norm, 1e-6))

    u_f32 = uemb_raw.astype(np.float32)
    u_nrm = np.linalg.norm(u_f32, axis=1, keepdims=True)
    u_unit = np.divide(u_f32, np.maximum(u_nrm, 1e-6))
    u_reg_pred = u_unit @ basis['W_u2reg'][:, :best_r_reg]
    u_reg_pred = np.divide(u_reg_pred, np.maximum(np.linalg.norm(u_reg_pred, axis=1, keepdims=True), 1e-6))

    u_pure = u_unit - basis['global_mean'][None, :]
    u_pure = u_pure - (u_pure @ Qr) @ Qr.T
    u_pure = np.divide(u_pure, np.maximum(np.linalg.norm(u_pure, axis=1, keepdims=True), 1e-6))

    M = np.diff(c_off)
    row_ts = np.repeat(f_ts, M).astype(np.float64)
    age_sec = apply_f4_to_age(c_f[:, 3], knot_dict)
    created_ts = row_ts - age_sec.astype(np.float64)
    creation_bucket = np.round(created_ts / 128.0).astype(np.int64)

    c_ec_norm = np.linalg.norm(c_ec, axis=1).astype(np.float32)
    c_reg_ratio = (c_reg_norm[:, 0] / np.maximum(c_ec_norm, 1e-6)).astype(np.float32)
    dim6_raw = np.where(c_val, c_u[:, 6], 0.0).astype(np.float32)
    c_cat_cos = np.where(
        c_val,
        np.sum(
            c_u
            * np.divide(
                cat_means[np.clip(c_cat, 0, 53)],
                np.maximum(np.linalg.norm(cat_means[np.clip(c_cat, 0, 53)], axis=1, keepdims=True), 1e-6),
            ),
            axis=1,
        ),
        0.0,
    ).astype(np.float32)

    feat_names = [
        'pure_hist_max',
        'pure_hist_top3',
        'pure_hist_decay',
        'pure_hist_samecat_max',
        'pure_hist_samecat_decay',
        'pure_hist_deep_max',
        'pure_hist_diff_raw_max',
        'pure_hist_max_catz',
        'pure_cand_mean_cos',
        'pure_samecat_mean_cos',
        'pure_samecat_max_cos',
        'pure_uemb_cos',
        'reg_feed_home_cos',
        'reg_feed_home_cos_catz',
        'reg_u_pred_cos',
        'reg_hist_decay',
        'reg_norm_ratio',
        'cat_centroid_cos',
        'cat_residual_norm',
        'dim6_raw',
        'age_sec_log1p',
        'age_lt_1h',
        'age_lt_24h',
        'age_cat_rank',
        'spack_size_log1p',
        'spack_is_in_pack',
        'spack_f5_rank_in_pack',
        'spack_max_pure_cos',
    ]
    X = np.zeros((n_c, len(feat_names)), dtype=np.float32)

    decay_w = np.exp(-np.arange(256, dtype=np.float32) / 16.0)
    spack_feeds = 0
    spack_rows = 0

    for f in range(n_f):
        ca, cb = int(c_off[f]), int(c_off[f + 1])
        ha, hb = int(h_off[f]), int(h_off[f + 1])
        m = cb - ca
        if m <= 0:
            continue

        cv_m = c_val[ca:cb]
        cv_idx = np.nonzero(cv_m)[0]
        cc_all = c_cat[ca:cb]
        cf_all = c_f[ca:cb]

        f2 = cf_all[:, 1]
        pos_f2 = f2[f2 > 0]
        home_m = np.zeros(m, dtype=bool)
        if len(pos_f2) >= 3:
            qf2 = np.round(pos_f2 * 10000.0).astype(np.int64)
            uv, cnts = np.unique(qf2, return_counts=True)
            home_m = (np.round(f2 * 10000.0).astype(np.int64) == uv[np.argmax(cnts)]) & cv_m
        if home_m.sum() >= 3:
            home_reg = c_reg_raw[ca:cb][home_m].mean(axis=0)
            home_reg /= max(float(np.linalg.norm(home_reg)), 1e-6)
        elif cv_m.any():
            home_reg = c_reg_raw[ca:cb][cv_m].mean(axis=0)
            home_reg /= max(float(np.linalg.norm(home_reg)), 1e-6)
        else:
            home_reg = np.zeros(best_r_reg, dtype=np.float32)

        X[ca:cb, 16] = c_reg_ratio[ca:cb]
        X[ca:cb, 17] = c_cat_cos[ca:cb]
        X[ca:cb, 18] = c_ec_norm[ca:cb]
        X[ca:cb, 19] = dim6_raw[ca:cb]
        age_f = age_sec[ca:cb]
        X[ca:cb, 20] = np.log1p(np.maximum(age_f, 0.0))
        X[ca:cb, 21] = (age_f < 3600.0).astype(np.float32)
        X[ca:cb, 22] = (age_f < 86400.0).astype(np.float32)

        if len(cv_idx) > 0:
            Cp = c_pure[ca + cv_idx]
            Cu = c_u[ca + cv_idx]
            Cr = c_reg_u[ca + cv_idx]
            X[ca + cv_idx, 11] = Cp @ u_pure[f]
            X[ca + cv_idx, 12] = Cr @ home_reg
            X[ca + cv_idx, 14] = Cr @ u_reg_pred[f]

            if len(cv_idx) > 1:
                CC = Cp @ Cp.T
                np.fill_diagonal(CC, 0.0)
                X[ca + cv_idx, 8] = CC.sum(axis=1) / (len(cv_idx) - 1)
                cc_v = cc_all[cv_idx]
                bs_v = creation_bucket[ca + cv_idx]
                f5_v = cf_all[cv_idx, 4]
                feed_has_grp = False
                for cc in np.unique(cc_v):
                    loc = np.nonzero(cc_v == cc)[0]
                    if len(loc) < 2:
                        continue
                    sub_cc = CC[np.ix_(loc, loc)]
                    X[ca + cv_idx[loc], 9] = sub_cc.sum(axis=1) / (len(loc) - 1)
                    sub_diag = sub_cc.copy()
                    np.fill_diagonal(sub_diag, -2.0)
                    X[ca + cv_idx[loc], 10] = sub_diag.max(axis=1)

                    same_time = np.abs(bs_v[loc, None] - bs_v[None, loc]) <= 1
                    np.fill_diagonal(same_time, False)
                    if same_time.any():
                        cand_sim = np.where(same_time, sub_cc, -2.0)
                        max_sim = cand_sim.max(axis=1)
                        X[ca + cv_idx[loc], 27] = np.where(max_sim > -1.5, max_sim, 0.0)
                        grp_adj = same_time & (sub_cc > 0.96)
                        grp_sz = grp_adj.sum(axis=1) + 1
                        in_grp = grp_sz >= 2
                        if in_grp.any():
                            feed_has_grp = True
                            spack_rows += int(in_grp.sum())
                            X[ca + cv_idx[loc], 24] = np.log1p(grp_sz.astype(np.float32))
                            X[ca + cv_idx[loc], 25] = in_grp.astype(np.float32)

                            f5_loc = f5_v[loc]
                            le_mat = f5_loc[None, :] <= f5_loc[:, None]
                            grp_with_self = grp_adj.copy()
                            np.fill_diagonal(grp_with_self, True)
                            le_cnt = (le_mat & grp_with_self).sum(axis=1)
                            X[ca + cv_idx[loc[in_grp]], 26] = (le_cnt[in_grp] / grp_sz[in_grp]).astype(np.float32)
                if feed_has_grp:
                    spack_feeds += 1

            if hb > ha:
                hv_m = h_val[ha:hb]
                hv_idx = np.nonzero(hv_m)[0]
                if len(hv_idx) > 0:
                    Hp = h_pure[ha + hv_idx]
                    Hu = h_u[ha + hv_idx]
                    Hr = h_reg_u[ha + hv_idx]
                    hc_v = h_cat[ha + hv_idx]
                    ht_v = h_typ[ha + hv_idx]
                    w = decay_w[hv_idx]
                    w_norm = w / w.sum()

                    Sp = Cp @ Hp.T
                    Sr = Cu @ Hu.T
                    Sreg = Cr @ Hr.T

                    p_max = Sp.max(axis=1)
                    r_max = Sr.max(axis=1)
                    X[ca + cv_idx, 0] = p_max
                    X[ca + cv_idx, 6] = p_max - r_max
                    if Sp.shape[1] >= 3:
                        top3 = np.partition(Sp, -3, axis=1)[:, -3:].mean(axis=1)
                    else:
                        top3 = Sp.mean(axis=1)
                    X[ca + cv_idx, 1] = top3
                    X[ca + cv_idx, 2] = Sp @ w_norm
                    X[ca + cv_idx, 15] = Sreg @ w_norm

                    deep_m = ht_v != 1
                    if deep_m.any():
                        X[ca + cv_idx, 5] = Sp[:, deep_m].max(axis=1)

                    cc_v = cc_all[cv_idx]
                    sc_m = cc_v[:, None] == hc_v[None, :]
                    has_sc = sc_m.any(axis=1)
                    if has_sc.any():
                        S_sc = np.where(sc_m, Sp, -2.0)
                        X[ca + cv_idx[has_sc], 3] = S_sc[has_sc].max(axis=1)
                        w_sc = np.where(sc_m[has_sc], w[None, :], 0.0)
                        w_sc_sum = np.maximum(w_sc.sum(axis=1, keepdims=True), 1e-6)
                        X[ca + cv_idx[has_sc], 4] = (np.where(sc_m[has_sc], Sp[has_sc], 0.0) * w_sc).sum(
                            axis=1
                        ) / w_sc_sum[:, 0]

        for cc in np.unique(cc_all):
            loc = np.nonzero(cc_all == cc)[0]
            if len(loc) >= 2:
                v0 = X[ca + loc, 0]
                s0 = float(v0.std())
                if s0 > 1e-6:
                    X[ca + loc, 7] = (v0 - v0.mean()) / s0

                v12 = X[ca + loc, 12]
                s12 = float(v12.std())
                if s12 > 1e-6:
                    X[ca + loc, 13] = (v12 - v12.mean()) / s12

                a_loc = age_f[loc]
                order_a = np.argsort(a_loc, kind='mergesort')
                rk = np.empty(len(loc), dtype=np.float32)
                rk[order_a] = np.linspace(0.0, 1.0, len(loc), dtype=np.float32)
                X[ca + loc, 23] = rk

    stats = {
        'split': split,
        'rows': int(n_c),
        'feeds': int(n_f),
        'spack_feed_rate': round(spack_feeds / max(n_f, 1), 4),
        'spack_row_rate': round(spack_rows / max(n_c, 1), 4),
        'elapsed_sec': round(time.time() - t0, 1),
    }
    log(
        f'  Done {split} M1 features in {stats["elapsed_sec"]}s | spack_feeds={stats["spack_feed_rate"]:.3f} spack_rows={stats["spack_row_rate"]:.4f}'
    )
    return X, feat_names, stats


def main() -> None:
    out_dir = OUT_ROOT / 'disentangle'
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    train_shards = list_train_shards()
    emb_tr = open_embeddings('train')
    emb_va = open_embeddings('val')
    emb_te = open_embeddings('test')

    knot_dict = fit_f4_to_age_knots(train_shards, n_knots=128)
    np.savez_compressed(out_dir / 'f4_age_knots.npz', **knot_dict)

    val_store = load_split_store(STORE_ROOT / 'val', load_hist=True)
    f4_val_audit = validate_f4_age_on_val(val_store, knot_dict)
    log(f'Val f4->age_sec audit: {f4_val_audit}')

    basis, fit_diag = fit_subspaces_on_train(train_shards, emb_tr, knot_dict, feeds_per_shard=12_000)

    c_u_va, c_val_va = fetch_unit_emb(emb_va, val_store['c_eidx'])
    h_u_va, h_val_va = fetch_unit_emb(emb_va, val_store['h_eidx'])
    v_mask = c_val_va & (val_store['c_cat'] >= 1) & (val_store['c_cat'] <= 53)
    logits_cat = c_u_va[v_mask] @ basis['W_cat_probe']
    pred_cat = np.argmax(logits_cat, axis=1)
    cat_probe_acc = float((pred_cat == val_store['c_cat'][v_mask]).mean())
    log(f'Held-out VAL linear category probe accuracy: {cat_probe_acc * 100:.2f}%')
    fit_diag['val_cat_probe_acc'] = round(cat_probe_acc, 4)

    modes = [
        'raw',
        'raw_r16',
        'raw_r24',
        'raw_r32',
        'cent_r12',
        'cent_r16',
        'cent_r24',
        'cent_r32',
        'cent_r40',
        'cent_r48',
        'cent_r24_noattr',
        'proj_r16',
    ]
    ablation = {}
    c_off = val_store['f_c_off']
    tgt = val_store['c_tgt']
    c_cat = val_store['c_cat']
    log('Running rigorous VAL ablation across disentanglement modes...')
    best_mode = 'cent_r24'
    best_wcat_auc = -1.0
    for mode in modes:
        cv = transform_embeddings(c_u_va, c_val_va, c_cat, basis, mode=mode)
        hv = transform_embeddings(h_u_va, h_val_va, val_store['h_cat'], basis, mode=mode)
        s_max, s_dec, s_sc = compute_hist_sims_for_space(val_store, cv, c_val_va, hv, h_val_va)
        wf_max, _ = within_feed_auc(s_max, tgt, c_off, mask=c_val_va)
        wc_max, _ = within_feed_cat_auc(s_max, tgt, c_cat, c_off, mask=c_val_va)
        wc_dec, _ = within_feed_cat_auc(s_dec, tgt, c_cat, c_off, mask=c_val_va)
        wc_sc, _ = within_feed_cat_auc(s_sc, tgt, c_cat, c_off, mask=c_val_va & (s_sc > -1.5))
        ndcg_max, _ = exact_feed_ndcg(s_max, tgt, c_off)
        ablation[mode] = {
            'wf_auc_max': round(wf_max, 5),
            'wcat_auc_max': round(wc_max, 5),
            'wcat_auc_decay': round(wc_dec, 5),
            'wcat_auc_samecat': round(wc_sc, 5),
            'ndcg_max': round(ndcg_max, 5),
        }
        log(
            f'  [{mode:16s}] wf_AUC={wf_max:.5f} | within-cat AUC max={wc_max:.5f}, dec={wc_dec:.5f}, samecat={wc_sc:.5f} | NDCG={ndcg_max:.5f}'
        )
        if mode != 'raw' and wc_max > best_wcat_auc:
            best_wcat_auc = wc_max
            best_mode = mode

    best_r_reg = 16
    log(
        f'Selected winning disentanglement mode: {best_mode} (wcat_AUC={best_wcat_auc:.5f}; reg feature dim={best_r_reg})'
    )

    basis['best_r_reg'] = np.array(best_r_reg, dtype=np.int32)
    basis['best_mode'] = np.array(best_mode)
    np.savez_compressed(out_dir / 'disentangle_basis.npz', **basis)

    X_val, feat_names, val_stats = extract_m1_features(
        'val', val_store, emb_va, basis, knot_dict, best_mode, best_r_reg
    )
    np.save(out_dir / 'prism_m1_disentangle_val.npy', X_val)
    (out_dir / 'feature_names.json').write_text(json.dumps(feat_names, indent=2))

    feat_audit = {}
    for j in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 19, 20, 23, 24, 25, 27]:
        wf_a, _ = within_feed_auc(X_val[:, j], tgt, c_off)
        wc_a, _ = within_feed_cat_auc(X_val[:, j], tgt, c_cat, c_off)
        feat_audit[feat_names[j]] = {'wf_auc': round(wf_a, 5), 'wcat_auc': round(wc_a, 5)}
    log(
        f'Key physics check: reg_feed_home_cos wcat_AUC={feat_audit["reg_feed_home_cos"]["wcat_auc"]} '
        f'(<0.50 confirms home-region repulsion!), pure_hist_max wcat_AUC={feat_audit["pure_hist_max"]["wcat_auc"]}, '
        f'pure_hist_diff_raw_max wcat_AUC={feat_audit["pure_hist_diff_raw_max"]["wcat_auc"]}, '
        f'spack_is_in_pack wcat_AUC={feat_audit["spack_is_in_pack"]["wcat_auc"]}'
    )

    test_store = load_split_store(STORE_ROOT / 'test', load_hist=True)
    X_test, _, test_stats = extract_m1_features('test', test_store, emb_te, basis, knot_dict, best_mode, best_r_reg)
    np.save(out_dir / 'prism_m1_disentangle_test.npy', X_test)

    audit = {
        'best_mode': best_mode,
        'best_r_reg': best_r_reg,
        'fit_diag': fit_diag,
        'f4_val_audit': f4_val_audit,
        'val_ablation': ablation,
        'val_feature_audit': feat_audit,
        'val_stats': val_stats,
        'test_stats': test_stats,
        'total_elapsed_sec': round(time.time() - t_start, 1),
    }
    (out_dir / 'm1_audit.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False))
    log(f'Module 1 complete in {audit["total_elapsed_sec"]}s! Uploading to Google Drive...')
    upload_to_gdrive(out_dir, 'disentangle')


if __name__ == '__main__':
    main()
