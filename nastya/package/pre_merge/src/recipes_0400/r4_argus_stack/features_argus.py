from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from recipes_0400.common.constants import (
    AGE_PROX_TOL,
    EMB_DIM,
    N_CATS,
    NEAR_DUP_COS_THR,
    f4_to_age_seconds,
    user_group_key,
)
from recipes_0400.common.metrics import zfeed


class GeometryProjector:
    """Decomposes 128-dim unit embeddings into Category centroid + Region PCA subspace + Orthogonal fine residual."""

    def __init__(self, cat_mu: np.ndarray, reg_basis: np.ndarray):
        self.cat_mu = cat_mu.astype(np.float32)
        self.reg_basis = reg_basis.astype(np.float32)

    @classmethod
    def fit(
        cls, emb: np.ndarray, cat: np.ndarray, k_reg: int = 16, max_samples: int = 100_000, seed: int = 42
    ) -> 'GeometryProjector':
        emb = emb.astype(np.float32)
        cat = np.clip(cat.astype(np.int64), 0, N_CATS - 1)
        cat_mu = np.zeros((N_CATS, EMB_DIM), dtype=np.float32)
        for c in range(N_CATS):
            m = cat == c
            if m.any():
                cat_mu[c] = emb[m].mean(axis=0)
        res = emb - cat_mu[cat]
        if len(res) > max_samples:
            rng = np.random.default_rng(seed)
            res = res[rng.choice(len(res), size=max_samples, replace=False)]

        k_use = min(k_reg, res.shape[0], res.shape[1])
        if k_use > 0:
            _, _, vt = np.linalg.svd(res.astype(np.float64), full_matrices=False)
            basis = vt[:k_use].astype(np.float32)
        else:
            basis = np.zeros((1, EMB_DIM), dtype=np.float32)
        return cls(cat_mu, basis)

    def decompose(self, emb: np.ndarray, cat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (region_unit [N, K_reg], ortho_fine_unit [N, 128])."""
        c = np.clip(cat.astype(np.int64), 0, N_CATS - 1)
        res = emb.astype(np.float32) - self.cat_mu[c]
        reg_coords = res @ self.reg_basis.T
        reg_proj = reg_coords @ self.reg_basis
        ortho = res - reg_proj
        reg_u = reg_coords / np.maximum(np.linalg.norm(reg_coords, axis=1, keepdims=True), 1e-6)
        ortho_u = ortho / np.maximum(np.linalg.norm(ortho, axis=1, keepdims=True), 1e-6)
        return reg_u, ortho_u


def _near_dup_cluster_features(
    c_off: np.ndarray,
    c_emb: np.ndarray,
    f_mat: np.ndarray,
    nn_mean: np.ndarray,
    cos_hmax: np.ndarray,
    cf_s50: np.ndarray,
) -> np.ndarray:
    """Within-feed near-duplicate cluster statistics (cosine & age proximity) -> 9 features per row."""
    from scipy.sparse.csgraph import connected_components

    n = len(c_emb)
    out = np.zeros((n, 9), dtype=np.float32)
    nf = len(c_off) - 1

    def _centered_pct(vals: np.ndarray) -> np.ndarray:
        k = len(vals)
        ord_idx = np.argsort(vals, kind='mergesort')
        res = np.empty(k, dtype=np.float32)
        res[ord_idx] = np.linspace(-0.5, 0.5, k, dtype=np.float32)
        return res

    for fi in range(nf):
        lo, hi = int(c_off[fi]), int(c_off[fi + 1])
        m = hi - lo
        if m <= 1:
            continue
        E = c_emb[lo:hi]
        f4 = f_mat[lo:hi, 3]
        sim_m = E @ E.T
        adj = (sim_m > NEAR_DUP_COS_THR) & (np.abs(f4[:, None] - f4[None, :]) <= AGE_PROX_TOL)
        np.fill_diagonal(adj, False)
        if not adj.any():
            continue

        n_comp, labels = connected_components(adj, directed=False)
        for cid in range(n_comp):
            idx = np.flatnonzero(labels == cid)
            k = len(idx)
            if k < 2:
                continue
            rows = lo + idx
            nn_vals = nn_mean[rows]
            out[rows, 0] = float(np.log1p(k))
            out[rows, 1] = float(k / m)
            out[rows, 2] = _centered_pct(f_mat[rows, 0])
            out[rows, 3] = _centered_pct(f_mat[rows, 1])
            out[rows, 4] = _centered_pct(f_mat[rows, 4])
            out[rows, 5] = _centered_pct(nn_vals)
            out[rows, 6] = _centered_pct(cos_hmax[rows])
            out[rows, 7] = float(nn_vals.max()) - nn_vals
            out[rows, 8] = np.log1p(max(float(cf_s50[rows].sum()), 0.0))
    return out


def compute_val_oof_ctr(
    val_items: np.ndarray,
    val_tgt: np.ndarray,
    val_uid: np.ndarray,
    val_fid: np.ndarray,
    val_c_off: np.ndarray,
    test_items: np.ndarray,
    n_folds: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Unbiased val-label CTR (lag-3d signal): strictly 5-fold user-OOF on val, full val on test."""
    M = np.diff(val_c_off).astype(np.int64)
    gk = user_group_key(val_uid, val_fid).astype(np.uint64)
    h = (gk + np.uint64(0x9E3779B97F4A7C15)) * np.uint64(0xBF58476D1CE4E5B9)
    folds = ((h ^ (h >> np.uint64(27))) % np.uint64(n_folds)).astype(np.int32)
    row_fold = np.repeat(folds, M)

    uniq = np.unique(val_items)
    ni = len(uniq)
    j_val = np.searchsorted(uniq, val_items)

    tot_imp = np.bincount(j_val, minlength=ni).astype(np.float64)
    tot_clk = np.bincount(j_val, weights=(val_tgt > 0).astype(np.float64), minlength=ni)

    val_feat = np.zeros((len(val_items), 2), dtype=np.float32)
    for fk in range(n_folds):
        m = row_fold == fk
        if not m.any():
            continue
        f_imp = np.bincount(j_val[m], minlength=ni).astype(np.float64)
        f_clk = np.bincount(j_val[m], weights=(val_tgt[m] > 0).astype(np.float64), minlength=ni)
        oo_imp = np.maximum(tot_imp - f_imp, 0.0)
        oo_clk = np.maximum(tot_clk - f_clk, 0.0)
        ctr = (oo_clk + 0.25) / (oo_imp + 12.0)
        val_feat[m, 0] = ctr[j_val[m]].astype(np.float32)
        val_feat[m, 1] = (np.log1p(oo_imp[j_val[m]]) / 5.0).astype(np.float32)

    test_feat = np.zeros((len(test_items), 2), dtype=np.float32)
    if ni > 0 and len(test_items) > 0:
        jt = np.searchsorted(uniq, test_items)
        hit = (jt < ni) & (uniq[np.minimum(jt, ni - 1)] == test_items)
        full_ctr = (tot_clk + 0.25) / (tot_imp + 12.0)
        test_feat[hit, 0] = full_ctr[jt[hit]].astype(np.float32)
        test_feat[hit, 1] = (np.log1p(tot_imp[jt[hit]]) / 5.0).astype(np.float32)
    return val_feat, test_feat


def build_argus_feature_matrix(
    *,
    c_off: np.ndarray,
    h_off: np.ndarray,
    user_id: np.ndarray,
    feed_id: np.ndarray,
    c_cat: np.ndarray,
    h_cat: np.ndarray,
    c_f: np.ndarray,
    c_emb: np.ndarray,
    h_emb: np.ndarray,
    u_emb: np.ndarray,
    stage1_scores: dict[str, np.ndarray],
    pop_arr: np.ndarray,
    x2_arr: np.ndarray | None,
    cf_arr: np.ndarray | None,
    geom: GeometryProjector,
    val_ctr_feat: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Assemble the complete tabular feature matrix X [n_rows, D] + exact feature names."""
    nf = len(c_off) - 1
    n_rows = len(c_cat)
    M = np.diff(c_off).astype(np.int64)
    H = np.diff(h_off).astype(np.int64)
    feed_code = np.repeat(np.arange(nf, dtype=np.int64), M)

    cols: list[np.ndarray] = []
    names: list[str] = []

    def add(name: str, arr: np.ndarray):
        cols.append(np.asarray(arr, dtype=np.float32).reshape(n_rows, 1))
        names.append(name)

    s1_names = sorted(stage1_scores.keys())
    z_list = []
    for k in s1_names:
        raw = np.asarray(stage1_scores[k], dtype=np.float64)
        zk = zfeed(feed_code, raw)
        z_list.append(zk)
        add(f's1_{k}_z', zk)

        gap_max = np.zeros(n_rows, dtype=np.float32)
        gap_med = np.zeros(n_rows, dtype=np.float32)
        pct = np.zeros(n_rows, dtype=np.float32)
        for fi in range(nf):
            lo, hi = int(c_off[fi]), int(c_off[fi + 1])
            if hi <= lo:
                continue
            v = zk[lo:hi]
            gap_max[lo:hi] = float(v.max()) - v
            gap_med[lo:hi] = v - float(np.median(v))
            ord_i = np.argsort(v, kind='mergesort')
            r = np.empty(hi - lo, dtype=np.float32)
            r[ord_i] = np.linspace(0.0, 1.0, hi - lo, dtype=np.float32)
            pct[lo:hi] = r
        add(f's1_{k}_gap_top1', gap_max)
        add(f's1_{k}_gap_med', gap_med)
        add(f's1_{k}_pct', pct)

    z_mat = np.stack(z_list, axis=1) if z_list else np.zeros((n_rows, 1), dtype=np.float64)
    nn_mean = z_mat.mean(axis=1).astype(np.float32)
    nn_std = z_mat.std(axis=1).astype(np.float32) if z_mat.shape[1] > 1 else np.zeros(n_rows, dtype=np.float32)
    add('s1_mean_z', nn_mean)
    add('s1_spread_std', nn_std)
    for i in range(len(s1_names)):
        for j in range(i + 1, len(s1_names)):
            add(f's1_diff_{s1_names[i]}_{s1_names[j]}', z_mat[:, i] - z_mat[:, j])

    for j in range(5):
        add(f'f{j + 1}', c_f[:, j])
        add(f'f{j + 1}_z', zfeed(feed_code, c_f[:, j]))
    age_sec = f4_to_age_seconds(c_f[:, 3])
    add('f4_log_age_sec', np.log1p(age_sec))
    add('f2_is_zero', (np.abs(c_f[:, 1]) < 1e-6).astype(np.float32))
    add('f5_is_zero', (np.abs(c_f[:, 4]) < 1e-6).astype(np.float32))

    is_home_f2 = np.zeros(n_rows, dtype=np.float32)
    f4_cat_rank = np.zeros(n_rows, dtype=np.float32)
    cat_share = np.zeros(n_rows, dtype=np.float32)
    in_hist_cat = np.zeros(n_rows, dtype=np.float32)
    for fi in range(nf):
        lo, hi = int(c_off[fi]), int(c_off[fi + 1])
        m = hi - lo
        if m == 0:
            continue
        f2_f = c_f[lo:hi, 1]
        nz = f2_f[f2_f > 1e-6]
        if len(nz):
            vals, cnts = np.unique(np.round(nz, 4), return_counts=True)
            mode_val = vals[int(np.argmax(cnts))]
            is_home_f2[lo:hi] = (np.abs(np.round(f2_f, 4) - mode_val) < 1e-4).astype(np.float32)

        cats_f = c_cat[lo:hi]
        hlo, hhi = int(h_off[fi]), int(h_off[fi + 1])
        hcat_set = set(h_cat[hlo:hhi].tolist()) if hhi > hlo else set()
        for c_val in np.unique(cats_f):
            cmask = cats_f == c_val
            idx_c = np.flatnonzero(cmask)
            cat_share[lo + idx_c] = float(len(idx_c) / m)
            if int(c_val) in hcat_set:
                in_hist_cat[lo + idx_c] = 1.0
            if len(idx_c) > 1:
                ord_c = np.argsort(c_f[lo + idx_c, 3], kind='mergesort')
                rk = np.empty(len(idx_c), dtype=np.float32)
                rk[ord_c] = np.linspace(0.0, 1.0, len(idx_c), dtype=np.float32)
                f4_cat_rank[lo + idx_c] = rk

    add('is_home_region_f2', is_home_f2)
    add('f4_cat_rank', f4_cat_rank)
    add('cat_share', cat_share)
    add('in_hist_cat', in_hist_cat)

    c_reg, c_orth = geom.decompose(c_emb, c_cat)
    h_reg, h_orth = (
        geom.decompose(h_emb, h_cat)
        if len(h_emb)
        else (np.zeros((0, geom.reg_basis.shape[0]), np.float32), np.zeros((0, EMB_DIM), np.float32))
    )

    cos_u = np.einsum('ij,ij->i', c_emb, u_emb[feed_code])
    cos_hmax = np.zeros(n_rows, dtype=np.float32)
    cos_reg_h = np.zeros(n_rows, dtype=np.float32)
    cos_orth_hmax = np.zeros(n_rows, dtype=np.float32)
    for fi in range(nf):
        lo, hi = int(c_off[fi]), int(c_off[fi + 1])
        hlo, hhi = int(h_off[fi]), int(h_off[fi + 1])
        if hi > lo and hhi > hlo:
            cos_hmax[lo:hi] = (c_emb[lo:hi] @ h_emb[hlo:hhi].T).max(axis=1)
            h_reg_cent = h_reg[hlo:hhi].mean(axis=0)
            h_reg_cent /= max(float(np.linalg.norm(h_reg_cent)), 1e-6)
            cos_reg_h[lo:hi] = c_reg[lo:hi] @ h_reg_cent
            cos_orth_hmax[lo:hi] = (c_orth[lo:hi] @ h_orth[hlo:hhi].T).max(axis=1)
    add('cos_user', cos_u)
    add('cos_hist_max', cos_hmax)
    add('cos_region_hist', cos_reg_h)
    add('cos_ortho_fine_hist_max', cos_orth_hmax)
    add('cos_ortho_fine_z', zfeed(feed_code, cos_orth_hmax))

    cf_s50 = (
        cf_arr[:, 0].astype(np.float32)
        if (cf_arr is not None and cf_arr.shape[1] > 0)
        else np.zeros(n_rows, np.float32)
    )
    grp = _near_dup_cluster_features(c_off, c_emb, c_f, nn_mean, cos_hmax, cf_s50)
    grp_names = [
        'dup_log_cnt',
        'dup_feed_frac',
        'dup_f1_pct',
        'dup_f2_pct',
        'dup_f5_pct',
        'dup_nn_pct',
        'dup_cos_pct',
        'dup_nn_gap',
        'dup_cf_logsum',
    ]
    for j, nm in enumerate(grp_names):
        add(nm, grp[:, j])

    is_u0 = (user_id == 0).astype(np.float32)[feed_code]
    log_h = np.log1p(H).astype(np.float32)[feed_code]
    log_m = np.log1p(M).astype(np.float32)[feed_code]
    add('is_user0', is_u0)
    add('log_H', log_h)
    add('is_user0_x_logH', is_u0 * log_h)
    add('log_M', log_m)
    add('cat_id', c_cat.astype(np.float32))

    for j in range(pop_arr.shape[1]):
        add(f'pop_{j}', pop_arr[:, j])
    if x2_arr is not None:
        for j in range(x2_arr.shape[1]):
            add(f'x2_{j}', x2_arr[:, j].astype(np.float32))
    if cf_arr is not None:
        for j in range(cf_arr.shape[1]):
            add(f'cf_{j}', cf_arr[:, j].astype(np.float32))
    if val_ctr_feat is not None:
        add('val_oof_ctr', val_ctr_feat[:, 0])
        add('val_oof_log_imp', val_ctr_feat[:, 1])

    X = np.concatenate(cols, axis=1).astype(np.float32)
    X = np.where(np.isfinite(X), X, 0.0)
    return X, names


def audit_feature_drift(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    names: list[str],
    max_ratio: float = 1.5,
) -> dict:
    """Self-audit for train->val leakage/drift: flags any feature whose train AUC lift exceeds max_ratio * val lift."""
    flagged = []
    report = {}
    yt = (y_train > 0).astype(np.int32)
    yv = (y_val > 0).astype(np.int32)
    if yt.sum() == 0 or yv.sum() == 0:
        return {'flagged': [], 'checked': 0}
    for j, nm in enumerate(names):
        xt, xv = X_train[:, j], X_val[:, j]
        if np.std(xt) < 1e-8 or np.std(xv) < 1e-8:
            continue
        at = float(roc_auc_score(yt, xt))
        av = float(roc_auc_score(yv, xv))
        lt = abs(at - 0.5)
        lv = abs(av - 0.5)
        ratio = lt / max(lv, 0.01)
        report[nm] = {'auc_train': round(at, 4), 'auc_val': round(av, 4), 'lift_ratio': round(ratio, 3)}
        if lt > 0.05 and ratio > max_ratio:
            flagged.append(
                {'feature': nm, 'auc_train': round(at, 4), 'auc_val': round(av, 4), 'lift_ratio': round(ratio, 3)}
            )
    return {'checked': len(report), 'n_flagged': len(flagged), 'flagged': flagged[:20]}
