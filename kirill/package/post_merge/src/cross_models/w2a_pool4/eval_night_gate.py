"""Unified night gate for 4x5090 runs:
- VAL HMATCH 10.42%: all+r, PUBw, PRVw, b3, early->late, cal_NLL (± SE), correlations, zd_m/s
- 5-fold user-grouped OOF LBFGS clean NLL over [c46a, zp9, sA11, j2, new_model] (weights per fold + OOF dNLL ± SE, t)
- Anti-m5a PUB30 top-1 flip audit: P(df5_next > 0), P(df5_next == 0), d(f5c), d(c_f4), r_cold(f5c)
- 1-factor paired test (--pair A B) and equal-z pool evaluation (--pool M1 M2 ...)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import minimize

DATA_ROOT = Path(os.environ.get('DATA_ROOT', str(Path(os.environ.get('WORKSPACE_ROOT', '.')) / 'data')))
FR_DIR = DATA_ROOT / 'fresh_1113/data'
EVAL_DIR = DATA_ROOT / 'aux_eval'
C51 = EVAL_DIR / 'share_c51b/parts'
HO = EVAL_DIR / 'handoff_1206'

# Exact cold_share bin weights (<0.15, 0.15-0.30, 0.30-0.45, >=0.45=b3)
PUB_W = np.array([0.018312, 0.239230, 0.527057, 0.215401], dtype=np.float64)
PRV_W = np.array([0.011058, 0.148336, 0.513798, 0.326808], dtype=np.float64)


def run_eval(
    models_spec: list[str],
    pair: list[str] | None,
    pool: list[str] | None,
    export_dir: Path | None,
) -> None:
    sv = np.load(EVAL_DIR / 'stack_val.npz')
    vf = sv['feed_id'].astype(np.int64)
    vi = sv['item_id'].astype(np.int64)
    y = sv['y'].astype(np.float64)
    gi = sv['gi'].astype(np.int64)
    starts = sv['starts'].astype(np.int64)
    sizes = sv['sizes'].astype(np.int64)
    nF, n = len(starts), len(y)
    late = sv['late'].astype(bool)
    clean = sv['clean'].astype(bool)
    rule = sv['rule'].astype(np.float64)
    eps = sv['eps'].astype(np.float64)
    user = sv['user'].astype(np.int64)
    uid = np.where(user > 0, user, -(np.arange(nF) + 1))
    user_folds = ((np.abs(uid * 2654435761) % 1000003) % 5).astype(np.int64)
    kv = vf * (1 << 32) + vi

    r_pos = np.arange(n) - np.repeat(starts, sizes) + 1
    disc = 1.0 / np.log2(1.0 + r_pos)
    idcg = np.add.reduceat(y[np.lexsort((-y, gi))] * disc, starts)
    fsum = lambda x: np.add.reduceat(x, starts)
    ndcg_f = lambda s: np.divide(
        np.add.reduceat(y[np.lexsort((y, -s, gi))] * disc, starts), idcg, out=np.zeros(nF), where=idcg > 0
    )
    ys = np.maximum(fsum(y), 1.0)

    def zf_v(s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        m = (fsum(s) / sizes)[gi]
        d = s - m
        sd = np.sqrt(fsum(d * d) / np.maximum(sizes - 1, 1))
        sd[sizes < 2] = 0.0
        return d / (sd[gi] + 1e-6)

    def feed_nll_from_logits(u: np.ndarray) -> np.ndarray:
        mx = np.maximum.reduceat(u, starts)
        lse = np.log(fsum(np.exp(u - mx[gi]))) + mx
        return -(fsum(y * (u - lse[gi]))) / ys

    def cal_nll_f(s: np.ndarray) -> np.ndarray:
        sz = zf_v(s)
        bt, bm = 1.0, 1e9
        for t in np.linspace(0.85, 1.45, 13):
            v = feed_nll_from_logits(t * sz)
            mv = float(v[clean].mean())
            if mv < bm:
                bm, bt = mv, t
        # Fine search around bt
        for t in np.linspace(bt - 0.05, bt + 0.05, 11):
            v = feed_nll_from_logits(t * sz)
            mv = float(v[clean].mean())
            if mv < bm:
                bm, bt = mv, t
        return feed_nll_from_logits(bt * sz)

    def fit_lbfgs_nll(X: np.ndarray, feed_mask: np.ndarray) -> np.ndarray:
        """Fit non-negative weights w (unconstrained positive scale = weights * temp) minimizing clean listwise NLL."""
        k = X.shape[1]
        row_mask = feed_mask[gi]
        f_idx_sub = np.flatnonzero(feed_mask)
        y_sub = y[row_mask]
        # Re-index feeds in mask
        sizes_sub = sizes[feed_mask]
        starts_sub = np.r_[0, np.cumsum(sizes_sub[:-1])]
        gi_sub = np.repeat(np.arange(len(sizes_sub), dtype=np.int64), sizes_sub)
        ys_sub = np.maximum(np.add.reduceat(y_sub, starts_sub), 1.0)
        X_sub = X[row_mask]
        n_fsub = float(len(sizes_sub))

        def obj_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            u = X_sub @ w
            mx = np.maximum.reduceat(u, starts_sub)
            ex = np.exp(u - mx[gi_sub])
            se = np.add.reduceat(ex, starts_sub)
            p = ex / se[gi_sub]
            lse = np.log(se) + mx
            loss = float((-(np.add.reduceat(y_sub * (u - lse[gi_sub]), starts_sub)) / ys_sub).mean())
            # dL/du_i = (p_i * y_sum_f - y_i) / (y_sum_f * n_fsub) = (p_i - y_i / y_sum_f) / n_fsub
            du = (p - y_sub / ys_sub[gi_sub]) / n_fsub
            grad = X_sub.T @ du
            return loss, grad

        w0 = np.full(k, 1.1 / k, dtype=np.float64)
        res = minimize(
            obj_grad, w0, jac=True, method='L-BFGS-B', bounds=[(0.0, 10.0)] * k, options={'ftol': 1e-11, 'maxiter': 200}
        )
        return res.x

    def eval_oof_lbfgs(
        base_cols: list[np.ndarray], new_col: np.ndarray | None = None
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        cols = base_cols if new_col is None else base_cols + [new_col]
        X = np.column_stack(cols)
        oof_nll = np.zeros(nF, dtype=np.float64)
        fold_ws: list[np.ndarray] = []
        for f in range(5):
            tr_m = clean & (user_folds != f)
            va_m = clean & (user_folds == f)
            w = fit_lbfgs_nll(X, tr_m)
            w_norm = w / max(w.sum(), 1e-12)
            fold_ws.append(w_norm)
            u_all = X @ w
            nll_all = feed_nll_from_logits(u_all)
            oof_nll[va_m] = nll_all[va_m]
        return oof_nll[clean], fold_ws

    fmt = lambda d: f'{d.mean() * 1e4:+6.2f}±{d.std(ddof=1) / np.sqrt(len(d)) * 1e4:4.2f}'
    tstat = lambda d: float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-12))

    # Cold share bins on VAL
    tr_it = pq.read_table(EVAL_DIR / 'train_items.parquet')['item_id'].to_numpy().astype(np.int64)
    tr_it.sort()
    idx_cv = np.searchsorted(tr_it, vi)
    cold_v = (idx_cv >= len(tr_it)) | (tr_it[np.minimum(idx_cv, len(tr_it) - 1)] != vi)
    cold_share = fsum(cold_v.astype(np.float64)) / sizes
    bin_masks = [
        clean & (cold_share < 0.15),
        clean & (cold_share >= 0.15) & (cold_share < 0.30),
        clean & (cold_share >= 0.30) & (cold_share < 0.45),
        clean & (cold_share >= 0.45),
    ]
    b3_clean = bin_masks[3]
    b3_all = cold_share >= 0.45
    print(
        f'[VAL clean cold bins] counts={[int(m.sum()) for m in bin_masks]} shares={[round(float(m.sum() / clean.sum()), 4) for m in bin_masks]}'
    )

    def strat_mean(arr: np.ndarray, weights: np.ndarray) -> float:
        return float(sum(w * arr[m].mean() for w, m in zip(weights, bin_masks)))

    def strat_delta_fmt(d: np.ndarray, weights: np.ndarray) -> tuple[str, float, float]:
        mu = float(sum(w * d[m].mean() for w, m in zip(weights, bin_masks)))
        var = float(sum((w * w) * (d[m].var(ddof=1) / max(int(m.sum()), 1)) for w, m in zip(weights, bin_masks)))
        se = float(np.sqrt(max(var, 1e-18)))
        return f'{mu * 1e4:+6.2f}±{se * 1e4:4.2f}', mu, mu / (se + 1e-12)

    fr_vf = np.repeat(
        np.load(FR_DIR / 'val/feed_id.npy').astype(np.int64), np.load(FR_DIR / 'val/M.npy').astype(np.int64)
    )
    fr_vi = np.load(FR_DIR / 'val/c_item_id.npy').astype(np.int64)
    if np.array_equal(fr_vf, vf) and np.array_equal(fr_vi, vi):
        fr_v_pos = None
    else:
        k = fr_vf * (1 << 32) + fr_vi
        o = np.argsort(k)
        fr_v_pos = o[np.searchsorted(k[o], kv)]
        assert np.array_equal(k[fr_v_pos], kv)

    def ld_pq_v(p: Path) -> np.ndarray:
        t = pq.read_table(p, columns=['feed_id', 'item_id', 'score'])
        f, i, s = (
            t['feed_id'].to_numpy().astype(np.int64),
            t['item_id'].to_numpy().astype(np.int64),
            t['score'].to_numpy().astype(np.float64),
        )
        if np.array_equal(f, vf) and np.array_equal(i, vi):
            return s
        k = f * (1 << 32) + i
        o = np.argsort(k)
        pos = o[np.searchsorted(k[o], kv)]
        assert np.array_equal(k[pos], kv)
        return s[pos]

    K_c46a = zf_v(ld_pq_v(C51 / 'c46a_main_hmatch_val.parquet'))
    K_zp9 = zf_v(ld_pq_v(C51 / 'zero_p9_v33_hmatch_val.parquet'))
    S_all11 = zf_v(ld_pq_v(HO / 'sasha_ALL11_3FAM_val.parquet'))
    S_j2 = zf_v(ld_pq_v(HO / 'sasha_JOINT2_s1801_val.parquet'))
    S_A11 = zf_v(sv['sA'] + 4.90 * S_all11)
    M1A = zf_v(0.28 * K_c46a + 0.30 * K_zp9 + 0.42 * S_A11)
    M3A = zf_v(0.94 * M1A + 0.06 * S_j2)

    base_lbfgs_nll, base_lbfgs_ws = eval_oof_lbfgs([K_c46a, K_zp9, S_A11, S_j2], None)
    bw_mean = np.mean(base_lbfgs_ws, axis=0)
    print(
        f'[BASE 5f-OOF LBFGS] [c46a, zp9, sA11, j2] mean_w={[round(float(x), 4) for x in bw_mean]} | OOF_NLL={base_lbfgs_nll.mean():.5f}'
    )

    # Test / PUB30 anti-m5a arrays
    ss = pq.read_table(EVAL_DIR / 'sample_submission.parquet', columns=['feed_id', 'item_id'])
    ref_fid = ss['feed_id'].to_numpy().astype(np.int64)
    ref_iid = ss['item_id'].to_numpy().astype(np.int64)
    N = len(ref_fid)
    ref_key = ref_fid * (1 << 32) + ref_iid
    _, inv_f, cnt_f = np.unique(ref_fid, return_inverse=True, return_counts=True)
    nFt = len(cnt_f)

    def zf_t(s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        mu = np.bincount(inv_f, weights=s, minlength=nFt) / cnt_f
        d = s - mu[inv_f]
        sd = np.sqrt(np.bincount(inv_f, weights=d * d, minlength=nFt) / np.maximum(cnt_f - 1, 1))
        sd[cnt_f < 2] = 0.0
        return d / (sd[inv_f] + 1e-6)

    def rd_pq_t(p: Path) -> np.ndarray:
        t = pq.read_table(p, columns=['feed_id', 'item_id', 'score'])
        f, i, s = (
            t['feed_id'].to_numpy().astype(np.int64),
            t['item_id'].to_numpy().astype(np.int64),
            t['score'].to_numpy().astype(np.float64),
        )
        if np.array_equal(f, ref_fid) and np.array_equal(i, ref_iid):
            return s
        k = f * (1 << 32) + i
        o = np.argsort(k)
        pos = o[np.searchsorted(k[o], ref_key)]
        assert np.array_equal(k[pos], ref_key)
        return s[pos]

    fr_tf_fid = np.load(FR_DIR / 'test/feed_id.npy').astype(np.int64)
    fr_tf_m = np.load(FR_DIR / 'test/M.npy').astype(np.int64)
    fr_tf_ts = np.load(FR_DIR / 'test/ts.npy').astype(np.int64)
    fr_tf = np.repeat(fr_tf_fid, fr_tf_m)
    fr_ti = np.load(FR_DIR / 'test/c_item_id.npy').astype(np.int64)
    if np.array_equal(fr_tf, ref_fid) and np.array_equal(fr_ti, ref_iid):
        fr_t_pos = None
    else:
        k = fr_tf * (1 << 32) + fr_ti
        o = np.argsort(k)
        fr_t_pos = o[np.searchsorted(k[o], ref_key)]
        assert np.array_equal(k[fr_t_pos], ref_key)

    F_test = pd.concat(
        [
            pq.read_table(p, columns=['feed_id', 'timestamp']).to_pandas()
            for p in sorted((EVAL_DIR / 'test_impressions').glob('*.parquet'))
        ],
        ignore_index=True,
    )
    F_test = F_test.sort_values('timestamp', kind='mergesort')
    pub_fids = set(F_test['feed_id'].iloc[:8519].astype(np.int64).tolist())
    pub_mask = np.isin(ref_fid, list(pub_fids))

    c_f4_all = np.load(FR_DIR / 'test/c_f4.npy').astype(np.float64)
    c_f5_all = np.load(FR_DIR / 'test/c_f5.npy').astype(np.float64)
    ts_all = np.repeat(fr_tf_ts, fr_tf_m)
    c_f4 = c_f4_all[fr_t_pos] if fr_t_pos is not None else c_f4_all
    c_f5 = c_f5_all[fr_t_pos] if fr_t_pos is not None else c_f5_all
    ts_t = ts_all[fr_t_pos] if fr_t_pos is not None else ts_all

    f5corr = rd_pq_t(C51 / 'f5corr_test.parquet')
    idx_ct = np.searchsorted(tr_it, ref_iid)
    cold_t = (idx_ct >= len(tr_it)) | (tr_it[np.minimum(idx_ct, len(tr_it) - 1)] != ref_iid)
    pub_cold = pub_mask & cold_t

    ord_it = np.lexsort((ts_t, ref_iid))
    iid_o, ts_o, f5_o = ref_iid[ord_it], ts_t[ord_it], c_f5[ord_it]
    same_next = (iid_o[:-1] == iid_o[1:]) & (ts_o[1:] > ts_o[:-1])
    df5_next = np.full(N, np.nan, dtype=np.float64)
    df5_next[:-1][same_next] = f5_o[1:][same_next] - f5_o[:-1][same_next]
    df5_orig = np.full(N, np.nan, dtype=np.float64)
    df5_orig[ord_it] = df5_next

    f_ord = np.argsort(ref_fid, kind='mergesort')
    f_sorted = ref_fid[f_ord]
    f_starts = np.flatnonzero(np.concatenate([[True], f_sorted[1:] != f_sorted[:-1]]))
    f_ends = np.concatenate([f_starts[1:], [N]])
    pub_s = pub_mask[f_ord]
    f5c_s, f4_s, df5_s = f5corr[f_ord], c_f4[f_ord], df5_orig[f_ord]

    T_c46a = zf_t(rd_pq_t(C51 / 'c46a_main_test.parquet'))
    T_zp9 = zf_t(rd_pq_t(C51 / 'zero_p9_v33_test.parquet'))
    T_s11 = zf_t(rd_pq_t(HO / 'sasha_FULL_ALL11_w490_PRELEAK_test.parquet'))
    T_j2 = zf_t(rd_pq_t(HO / 'sasha_JOINT2_s1801_test.parquet'))
    T_M1A = zf_t(0.28 * T_c46a + 0.30 * T_zp9 + 0.42 * T_s11)
    T_M3A = zf_t(0.94 * T_M1A + 0.06 * T_j2)

    def pub_flip_audit(nm: str, cand: np.ndarray, base: np.ndarray, btag: str) -> None:
        cs, bs = cand[f_ord], base[f_ord]
        old, new = [], []
        for a, b in zip(f_starts.tolist(), f_ends.tolist()):
            if not pub_s[a]:
                continue
            ib = a + int(np.argmax(bs[a:b]))
            ic = a + int(np.argmax(cs[a:b]))
            if ic != ib:
                old.append(ib)
                new.append(ic)
        if not old:
            print(f'    PUB30 {nm:18s} vs {btag}: flips=  0')
            return
        old_a, new_a = np.array(old), np.array(new)
        om, nm_ = ~np.isnan(df5_s[old_a]), ~np.isnan(df5_s[new_a])
        both = om & nm_
        po = float((df5_s[old_a][om] > 0).mean()) if om.any() else float('nan')
        pn = float((df5_s[new_a][nm_] > 0).mean()) if nm_.any() else float('nan')
        zo = float((df5_s[old_a][om] == 0).mean()) if om.any() else float('nan')
        zn = float((df5_s[new_a][nm_] == 0).mean()) if nm_.any() else float('nan')
        pbo = float((df5_s[old_a][both] > 0).mean()) if both.any() else float('nan')
        pbn = float((df5_s[new_a][both] > 0).mean()) if both.any() else float('nan')
        rc = float(np.corrcoef(cand[pub_cold], f5corr[pub_cold])[0, 1])
        df5c_m = float((f5c_s[new_a] - f5c_s[old_a]).mean())
        df4_m = float((f4_s[new_a] - f4_s[old_a]).mean())
        ok_flag = 'PASS' if (pn >= po - 0.015 and zn <= zo + 0.015 and df5c_m >= -0.002 and df4_m >= -0.005) else 'WARN'
        print(
            f'    PUB30 {nm:18s} vs {btag} [{ok_flag}]: flips={len(old_a):3d} r_c(f5c)={rc:+.4f} '
            f'd(f5c)={df5c_m:+.4f} d(f4)={df4_m:+.4f} '
            f'P(df5>0) {po:.3f}->{pn:.3f} (both {pbo:.3f}->{pbn:.3f} n={int(both.sum())}) P(df5==0) {zo:.3f}->{zn:.3f}'
        )

    loaded_v: dict[str, np.ndarray] = {}
    loaded_t: dict[str, np.ndarray] = {}
    raw_stats: dict[str, tuple[float, float]] = {}

    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)

    for spec in models_spec:
        nm, path_s = spec.split('=', 1)
        d = Path(path_s)
        sv_raw = np.load(d / 'val_zs.npy').astype(np.float64)
        if fr_v_pos is not None:
            sv_raw = sv_raw[fr_v_pos]
        tp = d / 'test_zs.npy'
        st_raw = None
        if tp.exists():
            st_raw = np.load(tp).astype(np.float64)
            if fr_t_pos is not None:
                st_raw = st_raw[fr_t_pos]
        loaded_v[nm] = zf_v(sv_raw)
        if st_raw is not None:
            loaded_t[nm] = zf_t(st_raw)
            raw_stats[nm] = (
                abs(float(sv_raw.mean() - st_raw.mean())) / (float(sv_raw.std()) + 1e-8),
                abs(float(sv_raw.std() - st_raw.std())) / (float(sv_raw.std()) + 1e-8),
            )
        if export_dir is not None:
            pq.write_table(
                pa.table(
                    {'feed_id': vf.astype(np.int32), 'item_id': vi.astype(np.int32), 'score': sv_raw.astype(np.float32)}
                ),
                export_dir / f'{nm}_val.parquet',
                compression='zstd',
            )
            if st_raw is not None:
                pq.write_table(
                    pa.table(
                        {
                            'feed_id': ref_fid.astype(np.int32),
                            'item_id': ref_iid.astype(np.int32),
                            'score': st_raw.astype(np.float32),
                        }
                    ),
                    export_dir / f'{nm}_test.parquet',
                    compression='zstd',
                )

    if pool:
        loaded_v['POOL'] = zf_v(sum(loaded_v[k] for k in pool) / len(pool))
        if all(k in loaded_t for k in pool):
            loaded_t['POOL'] = zf_t(sum(loaded_t[k] for k in pool) / len(pool))
            raw_stats['POOL'] = (0.0, 0.0)

    print('\n=== 1. SOLO METRICS (HMATCH 10.42%) + PUBw / PRVw / b3 / early->late / cal_NLL / CORR / zd ===')
    hdr = f'{"Name":26s} | {"all+r":>8s} | {"PUBw":>8s} | {"PRVw":>8s} | {"b3":>8s} | {"early->late":>15s} | {"cal_NLL":>7s} | {"rM3A":>6s} | {"rS11":>6s} | {"rzp9":>6s} | {"PUB_f5c":>7s} | {"zd_m/s":>11s}'
    print(hdr)
    for nm, zv, zt in [
        ('REF_M3A (0.404431 LB)', M3A, T_M3A),
        ('REF_M1A (3pil)', M1A, T_M1A),
        ('REF_Sasha_A11', S_A11, T_s11),
        ('REF_zero_p9', K_zp9, T_zp9),
    ]:
        nr = ndcg_f(zv + rule + eps)
        nll = cal_nll_f(zv)[clean].mean()
        rc = f'{np.corrcoef(zt[pub_cold], f5corr[pub_cold])[0, 1]:+.4f}'
        print(
            f'{nm:26s} | {nr.mean():.6f} | {strat_mean(nr, PUB_W):.6f} | {strat_mean(nr, PRV_W):.6f} '
            f'| {nr[b3_clean].mean():.6f} | {nr[~late].mean():.5f}->{nr[late].mean():.5f} | {nll:.5f} '
            f'| {np.corrcoef(zv, M3A)[0, 1]:.4f} | {np.corrcoef(zv, S_A11)[0, 1]:.4f} | {np.corrcoef(zv, K_zp9)[0, 1]:.4f} '
            f'| {rc:>7s} |     n/a    '
        )

    for nm, zv in loaded_v.items():
        nr = ndcg_f(zv + rule + eps)
        nll = cal_nll_f(zv)[clean].mean()
        zt = loaded_t.get(nm)
        rc = f'{np.corrcoef(zt[pub_cold], f5corr[pub_cold])[0, 1]:+.4f}' if zt is not None else '   n/a '
        zm, zs = raw_stats.get(nm, (float('nan'), float('nan')))
        zds = f'{zm:.4f}/{zs:.4f}' if np.isfinite(zm) else '   n/a    '
        print(
            f'{nm:26s} | {nr.mean():.6f} | {strat_mean(nr, PUB_W):.6f} | {strat_mean(nr, PRV_W):.6f} '
            f'| {nr[b3_clean].mean():.6f} | {nr[~late].mean():.5f}->{nr[late].mean():.5f} | {nll:.5f} '
            f'| {np.corrcoef(zv, M3A)[0, 1]:.4f} | {np.corrcoef(zv, S_A11)[0, 1]:.4f} | {np.corrcoef(zv, K_zp9)[0, 1]:.4f} '
            f'| {rc:>7s} | {zds:>11s}'
        )

    if pair:
        na, nb = pair
        za, zb = loaded_v[na], loaded_v[nb]
        d_all = ndcg_f(zb + rule + eps) - ndcg_f(za + rule + eps)
        d_nll = cal_nll_f(zb)[clean] - cal_nll_f(za)[clean]
        pw_s, _, pw_t = strat_delta_fmt(d_all, PUB_W)
        rv_s, _, rv_t = strat_delta_fmt(d_all, PRV_W)
        print(f'\n=== 2. 1-FACTOR PAIRED TEST: {nb} MINUS {na} ===')
        print(
            f'  all+r: {fmt(d_all)} (t={tstat(d_all):+.2f}) | PUBw {pw_s} (t={pw_t:+.2f}) | PRVw {rv_s} (t={rv_t:+.2f})'
        )
        print(
            f'  early: {fmt(d_all[~late])} | late {fmt(d_all[late])} | b3(cln) {fmt(d_all[b3_clean])} | b3(all) {fmt(d_all[b3_all])}'
        )
        print(f'  cal_dNLL: {fmt(d_nll)} (t={tstat(d_nll):+.2f}) | r(A,B)={np.corrcoef(za, zb)[0, 1]:.4f}')

    ref_m3 = ndcg_f(M3A + rule + eps)
    nll_m3 = cal_nll_f(M3A)[clean]
    ref_m1 = ndcg_f(M1A + rule + eps)
    nll_m1 = cal_nll_f(M1A)[clean]

    print('\n=== 3. BLEND ON TOP OF M3A (0.404431 LB) & M1A + 5-FOLD USER OOF LBFGS NLL + ANTI-M5A PUB30 ===')
    for nm, zv in loaded_v.items():
        zt = loaded_t.get(nm)
        print(f'\n--- {nm} ---')
        # 5-fold user-grouped OOF LBFGS clean NLL
        oof_nll, fold_ws = eval_oof_lbfgs([K_c46a, K_zp9, S_A11, S_j2], zv)
        dn_oof = oof_nll - base_lbfgs_nll
        w_new_folds = [round(float(w[4]), 4) for w in fold_ws]
        w_mean = [round(float(x), 4) for x in np.mean(fold_ws, axis=0)]
        n_pos_folds = sum(1 for w in fold_ws if w[4] > 0.02)
        print(
            f'  5f-OOF LBFGS [c46a,zp9,sA11,j2,NEW]: mean_w={w_mean} | w_NEW_folds={w_new_folds} (>0.02: {n_pos_folds}/5) '
            f'| OOF_dNLL={fmt(dn_oof)} (t={tstat(dn_oof):+.2f})'
        )
        for tag, bv, bt, bnd, bnll, btag in [
            (
                'add06_M3A',
                0.94 * M3A + 0.06 * zv,
                (zf_t(0.94 * T_M3A + 0.06 * zt) if zt is not None else None),
                ref_m3,
                nll_m3,
                'M3A',
            ),
            (
                'add08_M3A',
                0.92 * M3A + 0.08 * zv,
                (zf_t(0.92 * T_M3A + 0.08 * zt) if zt is not None else None),
                ref_m3,
                nll_m3,
                'M3A',
            ),
            (
                'add10_M3A',
                0.90 * M3A + 0.10 * zv,
                (zf_t(0.90 * T_M3A + 0.10 * zt) if zt is not None else None),
                ref_m3,
                nll_m3,
                'M3A',
            ),
            (
                'add08_M1A',
                0.92 * M1A + 0.08 * zv,
                (zf_t(0.92 * T_M1A + 0.08 * zt) if zt is not None else None),
                ref_m1,
                nll_m1,
                'M1A',
            ),
            (
                'slotS8_M1A',
                0.28 * K_c46a + 0.30 * K_zp9 + 0.34 * S_A11 + 0.08 * zv,
                (zf_t(0.28 * T_c46a + 0.30 * T_zp9 + 0.34 * T_s11 + 0.08 * zt) if zt is not None else None),
                ref_m1,
                nll_m1,
                'M1A',
            ),
        ]:
            d = ndcg_f(bv + rule + eps) - bnd
            dn = cal_nll_f(bv)[clean] - bnll
            pw_s, _, pw_t = strat_delta_fmt(d, PUB_W)
            rv_s, _, rv_t = strat_delta_fmt(d, PRV_W)
            print(
                f'  {tag:12s} vs {btag} | all {fmt(d)} | PUBw {pw_s}({pw_t:+.2f}) | PRVw {rv_s}({rv_t:+.2f}) '
                f'| b3 {fmt(d[b3_clean])} | e/l {d[~late].mean() * 1e4:+5.2f}/{d[late].mean() * 1e4:+5.2f} '
                f'| dNLL {fmt(dn)}({tstat(dn):+.2f})'
            )
            if bt is not None and tag in ('add08_M3A', 'add10_M3A', 'slotS8_M1A'):
                pub_flip_audit(tag, bt, T_M3A if btag == 'M3A' else T_M1A, btag)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--models', nargs='+', required=True)
    p.add_argument('--pair', nargs=2, default=None)
    p.add_argument('--pool', nargs='*', default=None)
    p.add_argument('--export-dir', type=Path, default=None)
    a = p.parse_args()
    run_eval(a.models, a.pair, a.pool, a.export_dir)


if __name__ == '__main__':
    main()
