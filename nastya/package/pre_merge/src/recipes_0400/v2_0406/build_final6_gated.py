from __future__ import annotations

import os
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
from recipes_0400.common.metrics import break_ties_fp32, ndcg_pessimistic_per_feed, verify_submission_frame, zfeed
from recipes_0400.r6_ensemble_submit.judge_0400 import make_six_user_halves


def _splice_top40(
    base_sc: np.ndarray, new_sc: np.ndarray, coff: np.ndarray, k: int = 40, margin: float = 1e-3
) -> np.ndarray:
    """Keep tail (rank > k in base_sc) strictly below the re-ranked top-k."""
    out = base_sc.astype(np.float64).copy()
    for i in range(len(coff) - 1):
        a, b = int(coff[i]), int(coff[i + 1])
        m = b - a
        if m <= k:
            out[a:b] = new_sc[a:b]
            continue
        bs = base_sc[a:b]
        idx = np.argpartition(bs, -k)[-k:]
        mask = np.zeros(m, dtype=bool)
        mask[idx] = True
        tail_max = float(bs[~mask].max())
        top_new = new_sc[a:b][mask].astype(np.float64)
        shift = (tail_max + margin) - float(top_new.min())
        out[a:b][mask] = top_new + max(shift, 0.0)
    return out


R6 = ROOT / 'r6_prelim_work'
STORE = R6 / 'store'
SUB_DIR = R6 / 'submissions'


def _load_aligned(path: Path, key_df: pl.DataFrame) -> np.ndarray:
    d = pl.read_parquet(path).select(
        pl.col('feed_id').cast(pl.Int64),
        pl.col('item_id').cast(pl.Int64),
        pl.col('score').cast(pl.Float64).alias('s'),
    )
    j = key_df.join(d, on=['feed_id', 'item_id'], how='left').sort('_r')
    if j['s'].null_count() > 0:
        raise ValueError(f'Missing {j["s"].null_count()} rows in {path}')
    return j['s'].to_numpy()


def _load_regime_dict(
    key_df: pl.DataFrame,
    code: np.ndarray,
    regime: str,
    extra_runs: list[tuple[str, Path]],
) -> dict[str, np.ndarray]:
    alt_suf = 'val_k7' if regime == 'val_k7_x2off' else regime
    out: dict[str, np.ndarray] = {}
    out['b96'] = _load_aligned(R6 / f'recipes_0400/anchor_base96/base96_{alt_suf}.parquet', key_df)
    out['f5t2'] = _load_aligned(ROOT / f'deliveries/f5t2/f5t2_{alt_suf}.parquet', key_df)
    out['e10j'] = _load_aligned(R6 / f'alt10_parts/e10j80_{alt_suf}.parquet', key_df)
    out['e11j'] = _load_aligned(R6 / f'alt10_parts/e11j82_{alt_suf}.parquet', key_df)

    for name, rdir in extra_runs:
        p = rdir / f'{name}_{regime}.parquet'
        if not p.exists() and regime == 'val_k7_x2off':
            p = rdir / f'{name}_val_k7.parquet'
        if not p.exists() and regime == 'test_x2off':
            p = rdir / f'{name}_test.parquet'
        out[name] = zfeed(code, _load_aligned(p, key_df))
    return out


def _build_alt10_and_final4(
    d: dict[str, np.ndarray],
    code: np.ndarray,
    M_row: np.ndarray,
    seg_row: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    zb96 = zfeed(code, d['b96'])
    ze10 = zfeed(code, d['e10j'])
    ze11 = zfeed(code, d['e11j'])
    alt10 = zb96 + 0.3 * np.maximum(d['f5t2'], 0.0) + 0.05 * ze10 + 0.2 * (M_row > 120).astype(np.float64) * ze11

    w_lut = np.array([0.0, 0.12, 0.06, 0.22], dtype=np.float64)
    w_r1 = w_lut[seg_row]
    final4 = alt10 + w_r1 * d['r1_joint_s82']
    return alt10, final4


def _make_segments(M: np.ndarray, H: np.ndarray, uid: np.ndarray) -> np.ndarray:
    """0: short<=40, 1: mid_40..120, 2: long>120, 3: anon_or_H0 (priority)."""
    seg = np.zeros(len(M), dtype=np.int32)
    seg[(M > 40) & (M <= 120)] = 1
    seg[M > 120] = 2
    seg[(uid == 0) | (H == 0)] = 3
    return seg


def _audit_vs_base(
    name: str,
    scores_by_regime: dict[str, np.ndarray],
    base_by_regime: dict[str, np.ndarray],
    va_code: np.ndarray,
    va_tgt: np.ndarray,
    va_sc: np.ndarray,
    va_uid: np.ndarray,
    va_ts: np.ndarray,
    va_seg_f: np.ndarray,
) -> dict:
    halves = make_six_user_halves(va_uid, va_sc)
    days = (va_ts // 86400).astype(np.int64)
    udays = np.sort(np.unique(days[va_sc]))
    day_bins = np.array_split(udays, 3)

    rep = {'name': name, 'regimes': {}, 'pass_all_4': True, 'min_halves_won': 6, 'min_days_won': 3}
    for rname in ('fresh', 'pub_k4', 'priv_k7', 'x2off_k7'):
        sb = ndcg_pessimistic_per_feed(va_code, va_tgt, base_by_regime[rname])
        sc = ndcg_pessimistic_per_feed(va_code, va_tgt, scores_by_regime[rname])
        diff = sc[va_sc] - sb[va_sc]
        delta = float(diff.mean())
        se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
        t_stat = delta / max(se, 1e-12)
        hw = 0
        min_hd = 1e9
        for hm in halves:
            hd = float((sc[hm] - sb[hm]).mean())
            if hd > 0:
                hw += 1
            min_hd = min(min_hd, hd)
        dw = 0
        day_deltas = {}
        for di, dbin in enumerate(day_bins):
            dm = va_sc & np.isin(days, dbin)
            dd = float((sc[dm] - sb[dm]).mean())
            if dd > 0:
                dw += 1
            day_deltas[f'd{di}'] = round(dd, 6)
        seg_deltas = {}
        for si, sn in enumerate(('short<=40', 'mid_40..120', 'long>120', 'anon_or_H0')):
            sm = va_sc & (va_seg_f == si)
            seg_deltas[sn] = round(float((sc[sm] - sb[sm]).mean()), 6) if sm.any() else 0.0

        rep['regimes'][rname] = {
            'base': round(float(sb[va_sc].mean()), 6),
            'cand': round(float(sc[va_sc].mean()), 6),
            'delta': round(delta, 6),
            't_stat': round(t_stat, 2),
            'halves_won': hw,
            'min_half_delta': round(min_hd, 6),
            'days_won': dw,
            'day_deltas': day_deltas,
            'seg_deltas': seg_deltas,
        }
        if delta <= 0 or hw < 5 or dw < 2:
            rep['pass_all_4'] = False
        rep['min_halves_won'] = min(rep['min_halves_won'], hw)
        rep['min_days_won'] = min(rep['min_days_won'], dw)
    return rep


def _make_meta_features(
    d: dict[str, np.ndarray],
    final4: np.ndarray,
    model_names: list[str],
    code: np.ndarray,
    M_row: np.ndarray,
    H_row: np.ndarray,
    uid0_row: np.ndarray,
    cand_f: np.ndarray,
) -> np.ndarray:
    zf4 = zfeed(code, final4)
    mats = [zf4, zfeed(code, d['b96']), d['f5t2'], zfeed(code, d['e10j']), zfeed(code, d['e11j'])]
    v_stack = []
    for m in model_names:
        mats.append(d[m])
        v_stack.append(d[m])
    V = np.column_stack(v_stack)

    v_mean = V.mean(axis=1)
    v_std = V.std(axis=1)
    v_max = V.max(axis=1)
    v_min = V.min(axis=1)
    delta_mean_f4 = v_mean - zf4

    nf = int(code.max()) + 1
    f4_max = np.full(nf, -1e9, dtype=np.float64)
    np.maximum.at(f4_max, code, zf4)
    margin_top1 = zf4 - f4_max[code]

    X = np.column_stack(
        [
            *mats,
            v_mean,
            v_std,
            v_max,
            v_min,
            delta_mean_f4,
            margin_top1,
            np.log1p(M_row),
            np.log1p(H_row),
            uid0_row,
            cand_f[:, :5],
        ]
    ).astype(np.float32)
    return X


def main():
    t0 = time.time()

    candidate_runs = [
        'r1_joint_s82',
        'r1_xdec_s82',
        'r2_cf_full_s82',
        'r2_cf_primary_s91',
        'r3_debiased_s82',
        'xdec_v2_s82',
        'hstu_rf_s82',
        'hstu_rf_s83',
        'joint_v2_s82',
        'joint_v2_s83',
        'xdec_v2_s83',
        'gbdt_300k_s82',
    ]
    extra_runs: list[tuple[str, Path]] = []
    for name in candidate_runs:
        rdir = R6 / f'run_{name}/out'
        if (rdir / f'{name}_val.parquet').exists() and (rdir / f'{name}_test.parquet').exists():
            extra_runs.append((name, rdir))
    model_names = [n for n, _ in extra_runs]
    print(f'[final6] Loaded {len(model_names)} complete Stage-1 models: {model_names}', flush=True)

    with np.load(STORE / 'val/feeds.npz') as f:
        va_fid, va_uid, va_ts, va_coff, va_hoff = f['feed_id'], f['user_id'], f['ts'], f['c_off'], f['h_off']
    with np.load(STORE / 'val/cand.npz') as c:
        va_item, va_f, va_tgt = c['item'], c['f'].astype(np.float32), c['tgt'].astype(np.float64)
    va_M = np.diff(va_coff).astype(np.int64)
    va_H = np.diff(va_hoff).astype(np.int64)
    va_code = np.repeat(np.arange(len(va_fid), dtype=np.int64), va_M)
    va_M_row = np.repeat(va_M, va_M)
    va_H_row = np.repeat(va_H, va_M)
    va_uid0_row = np.repeat((va_uid == 0).astype(np.float32), va_M)
    va_seg_f = _make_segments(va_M, va_H, va_uid)
    va_seg_row = np.repeat(va_seg_f, va_M)
    va_sc = scored_feed_mask(va_fid, va_uid, va_ts)
    va_key = pl.DataFrame({'feed_id': np.repeat(va_fid, va_M), 'item_id': va_item}).with_row_index('_r')

    reg_map = {'fresh': 'val', 'pub_k4': 'val_k4', 'priv_k7': 'val_k7', 'x2off_k7': 'val_k7_x2off'}
    val_dicts = {}
    alt10_va = {}
    final4_va = {}
    for rname, suf in reg_map.items():
        val_dicts[rname] = _load_regime_dict(va_key, va_code, suf, extra_runs)
        alt10_va[rname], final4_va[rname] = _build_alt10_and_final4(val_dicts[rname], va_code, va_M_row, va_seg_row)
        s_a = ndcg_pessimistic_per_feed(va_code, va_tgt, alt10_va[rname])[va_sc].mean()
        s_f4 = ndcg_pessimistic_per_feed(va_code, va_tgt, final4_va[rname])[va_sc].mean()
        print(f'  [baseline {rname}] alt10={s_a:.6f} -> final4={s_f4:.6f} (delta={s_f4 - s_a:+.6f})', flush=True)

    u_hash = (np.abs(va_uid.astype(np.int64)) * np.int64(2654435761) + va_fid.astype(np.int64) * (va_uid == 0)) % 5
    folds = [u_hash == k for k in range(5)]

    add_models = [m for m in model_names if m != 'r1_joint_s82']
    oof_A = {r: final4_va[r].copy() for r in reg_map}
    full_seg_weights = np.zeros((4, len(add_models)), dtype=np.float64)
    rep_A = {'name': 'MethodA_skipped', 'pass_all_4': False}

    print('\n[Method B] Training 5-fold user-OOF Top-40 LightGBM Meta-Reranker...', flush=True)

    X_val = {
        r: _make_meta_features(val_dicts[r], final4_va[r], model_names, va_code, va_M_row, va_H_row, va_uid0_row, va_f)
        for r in reg_map
    }

    def _top40_mask(base_sc: np.ndarray, coff: np.ndarray, k: int = 40) -> np.ndarray:
        m = np.zeros(len(base_sc), dtype=bool)
        for i in range(len(coff) - 1):
            a, b = coff[i], coff[i + 1]
            if b - a <= k:
                m[a:b] = True
            else:
                idx = np.argpartition(base_sc[a:b], -(k))[-(k):]
                m[a + idx] = True
        return m

    t40_masks = {r: _top40_mask(final4_va[r], va_coff, 40) for r in reg_map}
    y_bin = (va_tgt > 0.5).astype(int)
    has_clk = np.add.reduceat(y_bin, va_coff[:-1]) > 0

    oof_B_raw = {r: np.zeros(len(va_code), dtype=np.float64) for r in reg_map}
    lgb_models = []
    for fk in range(5):
        tr_fm = (~folds[fk]) & has_clk
        va_fm = folds[fk]

        X_tr_parts, y_tr_parts, g_tr_parts = [], [], []
        for tr_reg in ('pub_k4', 'priv_k7'):
            tm = t40_masks[tr_reg] & tr_fm[va_code]
            g = np.bincount(va_code[tm], minlength=len(va_fid))
            g = g[g > 0]
            X_tr_parts.append(X_val[tr_reg][tm])
            y_tr_parts.append(y_bin[tm])
            g_tr_parts.append(g)
        X_tr_f = np.vstack(X_tr_parts)
        y_tr_f = np.concatenate(y_tr_parts)
        g_tr_f = np.concatenate(g_tr_parts)

        vm_es = t40_masks['priv_k7'] & (va_fm & has_clk)[va_code]
        g_es = np.bincount(va_code[vm_es], minlength=len(va_fid))
        g_es = g_es[g_es > 0]

        rk = lgb.LGBMRanker(
            objective='rank_xendcg',
            n_estimators=600,
            learning_rate=0.02,
            num_leaves=15,
            max_depth=4,
            min_child_samples=120,
            subsample=0.75,
            subsample_freq=1,
            colsample_bytree=0.65,
            reg_alpha=8.0,
            reg_lambda=25.0,
            random_state=82 + fk,
            n_jobs=8,
            verbose=-1,
        )
        rk.fit(
            X_tr_f,
            y_tr_f,
            group=g_tr_f.tolist(),
            eval_set=[(X_val['priv_k7'][vm_es], y_bin[vm_es])],
            eval_group=[g_es.tolist()],
            eval_at=[10],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        lgb_models.append(rk)
        va_rm = va_fm[va_code]
        for r in reg_map:
            oof_B_raw[r][va_rm] = rk.predict(X_val[r][va_rm])

    best_alpha = 0.0
    best_rep_B = None
    best_oof_B = None
    for alpha in (0.05, 0.10, 0.15, 0.25, 0.40, 0.60, 0.80, 1.0):
        cand_B = {}
        for r in reg_map:
            base_z = zfeed(va_code, oof_A[r] if rep_A['pass_all_4'] else final4_va[r])
            meta_z = zfeed(va_code, oof_B_raw[r])
            blended_top = (1.0 - alpha) * base_z + alpha * meta_z
            cand_B[r] = _splice_top40(base_z, blended_top, va_coff, k=40)
        rep = _audit_vs_base(
            f'MethodB_Top40_a{alpha}', cand_B, final4_va, va_code, va_tgt, va_sc, va_uid, va_ts, va_seg_f
        )
        print(
            f'  [Top40 alpha={alpha}] pass={rep["pass_all_4"]} '
            f'fresh={rep["regimes"]["fresh"]["delta"]:+.6f} '
            f'k4={rep["regimes"]["pub_k4"]["delta"]:+.6f} '
            f'k7={rep["regimes"]["priv_k7"]["delta"]:+.6f} '
            f'x2off={rep["regimes"]["x2off_k7"]["delta"]:+.6f} '
            f'min_hw={rep["min_halves_won"]}/6',
            flush=True,
        )
        if rep['pass_all_4']:
            score_j = (
                0.25 * rep['regimes']['pub_k4']['delta']
                + 0.55 * rep['regimes']['priv_k7']['delta']
                + 0.20 * rep['regimes']['x2off_k7']['delta']
            )
            if best_rep_B is None or score_j > best_alpha:
                best_alpha = score_j
                best_rep_B = (alpha, rep)
                best_oof_B = cand_B

    winner_name = None
    winner_rep = None
    winner_mode = None
    winner_alpha = 0.0

    if best_rep_B is not None:
        winner_alpha, winner_rep = best_rep_B
        winner_mode = 'hybrid_B' if rep_A['pass_all_4'] else 'top40_B'
        winner_name = winner_rep['name']
    elif rep_A['pass_all_4']:
        winner_mode = 'seg_A'
        winner_rep = rep_A
        winner_name = rep_A['name']

    if winner_rep is None:
        print('\n[GATE] NO candidate passed strict 4-regime gate over final4. Not overwriting submission.', flush=True)
        (SUB_DIR / 'final6_v2_gated_audit.json').write_text(json.dumps({'passed': False, 'rep_A': rep_A}, indent=2))
        return

    print(
        f'\n[WINNER] {winner_name} (mode={winner_mode}) PASSED strict 4-regime gate! Building test submission...',
        flush=True,
    )

    with np.load(STORE / 'test/feeds.npz') as f:
        te_fid, te_uid, te_coff, te_hoff = f['feed_id'], f['user_id'], f['c_off'], f['h_off']
    with np.load(STORE / 'test/cand.npz') as c:
        te_item, te_f = c['item'], c['f'].astype(np.float32)
    te_M = np.diff(te_coff).astype(np.int64)
    te_H = np.diff(te_hoff).astype(np.int64)
    te_code = np.repeat(np.arange(len(te_fid), dtype=np.int64), te_M)
    te_M_row = np.repeat(te_M, te_M)
    te_H_row = np.repeat(te_H, te_M)
    te_uid0_row = np.repeat((te_uid == 0).astype(np.float32), te_M)
    te_seg_f = _make_segments(te_M, te_H, te_uid)
    te_seg_row = np.repeat(te_seg_f, te_M)
    te_key = pl.DataFrame({'feed_id': np.repeat(te_fid, te_M), 'item_id': te_item}).with_row_index('_r')

    te_dict = _load_regime_dict(te_key, te_code, 'test', extra_runs)
    _, final4_te = _build_alt10_and_final4(te_dict, te_code, te_M_row, te_seg_row)

    base_te = final4_te.copy()
    if winner_mode in ('seg_A', 'hybrid_B'):
        for seg_id in range(4):
            sm_r = te_seg_row == seg_id
            for mi, mname in enumerate(add_models):
                if full_seg_weights[seg_id, mi] > 0:
                    base_te[sm_r] += full_seg_weights[seg_id, mi] * te_dict[mname][sm_r]

    if winner_mode in ('top40_B', 'hybrid_B'):
        X_te = _make_meta_features(te_dict, final4_te, model_names, te_code, te_M_row, te_H_row, te_uid0_row, te_f)
        meta_te = np.mean([rk.predict(X_te) for rk in lgb_models], axis=0)
        bz = zfeed(te_code, base_te)
        mz = zfeed(te_code, meta_te)
        final_te = _splice_top40(bz, (1.0 - winner_alpha) * bz + winner_alpha * mz, te_coff, k=40)
    else:
        final_te = base_te

    sample = pl.read_parquet(R6 / 'sample_submission.parquet').select('feed_id', 'item_id')
    fids_te = np.repeat(te_fid, te_M)
    clean_te = break_ties_fp32(fids_te, te_item, final_te)
    sub = pl.DataFrame({'feed_id': fids_te, 'item_id': te_item, 'score': clean_te})
    sub = sample.join(sub, on=['feed_id', 'item_id'], how='left')
    assert sub['score'].null_count() == 0

    out_path = SUB_DIR / 'final6_v2_gated.parquet'
    sub.write_parquet(out_path)
    ver = verify_submission_frame(sub, sample)
    audit = {
        'passed': True,
        'winner': winner_name,
        'mode': winner_mode,
        'alpha': winner_alpha,
        'models_used': model_names,
        'seg_weights': {
            sn: {
                add_models[i]: round(float(full_seg_weights[si, i]), 4)
                for i in range(len(add_models))
                if full_seg_weights[si, i] > 1e-4
            }
            for si, sn in enumerate(('short<=40', 'mid_40..120', 'long>120', 'anon_or_H0'))
        },
        'gate_audit': winner_rep,
        'verify_submission_frame': ver,
        'elapsed_sec': round(time.time() - t0, 1),
        'path': str(out_path),
    }
    (SUB_DIR / 'final6_v2_gated_audit.json').write_text(json.dumps(audit, indent=2))
    print(f'\n[SAVED] {out_path} | verify={ver}', flush=True)


if __name__ == '__main__':
    main()
