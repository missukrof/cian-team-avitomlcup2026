from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

try:
    import lightgbm as lgb
except ImportError:
    lgb = None


def zfeed_coff(coff: np.ndarray, s: np.ndarray) -> np.ndarray:
    out = np.empty(len(s), dtype=np.float64)
    for i in range(len(coff) - 1):
        a, b = int(coff[i]), int(coff[i + 1])
        v = s[a:b].astype(np.float64)
        mu = v.mean()
        sd = v.std()
        out[a:b] = (v - mu) / (sd if sd > 1e-8 else 1.0)
    return out


def align_score_distribution(coff: np.ndarray, rank_source: np.ndarray, scale_parent: np.ndarray) -> np.ndarray:
    """Match within-feed score distribution of scale_parent while preserving rank_source order."""
    out = np.empty(len(rank_source), dtype=np.float64)
    for a, b in zip(coff[:-1], coff[1:]):
        sl = slice(int(a), int(b))
        idx = np.argsort(rank_source[sl], kind='mergesort')
        vals = np.sort(scale_parent[sl])
        dst = np.empty_like(vals)
        dst[idx] = vals
        out[sl] = dst
    return out


def rank_norm_feed(coff: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Within-feed uniform rank in [-1, 1]."""
    out = np.empty(len(s), dtype=np.float64)
    for i in range(len(coff) - 1):
        a, b = int(coff[i]), int(coff[i + 1])
        m = b - a
        if m <= 1:
            out[a:b] = 0.0
            continue
        r = np.argsort(np.argsort(s[a:b], kind='mergesort')).astype(np.float64)
        out[a:b] = 2.0 * (r / float(m - 1)) - 1.0
    return out


def make_user_folds(feed_uid: np.ndarray, feed_id: np.ndarray, n_folds: int = 5) -> np.ndarray:
    """Deterministic 5-fold split grouped by user_id; every anonymous feed (uid==0) is its own unique user."""
    uid = feed_uid.astype(np.int64)
    fid = feed_id.astype(np.int64)
    key = np.where(uid == 0, -fid - 1, uid)
    return (np.abs(key * np.int64(2654435761)) % n_folds).astype(np.int32)


def ndcg_pessimistic_fast(coff: np.ndarray, tgt: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Pessimistic per-feed NDCG (ties broken with negatives BEFORE positives, matching competition metric)."""
    nf = len(coff) - 1
    out = np.zeros(nf, dtype=np.float64)
    for i in range(nf):
        a, b = int(coff[i]), int(coff[i + 1])
        y = (tgt[a:b] > 0.5).astype(np.int32)
        n_pos = int(y.sum())
        if n_pos == 0:
            continue
        s = score[a:b]

        order = np.lexsort((y, -s))
        ys = y[order]
        pos_idx = np.flatnonzero(ys)
        dcg = float(np.sum(1.0 / np.log2(pos_idx.astype(np.float64) + 2.0)))
        idcg = float(np.sum(1.0 / np.log2(np.arange(n_pos, dtype=np.float64) + 2.0)))
        out[i] = dcg / idcg
    return out


def audit_vs_ref(
    coff: np.ndarray,
    tgt: np.ndarray,
    feed_uid: np.ndarray,
    feed_id: np.ndarray,
    feed_ts: np.ndarray,
    cand_scores: dict[str, np.ndarray],
    ref_scores: dict[str, np.ndarray],
    scored_mask: np.ndarray | None = None,
) -> dict:
    """Full 4-regime + 6 directed user-halves + 3 val_days audit directly against REAL final6."""
    has_clk = np.add.reduceat((tgt > 0.5).astype(np.int32), coff[:-1]) > 0
    m_all = has_clk if scored_mask is None else (has_clk & scored_mask)
    uid = feed_uid.astype(np.int64)
    fid = feed_id.astype(np.int64)
    key = np.where(uid == 0, -fid - 1, uid)
    days = (feed_ts - feed_ts.min()) // 86400

    res = {}
    for reg in ('fresh', 'pub_k4', 'priv_k7', 'x2off_k7'):
        if reg not in cand_scores or reg not in ref_scores:
            continue
        nc = ndcg_pessimistic_fast(coff, tgt, cand_scores[reg])
        nr = ndcg_pessimistic_fast(coff, tgt, ref_scores[reg])
        diff = nc - nr
        delta = float(diff[m_all].mean())

        halves_pos = 0
        for s_idx, mult in enumerate((2654435761, 2246822519, 3266489917)):
            h = (np.abs(key * np.int64(mult)) % 2) == 0
            if diff[m_all & h].mean() > 0:
                halves_pos += 1
            if diff[m_all & (~h)].mean() > 0:
                halves_pos += 1

        day_deltas = []
        for d in sorted(np.unique(days).tolist())[:3]:
            dm = m_all & (days == d)
            if dm.any():
                day_deltas.append(round(float(diff[dm].mean()), 6))
        res[reg] = {
            'ndcg': round(float(nc[m_all].mean()), 6),
            'ref': round(float(nr[m_all].mean()), 6),
            'delta': round(delta, 6),
            'halves_pos': f'{halves_pos}/6',
            'days_pos': f'{sum(x > 0 for x in day_deltas)}/{len(day_deltas)}',
            'day_deltas': day_deltas,
        }
    return res


def _join_orth(key_df: pl.DataFrame, orth_df: pl.DataFrame) -> dict[str, np.ndarray]:
    orth_cast = orth_df.with_columns(
        [
            pl.col('feed_id').cast(key_df.schema['feed_id']),
            pl.col('item_id').cast(key_df.schema['item_id']),
        ]
    )
    j = key_df.join(orth_cast, on=['feed_id', 'item_id'], how='left')
    out = {}
    for c in orth_df.columns:
        if c in ('feed_id', 'item_id'):
            continue
        out[c] = np.nan_to_num(j[c].to_numpy().astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return out


def _get_regime_X(orth: dict[str, np.ndarray], reg: str, cols: list[str]) -> np.ndarray:
    suf = '' if reg == 'fresh' else ('_k4' if reg == 'pub_k4' else '_k7')
    arrs = []
    for c in cols:
        if suf and f'{c}{suf}' in orth:
            arrs.append(orth[f'{c}{suf}'])
        else:
            arrs.append(orth[c])
    return np.column_stack(arrs).astype(np.float32)


def run_d1_row_cold_gate(
    coff, tgt, fid, uid, ts, f6_z, comp_z, orth, comp_name: str, scored_mask: np.ndarray | None = None
) -> dict:
    """D1: Per-row coldness gating: z(f6) + (w_cold * cold + w_warm * (1 - cold)) * z(comp)."""
    folds = make_user_folds(uid, fid, 5)
    grid = [(wc, ww) for wc in (0.0, 0.015, 0.03, 0.05, 0.08, 0.12) for ww in (-0.01, 0.0, 0.015, 0.03, 0.05)]

    oof_scores = {r: np.zeros_like(f6_z[r]) for r in f6_z}
    chosen = []
    for fk in range(5):
        tr_f = (folds != fk) if scored_mask is None else ((folds != fk) & scored_mask)
        va_f = folds == fk
        va_r = np.repeat(va_f, np.diff(coff))
        best_val, best_pair = -1e9, (0.0, 0.0)
        for wc, ww in grid:
            sc_sum = 0.0
            for r in ('pub_k4', 'priv_k7'):
                cold = orth['row_is_cold_k4' if r == 'pub_k4' else 'row_is_cold_k7']
                s = f6_z[r] + (wc * cold + ww * (1.0 - cold)) * comp_z[r]
                sc_sum += float(ndcg_pessimistic_fast(coff, tgt, s)[tr_f].mean())
            if sc_sum > best_val:
                best_val, best_pair = sc_sum, (wc, ww)
        chosen.append(best_pair)
        wc, ww = best_pair
        for r in f6_z:
            c_key = 'row_is_cold' if r == 'fresh' else ('row_is_cold_k4' if r == 'pub_k4' else 'row_is_cold_k7')
            cold = orth[c_key]
            oof_scores[r][va_r] = (f6_z[r] + (wc * cold + ww * (1.0 - cold)) * comp_z[r])[va_r]
    audit = audit_vs_ref(coff, tgt, uid, fid, ts, oof_scores, f6_z, scored_mask=scored_mask)
    return {'name': f'D1_row_cold_{comp_name}', 'chosen_wc_ww': chosen, 'audit': audit, 'oof': oof_scores}


def run_d4_scale_and_fm(coff, tgt, fid, uid, ts, f6_z, bundle, scored_mask: np.ndarray | None = None) -> list[dict]:
    """D4: Within-feed score distribution alignment + rank/z blend + FM/X2 weight scan."""
    results = []

    if 'base96_pub_k4' in bundle:
        hyb = {}
        for r in f6_z:
            r_f6 = rank_norm_feed(coff, f6_z[r])
            hyb[r] = 0.6 * f6_z[r] + 0.4 * r_f6
        results.append(
            {
                'name': 'D4a_rank_plus_0.6z_f6',
                'audit': audit_vs_ref(coff, tgt, uid, fid, ts, hyb, f6_z, scored_mask=scored_mask),
            }
        )

    for comp in ('e5_ns', 'fm', 'f5t2'):
        if f'{comp}_pub_k4' not in bundle:
            continue
        for alpha in (0.02, 0.04, 0.08):
            cand = {}
            for r in f6_z:
                gt = align_score_distribution(coff, bundle[f'{comp}_{r}'].astype(np.float64), f6_z[r])
                cand[r] = f6_z[r] + alpha * gt
            results.append(
                {
                    'name': f'D4b_scale_align_{comp}_a{alpha}',
                    'audit': audit_vs_ref(coff, tgt, uid, fid, ts, cand, f6_z, scored_mask=scored_mask),
                }
            )

    for comp in ('fm', 'f5t2'):
        if f'{comp}_pub_k4' not in bundle:
            continue
        for w in (0.02, 0.04, 0.06, 0.10):
            cand = {r: f6_z[r] + w * zfeed_coff(coff, bundle[f'{comp}_{r}']) for r in f6_z}
            results.append(
                {
                    'name': f'D4c_extra_{comp}_w{w}',
                    'audit': audit_vs_ref(coff, tgt, uid, fid, ts, cand, f6_z, scored_mask=scored_mask),
                }
            )
    return results


def run_d2_residual_gbdt(
    coff,
    tgt,
    fid,
    uid,
    ts,
    f6_z,
    orth_val,
    orth_test,
    f6_test_z,
    feature_cols: list[str],
    tag: str,
    kappa: float = 1.5,
    scored_mask: np.ndarray | None = None,
) -> dict:
    """D2: Residual LightGBM rank_xendcg with init_score = kappa * z(final6) on 5 strict user-OOF folds."""
    assert lgb is not None, 'lightgbm is required for D2!'
    folds = make_user_folds(uid, fid, 5)
    lens = np.diff(coff).astype(np.int32)
    y_all = (tgt > 0.5).astype(np.int32)

    X_reg = {r: _get_regime_X(orth_val, r, feature_cols) for r in f6_z}
    X_test = _get_regime_X(orth_test, 'fresh', feature_cols)

    oof_delta = {r: np.zeros(len(tgt), dtype=np.float64) for r in f6_z}
    test_delta = np.zeros(len(f6_test_z), dtype=np.float64)

    params = {
        'objective': 'rank_xendcg',
        'metric': 'ndcg',
        'ndcg_eval_at': [10, 30],
        'learning_rate': 0.03,
        'num_leaves': 11,
        'max_depth': 4,
        'min_child_samples': 120,
        'subsample': 0.8,
        'subsample_freq': 1,
        'colsample_bytree': 0.8,
        'reg_alpha': 5.0,
        'reg_lambda': 25.0,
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

        X_tr = np.vstack([X_reg['pub_k4'][tr_r], X_reg['priv_k7'][tr_r]])
        y_tr = np.concatenate([y_all[tr_r], y_all[tr_r]])
        init_tr = np.concatenate([kappa * f6_z['pub_k4'][tr_r], kappa * f6_z['priv_k7'][tr_r]])
        g_tr = np.concatenate([lens[tr_f], lens[tr_f]])

        dtr = lgb.Dataset(X_tr, label=y_tr, group=g_tr, init_score=init_tr, free_raw_data=True)
        dva = lgb.Dataset(
            X_reg['priv_k7'][va_r],
            label=y_all[va_r],
            group=lens[va_f],
            init_score=kappa * f6_z['priv_k7'][va_r],
            reference=dtr,
            free_raw_data=True,
        )
        booster = lgb.train(
            params,
            dtr,
            num_boost_round=250,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        best_iters.append(int(booster.best_iteration))
        for r in f6_z:
            oof_delta[r][va_r] = booster.predict(X_reg[r][va_r], num_iteration=booster.best_iteration)
        test_delta += booster.predict(X_test, num_iteration=booster.best_iteration) / 5.0

    best_alpha, best_priv = 1.0, -1e9
    best_audit = None
    best_oof = None
    for alpha in (0.5, 1.0):
        cand = {r: kappa * f6_z[r] + alpha * oof_delta[r] for r in f6_z}
        aud = audit_vs_ref(coff, tgt, uid, fid, ts, cand, f6_z, scored_mask=scored_mask)
        if aud['priv_k7']['delta'] > best_priv:
            best_priv = aud['priv_k7']['delta']
            best_alpha = alpha
            best_audit = aud
            best_oof = cand

    return {
        'name': f'D2_res_xendcg_{tag}',
        'n_feats': len(feature_cols),
        'best_iters': best_iters,
        'best_alpha': best_alpha,
        'audit': best_audit,
        'oof': best_oof,
        'test_score': kappa * f6_test_z + best_alpha * test_delta,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle', required=True, help='Path to d15_final6_bundle.npz')
    ap.add_argument('--orth-dir', required=True, help='Directory with d15_orth_val.parquet and d15_orth_test.parquet')
    ap.add_argument('--out-dir', required=True, help='Output directory for audit JSON & optional test parquet')
    ap.add_argument('--tdft-joint', default='', help='Optional path to tdft_joint_v2_s84 out dir')
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    b = np.load(args.bundle)
    va_fid, va_uid, va_ts, va_coff = b['va_fid'], b['va_uid'], b['va_ts'], b['va_coff']
    va_M, va_iid, va_tgt = b['va_M'], b['va_iid'], b['va_tgt']
    va_sc = b['va_sc'].astype(bool) if 'va_sc' in b else None
    te_fid, te_coff, te_M, te_iid = b['te_fid'], b['te_coff'], b['te_M'], b['te_iid']

    f6_z = {r: zfeed_coff(va_coff, b[f'f6_{r}']) for r in ('fresh', 'pub_k4', 'priv_k7', 'x2off_k7')}
    f6_test_z = zfeed_coff(te_coff, b['f6_test'])

    va_key = pl.DataFrame({'feed_id': np.repeat(va_fid, va_M), 'item_id': va_iid})
    te_key = pl.DataFrame({'feed_id': np.repeat(te_fid, te_M), 'item_id': te_iid})
    orth_val = _join_orth(va_key, pl.read_parquet(Path(args.orth_dir) / 'd15_orth_val.parquet'))
    orth_test = _join_orth(te_key, pl.read_parquet(Path(args.orth_dir) / 'd15_orth_test.parquet'))

    report = {'d1': [], 'd4': [], 'd2_blocks': [], 'd2_all': None}

    print('\n=== [D1] Row-Level Coldness Gating ===', flush=True)
    if 'e5_ns_pub_k4' in b:
        e5_z = {r: zfeed_coff(va_coff, b[f'e5_ns_{r}']) for r in f6_z}
        r_d1 = run_d1_row_cold_gate(
            va_coff, va_tgt, va_fid, va_uid, va_ts, f6_z, e5_z, orth_val, 'e5_ns', scored_mask=va_sc
        )
        print(
            f'  D1 (e5_ns): pub_k4={r_d1["audit"]["pub_k4"]["delta"]:+.6f} ({r_d1["audit"]["pub_k4"]["halves_pos"]}), priv_k7={r_d1["audit"]["priv_k7"]["delta"]:+.6f} ({r_d1["audit"]["priv_k7"]["halves_pos"]})',
            flush=True,
        )
        report['d1'].append({k: v for k, v in r_d1.items() if k != 'oof'})

    if args.tdft_joint and Path(args.tdft_joint).exists():
        td_dir = Path(args.tdft_joint)
        td_map = {'fresh': 'val', 'pub_k4': 'val_k4', 'priv_k7': 'val_k7', 'x2off_k7': 'val_k7_x2off'}
        if all((td_dir / f'tdft_joint_v2_s84_{s}.parquet').exists() for s in td_map.values()):
            td_z = {}
            for r, s in td_map.items():
                df_t = pl.read_parquet(td_dir / f'tdft_joint_v2_s84_{s}.parquet')
                col_s = 'score' if 'score' in df_t.columns else df_t.columns[-1]
                df_t = df_t.select(
                    [
                        pl.col('feed_id').cast(va_key.schema['feed_id']),
                        pl.col('item_id').cast(va_key.schema['item_id']),
                        pl.col(col_s),
                    ]
                )
                arr = va_key.join(df_t, on=['feed_id', 'item_id'], how='left')[col_s].to_numpy()
                td_z[r] = zfeed_coff(va_coff, np.nan_to_num(arr, nan=0.0))
            r_td = run_d1_row_cold_gate(
                va_coff, va_tgt, va_fid, va_uid, va_ts, f6_z, td_z, orth_val, 'tdft_joint_v2_s84', scored_mask=va_sc
            )
            print(
                f'  D1 (tdft_joint_v2_s84): pub_k4={r_td["audit"]["pub_k4"]["delta"]:+.6f} ({r_td["audit"]["pub_k4"]["halves_pos"]}), priv_k7={r_td["audit"]["priv_k7"]["delta"]:+.6f} ({r_td["audit"]["priv_k7"]["halves_pos"]})',
                flush=True,
            )
            report['d1'].append({k: v for k, v in r_td.items() if k != 'oof'})

    print('\n=== [D4] Score-Distribution Alignment + rank/z + FM/X2 Scan ===', flush=True)
    d4_res = run_d4_scale_and_fm(va_coff, va_tgt, va_fid, va_uid, va_ts, f6_z, b, scored_mask=va_sc)
    for item in d4_res:
        a = item['audit']
        print(
            f'  {item["name"]}: pub_k4={a["pub_k4"]["delta"]:+.6f} ({a["pub_k4"]["halves_pos"]}), priv_k7={a["priv_k7"]["delta"]:+.6f} ({a["priv_k7"]["halves_pos"]})',
            flush=True,
        )
    report['d4'] = d4_res

    print('\n=== [D2+D3] Residual LightGBM rank_xendcg (init_score = 1.5 * z(final6)) ===', flush=True)
    blocks = {
        'A_emb_changed': ['emb_cos_tr', 'is_emb_changed'],
        'B_user_mem': ['in_old_train_hist', 'old_train_hist_cnt', 'shown_in_train_noclick', 'shown_in_train_click'],
        'C_cold_aud': [
            'raw_tr_imp',
            'row_is_cold',
            'hist_cnt_all',
            'hist_cnt_vt',
            'seen_in_hist_only',
            'item_audience_cos',
            'item_audience_cnt',
            'feed_cold_frac',
        ],
        'D_dup_grp': ['dup_log_cnt', 'in_dup_group', 'dup_feed_frac', 'dup_f5_pct', 'dup_f1_pct', 'dup_f5_to_max'],
        'E_ease_r': ['ease_sum', 'ease_max', 'ease_rec', 'ease_min', 'ease_sum_z'],
        'F_f4_calib': ['f4_raw', 'is_f4_ultrafresh', 'f1_z', 'f2_z', 'f4_z', 'f5_z', 'feed_M'],
    }
    for bname, cols in blocks.items():
        r_blk = run_d2_residual_gbdt(
            va_coff, va_tgt, va_fid, va_uid, va_ts, f6_z, orth_val, orth_test, f6_test_z, cols, bname, scored_mask=va_sc
        )
        a = r_blk['audit']
        print(
            f'  Block {bname}: pub_k4={a["pub_k4"]["delta"]:+.6f} ({a["pub_k4"]["halves_pos"]}), priv_k7={a["priv_k7"]["delta"]:+.6f} ({a["priv_k7"]["halves_pos"]}), x2off={a["x2off_k7"]["delta"]:+.6f}',
            flush=True,
        )
        report['d2_blocks'].append({k: v for k, v in r_blk.items() if k not in ('oof', 'test_score')})

    all_cols = [c for cols in blocks.values() for c in cols]
    r_all = run_d2_residual_gbdt(
        va_coff,
        va_tgt,
        va_fid,
        va_uid,
        va_ts,
        f6_z,
        orth_val,
        orth_test,
        f6_test_z,
        all_cols,
        'ALL_A_to_F',
        scored_mask=va_sc,
    )
    a = r_all['audit']
    print(
        f'  ALL (A..F, {len(all_cols)} feats): fresh={a["fresh"]["delta"]:+.6f}, pub_k4={a["pub_k4"]["delta"]:+.6f} ({a["pub_k4"]["halves_pos"]}), priv_k7={a["priv_k7"]["delta"]:+.6f} ({a["priv_k7"]["halves_pos"]}), x2off={a["x2off_k7"]["delta"]:+.6f}',
        flush=True,
    )
    report['d2_all'] = {k: v for k, v in r_all.items() if k not in ('oof', 'test_score')}

    pl.DataFrame(
        {
            'feed_id': np.repeat(te_fid, te_M),
            'item_id': te_iid,
            'score': r_all['test_score'].astype(np.float32),
        }
    ).write_parquet(out_dir / 'd2_res_xendcg_all_test.parquet')

    report['elapsed_sec'] = round(time.time() - t0, 1)
    (out_dir / 'd15_eval_report.json').write_text(json.dumps(report, indent=2))
    print(f'\n[D15-EVAL] Saved {out_dir / "d15_eval_report.json"} in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
