from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import break_ties_fp32, verify_submission_frame, zfeed
from recipes_0400.r6_ensemble_submit.judge_0400 import combine_family_scores, optimize_family_weights_6half
from recipes_0400.r6_ensemble_submit.leak_boosters import apply_anon_history_overlap, fit_val_oof_residual_calibrator


def _read_aligned_z(paths: list[str], key_df: pl.DataFrame, feed_code: np.ndarray) -> np.ndarray:
    """Read one or more seed parquet files belonging to ONE family -> equal-z mean (0 free params!)."""
    acc = np.zeros(key_df.height, dtype=np.float64)
    for p in paths:
        d = pl.read_parquet(p).select(
            pl.col('feed_id').cast(pl.Int64),
            pl.col('item_id').cast(pl.Int64),
            pl.col('score').cast(pl.Float64).alias('s'),
        )
        j = key_df.join(d, on=['feed_id', 'item_id'], how='left').sort('_r')
        if j['s'].null_count() > 0:
            raise ValueError(f'{p}: missing {j["s"].null_count()} rows vs split keys')
        s = j['s'].to_numpy()
        if not np.isfinite(s).all():
            raise ValueError(f'{p}: non-finite scores')
        acc += zfeed(feed_code, s)
    return zfeed(feed_code, acc / max(len(paths), 1))


def build_final_submissions(argv=None) -> dict:
    """Manifest JSON format:
    {
      "families": {
        "r1_xdec": {"x2_heavy": true, "val_k4": [...], "val_k7": [...], "val_k7_x2off": [...], "test": [...]},
        "r2_cf_primary": {"x2_heavy": false, "val_k4": [...], "val_k7": [...], "val_k7_x2off": [...], "test": [...]},
        ...
      }
    }
    """
    ap = argparse.ArgumentParser(description='Recipe 6: Dual Final Submission Builder & Verifier')
    ap.add_argument('--store', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--sample-submission', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--shield-x2-scale', type=float, default=0.65)
    ap.add_argument('--enable-anon-leak', action='store_true')
    ap.add_argument('--enable-val-oof-cal', action='store_true')
    args = ap.parse_args(argv)

    store_dir = Path(args.store)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(args.manifest).read_text())
    fams = manifest['families']
    fam_names = sorted(fams.keys())
    x2_heavy = {k for k in fam_names if fams[k].get('x2_heavy', False)}

    with np.load(store_dir / 'val' / 'feeds.npz') as f:
        va_fid, va_uid, va_ts, va_coff, va_hoff = f['feed_id'], f['user_id'], f['ts'], f['c_off'], f['h_off']
    with np.load(store_dir / 'val' / 'cand.npz') as c:
        va_item, va_tgt, va_f = c['item'], c['tgt'].astype(np.float64), c['f'].astype(np.float32)
    va_M = np.diff(va_coff).astype(np.int64)
    va_H = np.diff(va_hoff).astype(np.int64)
    va_code = np.repeat(np.arange(len(va_fid), dtype=np.int64), va_M)
    va_key = pl.DataFrame({'feed_id': np.repeat(va_fid, va_M), 'item_id': va_item}).with_row_index('_r')
    va_scored = scored_feed_mask(va_fid, va_uid, va_ts)

    with np.load(store_dir / 'test' / 'feeds.npz') as f:
        te_fid, te_uid, te_ts, te_coff, te_hoff = f['feed_id'], f['user_id'], f['ts'], f['c_off'], f['h_off']
    with np.load(store_dir / 'test' / 'cand.npz') as c:
        te_item, te_f = c['item'], c['f'].astype(np.float32)
    te_M = np.diff(te_coff).astype(np.int64)
    te_H = np.diff(te_hoff).astype(np.int64)
    te_code = np.repeat(np.arange(len(te_fid), dtype=np.int64), te_M)
    te_key = pl.DataFrame({'feed_id': np.repeat(te_fid, te_M), 'item_id': te_item}).with_row_index('_r')

    z_k4 = np.stack([_read_aligned_z(fams[k]['val_k4'], va_key, va_code) for k in fam_names], axis=1)
    z_k7 = np.stack([_read_aligned_z(fams[k]['val_k7'], va_key, va_code) for k in fam_names], axis=1)
    z_off = np.stack(
        [_read_aligned_z(fams[k].get('val_k7_x2off', fams[k]['val_k7']), va_key, va_code) for k in fam_names], axis=1
    )
    z_te = np.stack([_read_aligned_z(fams[k]['test'], te_key, te_code) for k in fam_names], axis=1)

    judge = optimize_family_weights_6half(
        fam_names,
        z_k4,
        z_k7,
        z_off,
        va_code,
        va_tgt,
        va_scored,
        va_uid,
        va_fid,
        x2_heavy_families=x2_heavy,
        shield_x2_scale=args.shield_x2_scale,
    )
    w_bal = np.array([judge['weights_balanced'][k] for k in fam_names], dtype=np.float64)
    w_sh = np.array([judge['weights_private_shield'][k] for k in fam_names], dtype=np.float64)
    lam = float(judge['opinion_pool']['selected_lam'])
    tau = float(judge['opinion_pool']['selected_tau'])

    test_bal = combine_family_scores(z_te, w_bal, te_code, lam=lam, tau=tau)
    test_sh = combine_family_scores(z_te, w_sh, te_code, lam=1.0, tau=1.0)
    val_bal = combine_family_scores(z_k7, w_bal, va_code, lam=lam, tau=tau)

    booster_rep = {}
    if args.enable_val_oof_cal:

        def _dense8(z_mat, f_mat, M_arr, H_arr, uid_arr, code):
            spread = z_mat.std(axis=1) if z_mat.shape[1] > 1 else np.zeros(len(code))
            return np.stack(
                [
                    np.log1p(M_arr[code]),
                    np.log1p(H_arr[code]),
                    (uid_arr[code] == 0).astype(np.float32),
                    f_mat[:, 0],
                    f_mat[:, 1],
                    f_mat[:, 3],
                    f_mat[:, 4],
                    spread,
                ],
                axis=1,
            ).astype(np.float32)

        Xv = _dense8(z_k7, va_f, va_M, va_H, va_uid, va_code)
        Xt = _dense8(z_te, te_f, te_M, te_H, te_uid, te_code)
        _, test_bal, cal_rep = fit_val_oof_residual_calibrator(
            Xv,
            val_bal,
            va_tgt,
            va_fid,
            va_uid,
            va_coff,
            va_scored,
            Xt,
            test_bal,
        )
        booster_rep['val_oof_cal'] = cal_rep

    if args.enable_anon_leak and (store_dir / 'test' / 'hitem.npy').exists():
        te_hitem = np.load(store_dir / 'test' / 'hitem.npy').astype(np.int64)
        test_bal, leak_rep = apply_anon_history_overlap(
            te_fid,
            te_uid,
            te_ts,
            te_coff,
            te_item,
            te_hoff,
            te_hitem,
            test_bal,
        )
        test_sh, _ = apply_anon_history_overlap(
            te_fid,
            te_uid,
            te_ts,
            te_coff,
            te_item,
            te_hoff,
            te_hitem,
            test_sh,
        )
        booster_rep['anon_history_overlap'] = leak_rep

    sample_raw = pl.read_parquet(args.sample_submission)
    fid_dtype = sample_raw['feed_id'].dtype
    iid_dtype = sample_raw['item_id'].dtype
    sample = sample_raw.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64))
    te_fids_row = np.repeat(te_fid, te_M)

    def _export_and_verify(raw_sc: np.ndarray, sec_sc: np.ndarray, fname: str) -> dict:
        df_raw = pl.DataFrame({'feed_id': te_fids_row, 'item_id': te_item, 'p': raw_sc, 'sec': sec_sc})
        aligned = sample.with_row_index('_r').join(df_raw, on=['feed_id', 'item_id'], how='left').sort('_r')
        if aligned['p'].null_count() > 0:
            raise ValueError(f'{fname}: missing rows after joining with sample_submission')
        clean = break_ties_fp32(
            aligned['feed_id'].to_numpy(),
            aligned['item_id'].to_numpy(),
            aligned['p'].to_numpy(),
            secondary_score=aligned['sec'].to_numpy(),
        )
        sub = pl.DataFrame(
            {
                'feed_id': aligned['feed_id'].cast(fid_dtype),
                'item_id': aligned['item_id'].cast(iid_dtype),
                'score': clean,
            }
        )
        vstats = verify_submission_frame(sub, sample=sample)
        p = out_dir / fname
        sub.write_parquet(p, compression='zstd')
        vstats['path'] = str(p)
        return vstats

    sub1 = _export_and_verify(test_bal, test_sh, 'final1_balanced_leader.parquet')
    sub2 = _export_and_verify(test_sh, test_bal, 'final2_private_shield.parquet')

    report = {
        'judge': judge,
        'boosters': booster_rep,
        'final1_balanced': sub1,
        'final2_private_shield': sub2,
    }
    (out_dir / 'final_assembly_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == '__main__':
    build_final_submissions()
