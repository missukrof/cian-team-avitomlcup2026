from __future__ import annotations

import os
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(os.environ.get('WORK_ROOT', '.'))
sys.path.insert(0, str(ROOT))

from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import break_ties_fp32, verify_submission_frame, zfeed
from recipes_0400.v2_0406.build_final6_trust_region import R6, STORE, SUB_DIR, _audit_6h, _load_split, _make_segments
from recipes_0400.v3_0410.forensic_041_deep_audit import _reproduce_real_final6


def main():
    t0 = time.time()
    ease_dir = R6 / 'run_ease_v2/out'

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

    ev = pl.read_parquet(ease_dir / 'ease_v2_delta_val.parquet').with_columns(
        [
            pl.col('feed_id').cast(va_key.schema['feed_id']),
            pl.col('item_id').cast(va_key.schema['item_id']),
        ]
    )
    ease_va = np.nan_to_num(
        va_key.join(ev, on=['feed_id', 'item_id'], how='left')['ease_v2_delta'].to_numpy().astype(np.float64), nan=0.0
    )

    cand = {r: 1.5 * f6_z[r] + ease_va for r in reg_map}
    rep6 = _audit_6h(
        'final8_ease_v2_vs_final6', cand, real_f6, va_code, va_tgt, va_sc, va_uid, va_fid, va_ts, va_seg_f, va_coff
    )
    rg6 = rep6['regimes']
    print('=== final8_ease_v2 vs REAL final6 (0.39924181 LB) ===', flush=True)
    for r in ('fresh', 'pub_k4', 'priv_k7', 'x2off_k7'):
        m = rg6[r]
        print(
            f'  {r:10s}: delta={m["delta"]:+.6f} halves={m["halves_won"]}/6 t={m["t_stat"]:.2f} flip={m["top1_flip_rate"]:.4f}',
            flush=True,
        )
    print(f'  J_delta_vs_f6 = {rep6["J_delta"]:+.6f} | pass_6_6 = {rep6["pass_6_6"]}', flush=True)

    with np.load(STORE / 'test/feeds.npz') as f:
        te_fid, te_coff = f['feed_id'], f['c_off']
    with np.load(STORE / 'test/cand.npz') as c:
        te_item = c['item']
    te_M = np.diff(te_coff).astype(np.int64)
    te_code = np.repeat(np.arange(len(te_fid), dtype=np.int64), te_M)
    te_fids = np.repeat(te_fid, te_M)
    te_key = pl.DataFrame({'feed_id': te_fids, 'item_id': te_item})

    f6_test_df = pl.read_parquet(SUB_DIR / 'final6_v2_record_verified.parquet')
    f6_te = te_key.join(f6_test_df, on=['feed_id', 'item_id'], how='left')['score'].to_numpy().astype(np.float64)
    assert np.isfinite(f6_te).all(), 'NaN in final6 test!'
    et = pl.read_parquet(ease_dir / 'ease_v2_delta_test.parquet').with_columns(
        [
            pl.col('feed_id').cast(te_key.schema['feed_id']),
            pl.col('item_id').cast(te_key.schema['item_id']),
        ]
    )
    ease_te = np.nan_to_num(
        te_key.join(et, on=['feed_id', 'item_id'], how='left')['ease_v2_delta'].to_numpy().astype(np.float64), nan=0.0
    )

    final_te = 1.5 * zfeed(te_code, f6_te) + ease_te

    flips = 0
    for i in range(len(te_fid)):
        a, b = int(te_coff[i]), int(te_coff[i + 1])
        if np.argmax(final_te[a:b]) != np.argmax(f6_te[a:b]):
            flips += 1
    flip_test = flips / float(len(te_fid))

    sample = pl.read_parquet(R6 / 'sample_submission.parquet').select('feed_id', 'item_id')
    clean_te = break_ties_fp32(te_fids, te_item, final_te)
    sub = sample.join(
        pl.DataFrame({'feed_id': te_fids, 'item_id': te_item, 'score': clean_te}), on=['feed_id', 'item_id'], how='left'
    )
    out_p = SUB_DIR / 'final8_ease_v2_verified.parquet'
    sub.write_parquet(out_p)
    ver = verify_submission_frame(sub, sample)
    (SUB_DIR / 'final8_ease_v2_verified_audit.json').write_text(
        json.dumps(
            {
                'base_record': 'final6_v2_record_verified.parquet (0.39924181 LB)',
                'gate_vs_final6': rep6,
                'flip_test_vs_final6': round(flip_test, 5),
                'verify': ver,
                'elapsed_sec': round(time.time() - t0, 1),
            },
            indent=2,
        )
    )
    print(f'[SAVED] {out_p} | flip_test={flip_test * 100:.2f}% | verify={ver}', flush=True)


if __name__ == '__main__':
    main()
