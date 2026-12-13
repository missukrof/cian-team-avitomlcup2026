from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(os.environ.get('WORK_ROOT', '.'))
sys.path.insert(0, str(ROOT))

from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import ndcg_pessimistic_per_feed, zfeed
from recipes_0400.v2_0406.build_final6_trust_region import (
    R6,
    STORE,
    SUB_DIR,
    _load_split,
    _make_segments,
)
from recipes_0400.v3_0410.forensic_041_deep_audit import _reproduce_real_final6


def main():
    t0 = time.time()
    out_path = R6 / 'd15_final6_bundle.npz'

    with np.load(STORE / 'val/feeds.npz') as f:
        va_fid, va_uid, va_ts, va_coff, va_hoff = f['feed_id'], f['user_id'], f['ts'], f['c_off'], f['h_off']
    with np.load(STORE / 'val/cand.npz') as c:
        va_iid, va_tgt = c['item'], c['tgt'].astype(np.float64)
    va_M = np.diff(va_coff).astype(np.int64)
    va_H = np.diff(va_hoff).astype(np.int64)
    va_code = np.repeat(np.arange(len(va_fid), dtype=np.int64), va_M)
    va_M_row = np.repeat(va_M, va_M)
    va_H_row = np.repeat(va_H, va_M)
    va_u0_row = np.repeat((va_uid == 0).astype(np.float32), va_M)
    va_seg_f = _make_segments(va_M, va_H, va_uid)
    va_seg_row = np.repeat(va_seg_f, va_M)
    va_sc = scored_feed_mask(va_fid, va_uid, va_ts)
    va_key = pl.DataFrame({'feed_id': np.repeat(va_fid, va_M), 'item_id': va_iid}).with_row_index('_r')

    reg_map = {'fresh': 'val', 'pub_k4': 'val_k4', 'priv_k7': 'val_k7', 'x2off_k7': 'val_k7_x2off'}
    V = {r: _load_split(va_key, va_code, va_M_row, va_seg_row, s) for r, s in reg_map.items()}

    print('[export] Reproducing exact REAL final6 on val (4 regimes)...', flush=True)
    f6_val = _reproduce_real_final6(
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
    for r in reg_map:
        m = ndcg_pessimistic_per_feed(va_code, va_tgt, f6_val[r])[va_sc].mean()
        print(f'  REAL final6 val_scored [{r}]: {m:.6f}', flush=True)

    with np.load(STORE / 'test/feeds.npz') as f:
        te_fid, te_uid, te_ts, te_coff, te_hoff = f['feed_id'], f['user_id'], f['ts'], f['c_off'], f['h_off']
    with np.load(STORE / 'test/cand.npz') as c:
        te_iid = c['item']
    te_M = np.diff(te_coff).astype(np.int64)
    te_H = np.diff(te_hoff).astype(np.int64)
    te_code = np.repeat(np.arange(len(te_fid), dtype=np.int64), te_M)
    te_M_row = np.repeat(te_M, te_M)
    te_seg_f = _make_segments(te_M, te_H, te_uid)
    te_seg_row = np.repeat(te_seg_f, te_M)
    te_key = pl.DataFrame({'feed_id': np.repeat(te_fid, te_M), 'item_id': te_iid}).with_row_index('_r')
    T = _load_split(te_key, te_code, te_M_row, te_seg_row, 'test')

    f6_test_df = pl.read_parquet(SUB_DIR / 'final6_v2_record_verified.parquet')
    f6_test_s = te_key.join(f6_test_df, on=['feed_id', 'item_id'], how='left')['score'].to_numpy().astype(np.float32)
    assert np.isfinite(f6_test_s).all(), 'NaN in final6_test join!'

    payload = {
        'va_fid': va_fid.astype(np.int32),
        'va_uid': va_uid.astype(np.int32),
        'va_ts': va_ts.astype(np.int32),
        'va_coff': va_coff.astype(np.int64),
        'va_M': va_M.astype(np.int32),
        'va_H': va_H.astype(np.int32),
        'va_sc': va_sc.astype(np.bool_),
        'va_iid': va_iid.astype(np.int32),
        'va_tgt': va_tgt.astype(np.int8),
        'te_fid': te_fid.astype(np.int32),
        'te_uid': te_uid.astype(np.int32),
        'te_ts': te_ts.astype(np.int32),
        'te_coff': te_coff.astype(np.int64),
        'te_M': te_M.astype(np.int32),
        'te_iid': te_iid.astype(np.int32),
        'f6_test': f6_test_s,
    }
    for r in reg_map:
        payload[f'f6_{r}'] = f6_val[r].astype(np.float32)
        for comp in ('final4', 'base96', 'e5_ns', 'fm', 'f5t2'):
            if comp in V[r]:
                payload[f'{comp}_{r}'] = V[r][comp].astype(np.float32)
    for comp in ('final4', 'base96', 'e5_ns', 'fm', 'f5t2'):
        if comp in T:
            payload[f'{comp}_test'] = T[comp].astype(np.float32)

    np.savez_compressed(out_path, **payload)
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f'[export] Saved {out_path} ({sz_mb:.1f} MB) keys={len(payload)} in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
