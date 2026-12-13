from __future__ import annotations

import os
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(os.environ.get('WORK_ROOT', '.'))
sys.path.insert(0, str(ROOT))

from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import break_ties_fp32, ndcg_pessimistic_per_feed, zfeed
from recipes_0400.v2_0406.build_final6_trust_region import R6, STORE, _make_segments
from recipes_0400.v3_0410.build_final7_record import _load_split_v7


def _combine_train_only(d: dict[str, np.ndarray], code: np.ndarray, seg_row: np.ndarray) -> np.ndarray:
    """Strictly label-free heterogeneous teacher over all orthogonal train-only families."""

    s = (
        0.82 * zfeed(code, d['final4'])
        + 0.07 * zfeed(code, d['xdec_v2_s83'])
        + 0.05 * zfeed(code, d['joint_v2_s82'])
        + 0.06 * zfeed(code, d['ln_all6'])
    )

    cold = seg_row == 3
    if cold.any():
        s[cold] = zfeed(code, d['final4'])[cold]
    return zfeed(code, s)


def main():
    out_dir = R6 / 'teachers/T_clean_v3'
    out_dir.mkdir(parents=True, exist_ok=True)

    with np.load(STORE / 'val/feeds.npz') as f:
        va_fid, va_uid, va_ts, va_coff, va_hoff = f['feed_id'], f['user_id'], f['ts'], f['c_off'], f['h_off']
    with np.load(STORE / 'val/cand.npz') as c:
        va_item, va_tgt = c['item'], c['tgt'].astype(np.float64)
    va_M = np.diff(va_coff).astype(np.int64)
    va_H = np.diff(va_hoff).astype(np.int64)
    va_code = np.repeat(np.arange(len(va_fid), dtype=np.int64), va_M)
    va_M_row = np.repeat(va_M, va_M)
    va_seg_row = np.repeat(_make_segments(va_M, va_H, va_uid), va_M)
    va_sc = scored_feed_mask(va_fid, va_uid, va_ts)
    va_fids = np.repeat(va_fid, va_M)
    va_key = pl.DataFrame({'feed_id': va_fids, 'item_id': va_item}).with_row_index('_r')

    metrics = {}
    for suf in ('val', 'val_k4', 'val_k7'):
        d = _load_split_v7(va_key, va_code, va_M_row, va_seg_row, suf)
        sc = _combine_train_only(d, va_code, va_seg_row)
        clean = break_ties_fp32(va_fids, va_item, sc)
        pl.DataFrame({'feed_id': va_fids, 'item_id': va_item, 'score': clean}).write_parquet(
            out_dir / f'T_clean_v3_{suf}.parquet'
        )
        nd = float(ndcg_pessimistic_per_feed(va_code, va_tgt, clean)[va_sc].mean())
        nd_f4 = float(ndcg_pessimistic_per_feed(va_code, va_tgt, d['final4'])[va_sc].mean())
        metrics[suf] = {'teacher': round(nd, 6), 'final4': round(nd_f4, 6), 'delta_vs_f4': round(nd - nd_f4, 6)}

    with np.load(STORE / 'test/feeds.npz') as f:
        te_fid, te_uid, te_coff, te_hoff = f['feed_id'], f['user_id'], f['c_off'], f['h_off']
    with np.load(STORE / 'test/cand.npz') as c:
        te_item = c['item']
    te_M = np.diff(te_coff).astype(np.int64)
    te_H = np.diff(te_hoff).astype(np.int64)
    te_code = np.repeat(np.arange(len(te_fid), dtype=np.int64), te_M)
    te_M_row = np.repeat(te_M, te_M)
    te_seg_row = np.repeat(_make_segments(te_M, te_H, te_uid), te_M)
    te_fids = np.repeat(te_fid, te_M)
    te_key = pl.DataFrame({'feed_id': te_fids, 'item_id': te_item}).with_row_index('_r')
    td = _load_split_v7(te_key, te_code, te_M_row, te_seg_row, 'test')
    sc_te = _combine_train_only(td, te_code, te_seg_row)
    clean_te = break_ties_fp32(te_fids, te_item, sc_te)
    pl.DataFrame({'feed_id': te_fids, 'item_id': te_item, 'score': clean_te}).write_parquet(
        out_dir / 'T_clean_v3_test.parquet'
    )

    (out_dir / 'meta.json').write_text(json.dumps({'metrics': metrics}, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
