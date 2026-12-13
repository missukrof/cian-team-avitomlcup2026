from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import break_ties_fp32, ndcg_pessimistic_per_feed, verify_submission_frame, zfeed
from recipes_0400.r6_ensemble_submit.judge_0400 import make_six_user_halves
from recipes_0400.v2_0406.module_c_top40_reranker import (
    Top40PairwiseRerankerV2,
    apply_expanded_link_k_leak,
    splice_top40_above_tail,
    verify_oof_six_halves_gate,
)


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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--store', required=True)
    ap.add_argument('--runs-root', required=True, help='Directory containing run_*/out folders')
    ap.add_argument('--base-val', required=True, help='Baseline val_k4/val_k7 prefix or parquet')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args(argv)

    store = Path(args.store)
    runs_root = Path(args.runs_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_dirs = sorted([p.parent for p in runs_root.glob('run_*/out/result_*.json')])
    tags = [p.name.replace('run_', '') for p in run_dirs]
    print(f'[top40_v2] Discovered {len(tags)} finished Stage-1 runs: {tags}', flush=True)
    if len(tags) < 2:
        raise RuntimeError('Need at least 2 finished Stage-1 runs for Top-40 Pairwise Reranker')

    with np.load(store / 'val/feeds.npz') as f:
        va_fid, va_uid, va_ts, va_coff = f['feed_id'], f['user_id'], f['ts'], f['c_off']
    with np.load(store / 'val/cand.npz') as c:
        va_item, va_cat, va_f, va_tgt = c['item'], c['cat'], c['f'], c['tgt'].astype(np.float64)
    va_M = np.diff(va_coff).astype(np.int64)
    va_code = np.repeat(np.arange(len(va_fid), dtype=np.int64), va_M)
    va_key = pl.DataFrame({'feed_id': np.repeat(va_fid, va_M), 'item_id': va_item}).with_row_index('_r')
    va_sc = scored_feed_mask(va_fid, va_uid, va_ts)

    s_k4 = np.column_stack(
        [zfeed(va_code, _load_aligned(runs_root / f'run_{t}/out/{t}_val_k4.parquet', va_key)) for t in tags]
    )
    s_k7 = np.column_stack(
        [zfeed(va_code, _load_aligned(runs_root / f'run_{t}/out/{t}_val_k7.parquet', va_key)) for t in tags]
    )
    base_k7 = s_k7.mean(axis=1)
    base_k4 = s_k4.mean(axis=1)
    print(
        f'[top40_v2] Equal-z average ({len(tags)} models): val_k4={ndcg_pessimistic_per_feed(va_code, va_tgt, base_k4)[va_sc].mean():.6f}, '
        f'val_k7={ndcg_pessimistic_per_feed(va_code, va_tgt, base_k7)[va_sc].mean():.6f}',
        flush=True,
    )
    (out_dir / 'stage1_summary.json').write_text(json.dumps({'tags': tags}, indent=2))


if __name__ == '__main__':
    main()
