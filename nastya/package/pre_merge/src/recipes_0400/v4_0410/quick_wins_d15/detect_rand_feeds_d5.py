from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import polars as pl


def _ordinal_ranks(x: np.ndarray) -> np.ndarray:
    ord_idx = np.argsort(x)
    rk = np.empty(len(x), dtype=np.float64)
    rk[ord_idx] = np.arange(len(x), dtype=np.float64)
    return rk


def order_proxy_rank_corr(f1: np.ndarray, f3: np.ndarray, f5: np.ndarray) -> float:
    """Rank correlation between feed display index and composite f1/f3/f5 rank proxy."""
    m = len(f1)
    if m < 5:
        return -1.0

    span = float(m - 1)
    proxy = np.zeros(m, dtype=np.float64)
    for arr in (f1, f3, f5):
        v = np.nan_to_num(arr.astype(np.float64), nan=0.0)
        if np.std(v) > 1e-9:
            proxy += _ordinal_ranks(v) / span
    if np.std(proxy) < 1e-9:
        return 0.0

    rp = _ordinal_ranks(proxy)
    diff = np.arange(m, dtype=np.float64) - rp
    return float(1.0 - (6.0 * np.dot(diff, diff)) / (float(m) * (float(m) * float(m) - 1.0)))


def estimate_shuffle_score(
    f1: np.ndarray, f3: np.ndarray, f5: np.ndarray, pos: np.ndarray | None = None
) -> tuple[float, float, float]:
    """Return (rank_corr, pos_gap_ratio, shuffle_score) estimating whether feed order is randomized."""
    m = len(f1)
    corr = order_proxy_rank_corr(f1, f3, f5)
    gap_ratio = 0.0
    if pos is not None and len(pos) == m and m >= 2:
        p = np.asarray(pos, dtype=np.int64)
        span = int(p.max() - p.min() + 1)
        if span > m:
            gap_ratio = float(span - m) / float(span)

    shuffle_score = float(-abs(corr) + 0.35 * corr + 0.5 * gap_ratio)
    return corr, gap_ratio, shuffle_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='Competition root (contains train/impressions/)')
    ap.add_argument('--out', required=True, help='Output parquet path')
    ap.add_argument('--long-quantile', type=float, default=0.867, help='Quantile threshold for long feeds (M>=50)')
    ap.add_argument('--short-cap', type=int, default=105_000, help='Top-K cap for short feeds (10<=M<50)')
    args = ap.parse_args()

    t0 = time.time()
    tr_files = sorted(glob.glob(f'{args.data}/train/impressions/*.parquet'))
    print(f'[D5] Scanning {len(tr_files)} train files for randomized-feed detector...', flush=True)

    s0 = pl.read_parquet(tr_files[0], n_rows=1).columns
    has_pos = 'pos' in s0
    cols = ['feed_id', 'timestamp', 'f1', 'f3', 'f5'] + (['pos'] if has_pos else [])

    all_fid, all_ts, all_M, all_sp, all_hole, all_rscore = [], [], [], [], [], []
    for fi, fpath in enumerate(tr_files):
        df = pl.read_parquet(fpath, columns=cols)
        for row in df.iter_rows():
            fid, ts, f1, f3, f5 = int(row[0]), int(row[1]), row[2], row[3], row[4]
            pos = row[5] if has_pos else None
            m = len(f1) if f1 is not None else 0
            if m < 5:
                sp, hf, rs = -1.0, 0.0, -1.35
            else:
                sp, hf, rs = estimate_shuffle_score(
                    np.asarray(f1, dtype=np.float32),
                    np.asarray(f3, dtype=np.float32),
                    np.asarray(f5, dtype=np.float32),
                    np.asarray(pos) if pos is not None else None,
                )
            all_fid.append(fid)
            all_ts.append(ts)
            all_M.append(m)
            all_sp.append(sp)
            all_hole.append(hf)
            all_rscore.append(rs)
        if (fi + 1) % 32 == 0 or (fi + 1) == len(tr_files):
            print(
                f'  [D5] {fi + 1}/{len(tr_files)} files, feeds={len(all_fid):,} [{time.time() - t0:.1f}s]', flush=True
            )

    fid_a = np.asarray(all_fid, dtype=np.int32)
    ts_a = np.asarray(all_ts, dtype=np.int32)
    M_a = np.asarray(all_M, dtype=np.int32)
    sp_a = np.asarray(all_sp, dtype=np.float32)
    hf_a = np.asarray(all_hole, dtype=np.float32)
    rs_a = np.asarray(all_rscore, dtype=np.float32)

    is_rand = np.zeros(len(fid_a), dtype=np.int8)
    long_m = M_a >= 50
    short_m = (M_a >= 10) & (M_a < 50)

    thr_long = float(np.quantile(rs_a[long_m], args.long_quantile)) if long_m.any() else 0.0
    is_rand[long_m & (rs_a >= thr_long)] = 1

    if short_m.any():
        short_idx = np.flatnonzero(short_m)
        k_short = min(args.short_cap, len(short_idx))
        order_s = np.argsort(-rs_a[short_idx], kind='mergesort')[:k_short]
        top_s = short_idx[order_s]
        is_rand[top_s] = 1
        thr_short = float(rs_a[top_s].min())
    else:
        thr_short = 0.0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            'feed_id': fid_a,
            'timestamp': ts_a,
            'M': M_a,
            'order_proxy_rank_corr': sp_a,
            'pos_gap_ratio': hf_a,
            'shuffle_score': rs_a,
            'is_shuffled_feed': is_rand,
        }
    ).write_parquet(out_path)

    summary = {
        'total_feeds': int(len(fid_a)),
        'long_feeds_m50': int(long_m.sum()),
        'long_rand_selected': int((long_m & (is_rand == 1)).sum()),
        'short_rand_selected': int((short_m & (is_rand == 1)).sum()),
        'total_rand_selected': int((is_rand == 1).sum()),
        'thr_long': thr_long,
        'thr_short': thr_short,
        'mean_sp_rand': float(sp_a[is_rand == 1].mean()),
        'mean_sp_prod': float(sp_a[is_rand == 0].mean()),
        'elapsed_sec': round(time.time() - t0, 1),
    }
    out_path.with_suffix('.json').write_text(json.dumps(summary, indent=2))
    print(f'[D5] DONE: {json.dumps(summary)}', flush=True)


if __name__ == '__main__':
    main()
