import sys
from pathlib import Path
import numpy as np
import polars as pl

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)


def match_score_quantiles(fid, rank, donor):
    """Map donor within-feed score distribution onto candidate order given by rank."""
    fid_a = np.asarray(fid)
    rk_a = np.asarray(rank)
    dn_a = np.asarray(donor)
    out = np.empty_like(dn_a)
    grp_ord = np.argsort(fid_a, kind='mergesort')
    fid_s = fid_a[grp_ord]
    _, starts, counts = np.unique(fid_s, return_index=True, return_counts=True)
    for st, cnt in zip(starts, counts):
        idx = grp_ord[st : st + cnt]
        r_ord = np.argsort(rk_a[idx], kind='mergesort')
        d_sorted = np.sort(dn_a[idx])[::-1]
        out[idx[r_ord]] = d_sorted
    return out


for suf in ('val', 'val_k4', 'val_k7', 'test'):
    d = pl.read_parquet(SRC / f'b96parts_{suf}.parquet')
    fid = d['feed_id'].to_numpy()
    rank = d['rank89'].to_numpy().astype(np.int64)
    assert d.select(pl.struct('feed_id', 'rank89').n_unique()).item() == d.height, (
        'rank89 is not a permutation within the feed'
    )
    zform, mean, s = (d[c].to_numpy().astype(np.float64) for c in ('zform', 'mean', 's'))
    ctl = (0.25 * match_score_quantiles(fid, rank, zform) + 0.75 * mean).astype(np.float32)
    assert np.array_equal(ctl, s.astype(np.float32)) or np.abs(ctl - s).max() < 1e-5, (
        'control does not reproduce base96'
    )
    for tag, col in (('p1', 'mean'), ('p2', 'zm6')):
        t = match_score_quantiles(fid, rank, d[col].to_numpy().astype(np.float64))
        new = 0.25 * t + 0.75 * mean
        d.select('feed_id', 'item_id').with_columns(pl.Series('score', new.astype(np.float32))).write_parquet(
            OUT / f't96{tag}_{suf}.parquet'
        )
    print(
        f'{suf}: control max |diff| {np.abs(ctl - s).max():.2e}; corr(zform, mean) {np.corrcoef(zform, mean)[0, 1]:.3f}, '
        f'corr(zform, zm6) {np.corrcoef(zform, d["zm6"].to_numpy())[0, 1]:.3f}',
        flush=True,
    )
