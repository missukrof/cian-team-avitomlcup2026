from __future__ import annotations

import numpy as np
import polars as pl


def ndcg_pessimistic_per_feed(
    feed_code: np.ndarray,
    target: np.ndarray,
    score: np.ndarray,
    cast_fp32: bool = True,
) -> np.ndarray:
    code = np.asarray(feed_code, dtype=np.int64)
    tgt = np.asarray(target, dtype=np.float64)
    sc = np.asarray(score, dtype=np.float32 if cast_fp32 else np.float64)
    if len(code) == 0:
        return np.zeros(0, dtype=np.float64)
    if not np.isfinite(sc).all():
        raise ValueError('Non-finite score encountered in ndcg_pessimistic_per_feed')
    n = int(code.max()) + 1
    counts = np.bincount(code, minlength=n)
    starts = np.r_[0, np.cumsum(counts)[:-1]]

    order = np.lexsort((tgt, -sc.astype(np.float64), code))
    ranks = np.arange(len(code), dtype=np.int64) - starts[code[order]]
    dcg = np.bincount(code[order], weights=tgt[order] / np.log2(ranks + 2.0), minlength=n)

    ideal_order = np.lexsort((-tgt, code))
    ideal_ranks = np.arange(len(code), dtype=np.int64) - starts[code[ideal_order]]
    idcg = np.bincount(code[ideal_order], weights=tgt[ideal_order] / np.log2(ideal_ranks + 2.0), minlength=n)

    return np.where(idcg > 0.0, dcg / np.where(idcg > 0.0, idcg, 1.0), 1.0)


def zfeed(feed_code: np.ndarray, score: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Within-feed z-score normalization in float64 (zero-variance feeds -> 0.0)."""
    code = np.asarray(feed_code, dtype=np.int64)
    s = np.asarray(score, dtype=np.float64)
    if len(code) == 0:
        return np.zeros(0, dtype=np.float64)
    n = int(code.max()) + 1
    cnt = np.bincount(code, minlength=n).astype(np.float64)
    cnt_safe = np.maximum(cnt, 1.0)
    mu = np.bincount(code, weights=s, minlength=n) / cnt_safe
    var = np.bincount(code, weights=(s - mu[code]) ** 2, minlength=n) / cnt_safe
    sd = np.sqrt(np.maximum(var, 0.0))
    return np.where(sd[code] > eps, (s - mu[code]) / np.where(sd[code] > eps, sd[code], 1.0), 0.0)


def break_ties_fp32(
    feed_id: np.ndarray,
    item_id: np.ndarray,
    primary_score: np.ndarray,
    secondary_score: np.ndarray | None = None,
) -> np.ndarray:
    fid = np.asarray(feed_id, dtype=np.int64)
    iid = np.asarray(item_id, dtype=np.int64)
    p = np.asarray(primary_score, dtype=np.float64)
    if not np.isfinite(p).all():
        raise ValueError('primary_score contains NaN or Inf')
    n = len(fid)
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    sec = np.zeros(n, dtype=np.float64) if secondary_score is None else np.asarray(secondary_score, dtype=np.float64)
    if not np.isfinite(sec).all():
        sec = np.where(np.isfinite(sec), sec, 0.0)

    order = np.lexsort((iid, -sec, -p, fid))
    s_sorted = p[order].astype(np.float32)
    f_sorted = fid[order]

    neg_inf = np.float32(-np.inf)
    for i in range(1, n):
        if f_sorted[i] == f_sorted[i - 1] and s_sorted[i] >= s_sorted[i - 1]:
            s_sorted[i] = np.nextafter(s_sorted[i - 1], neg_inf)

    out = np.empty(n, dtype=np.float32)
    out[order] = s_sorted
    if not np.isfinite(out).all():
        raise ValueError('Tie-breaking produced non-finite float32 scores')
    return out


def count_within_feed_fp32_ties(feed_id: np.ndarray, score: np.ndarray) -> int:
    """Return total number of tied rows inside feeds after float32 cast."""
    fid = np.asarray(feed_id, dtype=np.int64)
    s32 = np.asarray(score, dtype=np.float32)
    if len(fid) <= 1:
        return 0
    order = np.lexsort((s32, fid))
    same_f = fid[order[1:]] == fid[order[:-1]]
    same_s = s32[order[1:]] == s32[order[:-1]]
    return int((same_f & same_s).sum())


def feed_spearman(feed_code: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Mean within-feed Spearman rank correlation between score vectors a and b."""
    df = pl.DataFrame(
        {'c': np.asarray(feed_code, np.int64), 'a': np.asarray(a, np.float64), 'b': np.asarray(b, np.float64)}
    )
    df = df.with_columns(pl.col('a').rank().over('c'), pl.col('b').rank().over('c'))
    corr = df.group_by('c').agg(pl.corr('a', 'b').alias('r')).drop_nulls()['r']
    return float(corr.mean()) if len(corr) else 0.0


def verify_submission_frame(
    sub: pl.DataFrame,
    sample: pl.DataFrame | None = None,
    score_col: str = 'score',
) -> dict:
    req = ['feed_id', 'item_id', score_col]
    for c in req:
        if c not in sub.columns:
            raise ValueError(f'Submission missing required column: {c}')
    s = sub[score_col].to_numpy()
    if s.dtype != np.float32:
        raise ValueError(f'Submission score dtype must be float32, got {s.dtype}')
    if not np.isfinite(s).all():
        raise ValueError('Submission contains NaN/Inf scores')

    fid = sub['feed_id'].to_numpy().astype(np.int64)
    iid = sub['item_id'].to_numpy().astype(np.int64)
    n_ties = count_within_feed_fp32_ties(fid, s)
    if n_ties > 0:
        raise ValueError(f'Submission has {n_ties} within-feed float32 ties (pessimistic metric penalty!)')

    if sample is not None:
        if sub.height != sample.height:
            raise ValueError(f'Row count mismatch: sub={sub.height} vs sample={sample.height}')
        sf = sample['feed_id'].to_numpy().astype(np.int64)
        si = sample['item_id'].to_numpy().astype(np.int64)
        if not (np.array_equal(fid, sf) and np.array_equal(iid, si)):
            raise ValueError('Submission (feed_id, item_id) keys or row order do not match sample_submission')

    return {
        'rows': int(sub.height),
        'feeds': int(len(np.unique(fid))),
        'dtype': str(s.dtype),
        'ties': n_ties,
        'min': float(s.min()),
        'max': float(s.max()),
        'mean': float(s.mean()),
        'std': float(s.std()),
        'sample_exact_match': sample is not None,
    }
