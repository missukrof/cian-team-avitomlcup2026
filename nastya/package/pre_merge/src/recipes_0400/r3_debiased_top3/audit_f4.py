from __future__ import annotations

import numpy as np

from recipes_0400.common.metrics import ndcg_pessimistic_per_feed


def f4_calibration_report(
    feed_code: np.ndarray,
    f4: np.ndarray,
    target: np.ndarray,
    score: np.ndarray,
    scored_mask: np.ndarray,
) -> dict:
    code = np.asarray(feed_code, dtype=np.int64)
    f4 = np.asarray(f4, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    sc = np.asarray(score, dtype=np.float64)
    keep_row = scored_mask[code]

    code, f4, tgt, sc = code[keep_row], f4[keep_row], tgt[keep_row], sc[keep_row]

    uniq_c, inv = np.unique(code, return_inverse=True)
    n_f = len(uniq_c)
    exp_p = np.zeros_like(sc)
    for fi in range(n_f):
        m = inv == fi
        s = sc[m]
        ex = np.exp(s - s.max())
        p = ex / ex.sum()
        exp_p[m] = p * tgt[m].sum()

    buckets = [
        ('fresh_lt1h', (0.0, 4.0 / 64.0 + 1e-4)),
        ('fresh_1_3h', (4.0 / 64.0 + 1e-4, 8.0 / 64.0 + 1e-4)),
        ('mid_3_24h', (8.0 / 64.0 + 1e-4, 24.0 / 64.0 + 1e-4)),
        ('old_gt24h', (24.0 / 64.0 + 1e-4, 1.01)),
    ]
    rep = {}
    for name, (lo, hi) in buckets:
        m = (f4 >= lo) & (f4 < hi)
        obs = float(tgt[m].sum())
        exp = float(exp_p[m].sum())
        rep[name] = {
            'rows': int(m.sum()),
            'obs_clicks': obs,
            'exp_clicks': round(exp, 3),
            'obs_over_exp': round(obs / max(exp, 1e-6), 4),
        }
    return rep


def paired_contrast(
    feed_code: np.ndarray,
    target: np.ndarray,
    score_treat: np.ndarray,
    score_ctrl: np.ndarray,
    scored_mask: np.ndarray,
) -> dict:
    """Compute exact paired NDCG contrast (treatment - control) with standard error."""
    nt = ndcg_pessimistic_per_feed(feed_code, target, score_treat)[scored_mask]
    nc = ndcg_pessimistic_per_feed(feed_code, target, score_ctrl)[scored_mask]
    diff = nt - nc
    mean_d = float(diff.mean())
    se_d = float(diff.std(ddof=1) / np.sqrt(max(len(diff), 1)))
    return {
        'ndcg_treat': round(float(nt.mean()), 6),
        'ndcg_ctrl': round(float(nc.mean()), 6),
        'delta': round(mean_d, 6),
        'se': round(se_d, 6),
        'z_stat': round(mean_d / max(se_d, 1e-9), 3),
    }
