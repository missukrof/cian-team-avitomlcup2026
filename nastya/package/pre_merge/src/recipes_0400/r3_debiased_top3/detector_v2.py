from __future__ import annotations

import numpy as np
import polars as pl


def compute_feed_order_features(
    c_off: np.ndarray,
    pos: np.ndarray,
    f_mat: np.ndarray,
    proxy_scores: list[np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    nf = len(c_off) - 1
    z_ord = np.zeros(nf, dtype=np.float32)
    hole_rate = np.zeros(nf, dtype=np.float32)
    f4_bias = np.zeros(nf, dtype=np.float32)
    M_arr = np.diff(c_off).astype(np.int64)
    if nf == 0 or len(pos) == 0:
        return {
            'z_ord': z_ord,
            'hole_rate': hole_rate,
            'f4_bias': f4_bias,
            'M': M_arr,
            'log_M': np.log1p(M_arr).astype(np.float32),
        }

    if proxy_scores and len(proxy_scores) > 0:
        proxy = np.mean([np.asarray(p, dtype=np.float64) for p in proxy_scores], axis=0)
    else:
        proxy = (
            1.0 * f_mat[:, 0].astype(np.float64)
            + 0.6 * f_mat[:, 2].astype(np.float64)
            + 0.8 * f_mat[:, 4].astype(np.float64)
            - 0.7 * f_mat[:, 3].astype(np.float64)
        )

    code = np.repeat(np.arange(nf, dtype=np.int32), M_arr)
    df = pl.DataFrame(
        {
            'c': code,
            'p': np.asarray(pos, dtype=np.float64),
            'pr': np.asarray(proxy, dtype=np.float64),
            'f4': np.asarray(f_mat[:, 3], dtype=np.float64),
        }
    )

    m_expr = pl.len().cast(pl.Int64)
    k_top = pl.max_horizontal(pl.lit(1), m_expr // 4)
    k_bot = pl.max_horizontal(pl.lit(1), m_expr // 2)
    rk_ord = pl.col('p').rank('ordinal').cast(pl.Int64) - 1
    agg = (
        df.lazy()
        .group_by('c', maintain_order=False)
        .agg(
            [
                m_expr.alias('m'),
                pl.corr(
                    pl.col('pr').rank('average'),
                    (-pl.col('p')).rank('average'),
                ).alias('r'),
                (pl.col('p').max() - pl.col('p').min() + 1.0).alias('span'),
                (
                    pl.col('f4').filter(rk_ord >= (m_expr - k_bot)).mean() - pl.col('f4').filter(rk_ord < k_top).mean()
                ).alias('f4_bias'),
            ]
        )
        .collect()
    )

    c_idx = agg['c'].to_numpy()
    m_v = agg['m'].to_numpy()
    ok = m_v >= 3
    if ok.any():
        c_ok = c_idx[ok]
        m_ok = m_v[ok].astype(np.float64)
        r_ok = agg['r'].to_numpy()[ok]
        r_clean = np.where(np.isfinite(r_ok), r_ok, 0.0)
        z_ord[c_ok] = (r_clean * np.sqrt(np.maximum(m_ok - 1.0, 1.0))).astype(np.float32)

        span_ok = np.maximum(agg['span'].to_numpy()[ok], 1.0)
        hole_rate[c_ok] = np.clip((span_ok - m_ok) / span_ok, 0.0, 1.0).astype(np.float32)

        fb_ok = agg['f4_bias'].to_numpy()[ok]
        f4_bias[c_ok] = np.where(np.isfinite(fb_ok), fb_ok, 0.0).astype(np.float32)

    return {
        'z_ord': z_ord,
        'hole_rate': hole_rate,
        'f4_bias': f4_bias,
        'M': M_arr,
        'log_M': np.log1p(M_arr).astype(np.float32),
    }


def estimate_p_rand(
    feats: dict[str, np.ndarray],
    existing_p: np.ndarray | None = None,
) -> np.ndarray:
    z = feats['z_ord']
    holes = feats['hole_rate']
    f4b = feats['f4_bias']
    M = feats['M']

    ord_logit = -1.1 * (z - 1.2) - 1.5 * f4b - 1.2 * holes
    p_det = 1.0 / (1.0 + np.exp(-np.clip(ord_logit, -20.0, 20.0)))

    if existing_p is not None:
        base = np.clip(np.asarray(existing_p, dtype=np.float64), 0.0, 1.0)
        w_new = np.clip((M - 10.0) / 40.0, 0.25, 0.70)
        p_out = w_new * p_det + (1.0 - w_new) * base
    else:
        p_out = p_det
    return np.clip(p_out, 0.0, 1.0).astype(np.float32)


def kish_ess_share(weights: np.ndarray) -> float:
    """Kish effective sample size share: (sum w)^2 / (N * sum w^2) in (0, 1]."""
    w = np.asarray(weights, dtype=np.float64)
    if len(w) == 0:
        return 0.0
    s2 = float((w * w).sum())
    if s2 <= 0:
        return 0.0
    return float((w.sum() ** 2) / (len(w) * s2))
