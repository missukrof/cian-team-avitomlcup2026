from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from recipes_0400.common.constants import user_group_key
from recipes_0400.common.metrics import ndcg_pessimistic_per_feed, zfeed


def combine_family_scores(
    z_matrix: np.ndarray,
    weights: np.ndarray,
    feed_code: np.ndarray,
    *,
    lam: float = 1.0,
    tau: float = 1.0,
) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 0.0)
    w = w / max(w.sum(), 1e-12)
    lin = z_matrix @ w
    if lam >= 0.9999:
        return lin

    n_rows, n_fam = z_matrix.shape
    n_feeds = int(feed_code.max()) + 1 if n_rows else 0
    pool = np.zeros(n_rows, dtype=np.float64)
    for m in range(n_fam):
        if w[m] <= 1e-9:
            continue
        zm = z_matrix[:, m] / float(tau)

        order = np.argsort(feed_code, kind='mergesort')
        fc_s = feed_code[order]
        _, starts, counts = np.unique(fc_s, return_index=True, return_counts=True)
        sm_s = np.empty(n_rows, dtype=np.float64)
        for st, cnt in zip(starts, counts):
            seg = zm[order[st : st + cnt]]
            ex = np.exp(seg - seg.max())
            sm_s[st : st + cnt] = ex / max(ex.sum(), 1e-12)
        sm = np.empty(n_rows, dtype=np.float64)
        sm[order] = sm_s
        pool += w[m] * sm
    return (1.0 - lam) * zfeed(feed_code, pool) + lam * zfeed(feed_code, lin)


def make_six_user_halves(user_id: np.ndarray, feed_id: np.ndarray) -> list[np.ndarray]:
    """3 deterministic cross-user 50/50 splits (6 directed train->eval halves), bug B4 safe."""
    gk = user_group_key(user_id, feed_id)
    uniq = np.unique(gk)
    halves = []
    for seed in (100, 101, 102):
        rng = np.random.default_rng(seed)
        side = dict(zip(uniq.tolist(), (rng.random(len(uniq)) < 0.5).tolist()))
        halves.append(np.array([side[int(u)] for u in gk], dtype=np.bool_))
    return halves


def _eval_objective_on_mask(
    weights: np.ndarray,
    z_k4: np.ndarray,
    z_k7: np.ndarray,
    z_x2off: np.ndarray,
    feed_code: np.ndarray,
    target: np.ndarray,
    feed_mask: np.ndarray,
    *,
    lam: float = 1.0,
    tau: float = 1.0,
    pub_feed_w: np.ndarray | None = None,
    priv_feed_w: np.ndarray | None = None,
) -> tuple[float, dict]:
    """Evaluate exact J(w) = 0.25*pub_k4 + 0.55*priv_k7 + 0.20*x2off_k7 on feeds where feed_mask is True."""
    s_k4 = combine_family_scores(z_k4, weights, feed_code, lam=lam, tau=tau)
    s_k7 = combine_family_scores(z_k7, weights, feed_code, lam=lam, tau=tau)
    s_off = combine_family_scores(z_x2off, weights, feed_code, lam=lam, tau=tau)

    n_k4 = ndcg_pessimistic_per_feed(feed_code, target, s_k4, cast_fp32=False)
    n_k7 = ndcg_pessimistic_per_feed(feed_code, target, s_k7, cast_fp32=False)
    n_off = ndcg_pessimistic_per_feed(feed_code, target, s_off, cast_fp32=False)

    def _wmean(arr, fw):
        if fw is None:
            return float(arr[feed_mask].mean())
        ww = fw[feed_mask]
        return float((arr[feed_mask] * ww).sum() / max(ww.sum(), 1e-12))

    m_pub = _wmean(n_k4, pub_feed_w)
    m_priv = _wmean(n_k7, priv_feed_w)
    m_off = _wmean(n_off, priv_feed_w)
    J = 0.25 * m_pub + 0.55 * m_priv + 0.20 * m_off
    return J, {'pub_k4': m_pub, 'priv_k7': m_priv, 'x2off_k7': m_off, 'J': J}


def optimize_family_weights_6half(
    family_names: list[str],
    z_k4: np.ndarray,
    z_k7: np.ndarray,
    z_x2off: np.ndarray,
    feed_code: np.ndarray,
    target: np.ndarray,
    scored_mask: np.ndarray,
    user_id: np.ndarray,
    feed_id: np.ndarray,
    *,
    x2_heavy_families: set[str] | None = None,
    shield_x2_scale: float = 0.65,
) -> dict:
    n_fam = len(family_names)
    assert n_fam >= 1
    halves = make_six_user_halves(user_id, feed_id)

    def _fit_simplex(train_mask: np.ndarray) -> np.ndarray:
        if n_fam == 1:
            return np.array([1.0], dtype=np.float64)

        w = np.full(n_fam, 1.0 / n_fam, dtype=np.float64)
        best_j, _ = _eval_objective_on_mask(w, z_k4, z_k7, z_x2off, feed_code, target, train_mask)

        for step_sz in (0.20, 0.08, 0.03):
            improved = True
            while improved:
                improved = False
                for i in range(n_fam):
                    for delta in (step_sz, -step_sz):
                        cand = w.copy()
                        cand[i] = max(0.0, cand[i] + delta)
                        if cand.sum() <= 1e-9:
                            continue
                        cand /= cand.sum()
                        j_val, _ = _eval_objective_on_mask(cand, z_k4, z_k7, z_x2off, feed_code, target, train_mask)
                        if j_val > best_j + 1e-7:
                            best_j, w, improved = j_val, cand, True
        return w

    w_eq = np.full(n_fam, 1.0 / n_fam, dtype=np.float64)
    half_weights = []
    honest_reads_lin = []
    honest_gains_vs_eq = []

    for h in halves:
        for side in (h, ~h):
            tr_m = scored_mask & side
            ev_m = scored_mask & (~side)
            if not tr_m.any() or not ev_m.any():
                continue
            w_h = _fit_simplex(tr_m)
            half_weights.append(w_h)
            j_ev, d_ev = _eval_objective_on_mask(w_h, z_k4, z_k7, z_x2off, feed_code, target, ev_m)
            j_eq, _ = _eval_objective_on_mask(w_eq, z_k4, z_k7, z_x2off, feed_code, target, ev_m)
            honest_reads_lin.append(d_ev)
            honest_gains_vs_eq.append(j_ev - j_eq)

    w_balanced = np.mean(half_weights, axis=0) if half_weights else w_eq
    w_balanced = w_balanced / max(w_balanced.sum(), 1e-12)

    best_lam, best_tau = 1.0, 1.0
    pool_gain_reads = []
    for cand_lam, cand_tau in ((0.75, 0.8), (0.85, 1.0), (0.65, 1.0)):
        gains = []
        for idx_r, h in enumerate(halves):
            for side in (h, ~h):
                ev_m = scored_mask & (~side)
                if not ev_m.any():
                    continue
                j_pool, _ = _eval_objective_on_mask(
                    w_balanced, z_k4, z_k7, z_x2off, feed_code, target, ev_m, lam=cand_lam, tau=cand_tau
                )
                j_lin, _ = _eval_objective_on_mask(
                    w_balanced, z_k4, z_k7, z_x2off, feed_code, target, ev_m, lam=1.0, tau=1.0
                )
                gains.append(j_pool - j_lin)
        pos_cnt = sum(g > 0 for g in gains)
        mean_g = float(np.mean(gains)) if gains else 0.0
        pool_gain_reads.append({'lam': cand_lam, 'tau': cand_tau, 'mean_gain': round(mean_g, 6), 'pos_halves': pos_cnt})
        if pos_cnt >= 4 and mean_g > 0.0:
            best_lam, best_tau = cand_lam, cand_tau

    x2_set = x2_heavy_families or set()
    w_shield = w_balanced.copy()
    for i, nm in enumerate(family_names):
        if nm in x2_set:
            w_shield[i] *= float(shield_x2_scale)
    w_shield = w_shield / max(w_shield.sum(), 1e-12)

    _, full_bal = _eval_objective_on_mask(
        w_balanced, z_k4, z_k7, z_x2off, feed_code, target, scored_mask, lam=best_lam, tau=best_tau
    )
    _, full_sh = _eval_objective_on_mask(
        w_shield, z_k4, z_k7, z_x2off, feed_code, target, scored_mask, lam=1.0, tau=1.0
    )

    return {
        'families': family_names,
        'weights_balanced': {nm: round(float(w), 5) for nm, w in zip(family_names, w_balanced)},
        'weights_private_shield': {nm: round(float(w), 5) for nm, w in zip(family_names, w_shield)},
        'opinion_pool': {'selected_lam': best_lam, 'selected_tau': best_tau, 'grid': pool_gain_reads},
        'honest_6half_J_mean': round(float(np.mean([d['J'] for d in honest_reads_lin])), 6)
        if honest_reads_lin
        else 0.0,
        'honest_6half_vs_equal_pos': int(sum(g > 0 for g in honest_gains_vs_eq)),
        'full_val_balanced': {k: round(v, 6) for k, v in full_bal.items()},
        'full_val_private_shield': {k: round(v, 6) for k, v in full_sh.items()},
    }
