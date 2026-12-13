from __future__ import annotations

import numpy as np
from catboost import CatBoostRanker, Pool

from recipes_0400.common.constants import user_group_key
from recipes_0400.common.metrics import ndcg_pessimistic_per_feed, zfeed


def align_score_distribution(
    rank_only_score: np.ndarray, neural_ref_score: np.ndarray, feed_code: np.ndarray
) -> np.ndarray:
    """Assign sorted within-feed score scale of neural_ref_score to the rank order of rank_only_score."""
    r = np.asarray(rank_only_score, dtype=np.float64)
    ref = np.asarray(neural_ref_score, dtype=np.float64)
    fc = np.asarray(feed_code, dtype=np.int64)
    n = len(r)
    ord_r = np.lexsort((-r, fc))
    ord_ref = np.lexsort((-ref, fc))
    out = np.empty(n, dtype=np.float64)
    out[ord_r] = ref[ord_ref]
    return out


def apply_anon_history_overlap(
    feed_id: np.ndarray,
    user_id: np.ndarray,
    ts: np.ndarray,
    c_off: np.ndarray,
    c_items: np.ndarray,
    h_off: np.ndarray,
    h_items: np.ndarray,
    base_scores: np.ndarray,
    *,
    min_shared: int = 20,
    boost_sigma: float = 4.0,
) -> tuple[np.ndarray, dict]:
    """Adjust scores on anonymous feeds matched to a later feed by history overlap."""
    nf = len(feed_id)
    out = np.asarray(base_scores, dtype=np.float64).copy()
    anon_feeds = np.flatnonzero(user_id == 0)
    if len(anon_feeds) == 0:
        return out, {'anon_feeds': 0, 'linked_feeds': 0, 'boosted_rows': 0}

    h_sets: list[set[int]] = []
    item_to_feeds: dict[int, list[int]] = {}
    for f in range(nf):
        s = set(int(x) for x in h_items[int(h_off[f]) : int(h_off[f + 1])] if x > 0)
        h_sets.append(s)
        for it in s:
            item_to_feeds.setdefault(it, []).append(f)

    linked_feeds = 0
    boosted_rows = 0
    for f in anon_feeds:
        sf = h_sets[f]
        if len(sf) < min_shared:
            continue
        t_f = int(ts[f])
        counts: dict[int, int] = {}
        for it in sf:
            flist = item_to_feeds.get(it)
            if flist is None or len(flist) > 2000:
                continue
            for g in flist:
                if g != f and int(ts[g]) > t_f:
                    counts[g] = counts.get(g, 0) + 1
        later_matches = [g for g, c in counts.items() if c >= min_shared]
        if not later_matches:
            continue
        new_items: set[int] = set()
        for g in later_matches:
            new_items.update(h_sets[g] - sf)
        if not new_items:
            continue
        lo, hi = int(c_off[f]), int(c_off[f + 1])
        c_f = c_items[lo:hi]
        hits = np.array([int(x) in new_items for x in c_f], dtype=np.bool_)
        if hits.any():
            linked_feeds += 1
            boosted_rows += int(hits.sum())
            sd = max(float(out[lo:hi].std()), 1.0)
            out[lo:hi][hits] += boost_sigma * sd

    return out, {
        'anon_feeds': int(len(anon_feeds)),
        'linked_feeds': linked_feeds,
        'boosted_rows': boosted_rows,
        'min_shared': min_shared,
    }


def fit_val_oof_residual_calibrator(
    X_val_dense: np.ndarray,
    base_val_z: np.ndarray,
    y_val: np.ndarray,
    val_feed_id: np.ndarray,
    val_user_id: np.ndarray,
    val_c_off: np.ndarray,
    scored_mask: np.ndarray,
    X_test_dense: np.ndarray,
    base_test_z: np.ndarray,
    *,
    n_folds: int = 5,
    iterations: int = 180,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Strictly 5-fold user-OOF CatBoost QuerySoftMax residual calibrator (depth=3, l2=25, init=base_z).

    Auto-gate: returns calibrated scores ONLY if strict OOF NDCG improves over base_val_z; otherwise returns base unchanged!
    """
    nf = len(val_feed_id)
    M = np.diff(val_c_off).astype(np.int64)
    feed_code = np.repeat(np.arange(nf, dtype=np.int64), M)
    gid_row = np.repeat(val_feed_id.astype(np.int64), M)

    gk = user_group_key(val_user_id, val_feed_id).astype(np.uint64)
    h = (gk + np.uint64(0x9E3779B97F4A7C15)) * np.uint64(0xBF58476D1CE4E5B9)
    folds = ((h ^ (h >> np.uint64(27))) % np.uint64(n_folds)).astype(np.int32)
    row_fold = np.repeat(folds, M)

    oof_pred = np.zeros(len(base_val_z), dtype=np.float64)
    test_pred = np.zeros(len(base_test_z), dtype=np.float64)

    for fk in range(n_folds):
        tr_m = row_fold != fk
        va_m = row_fold == fk
        if not tr_m.any() or not va_m.any():
            oof_pred[va_m] = base_val_z[va_m]
            continue

        tr_idx = np.flatnonzero(tr_m)
        ord_tr = tr_idx[np.argsort(gid_row[tr_idx], kind='mergesort')]
        pool_tr = Pool(
            data=X_val_dense[ord_tr],
            label=(y_val[ord_tr] > 0).astype(np.float32),
            group_id=gid_row[ord_tr],
            baseline=base_val_z[ord_tr].astype(np.float32),
        )
        cb = CatBoostRanker(
            loss_function='QuerySoftMax',
            iterations=iterations,
            depth=3,
            l2_leaf_reg=25.0,
            learning_rate=0.03,
            random_seed=seed + fk,
            thread_count=4 if len(X_val_dense) > 50_000 else 1,
            allow_writing_files=False,
            verbose=False,
        )
        cb.fit(pool_tr)
        oof_pred[va_m] = base_val_z[va_m] + cb.predict(X_val_dense[va_m]).astype(np.float64)
        test_pred += (base_test_z + cb.predict(X_test_dense).astype(np.float64)) / n_folds

    base_ndcg = float(ndcg_pessimistic_per_feed(feed_code, y_val, base_val_z)[scored_mask].mean())
    oof_ndcg = float(ndcg_pessimistic_per_feed(feed_code, y_val, oof_pred)[scored_mask].mean())
    delta = oof_ndcg - base_ndcg
    accepted = delta > 0.0

    report = {
        'base_ndcg': round(base_ndcg, 6),
        'oof_ndcg': round(oof_ndcg, 6),
        'delta': round(delta, 6),
        'accepted': accepted,
    }
    if accepted:
        return oof_pred, test_pred, report
    return base_val_z.copy(), base_test_z.copy(), report
