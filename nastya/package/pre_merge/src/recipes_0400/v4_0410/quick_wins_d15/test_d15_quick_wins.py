from __future__ import annotations

import numpy as np

from recipes_0400.v4_0410.quick_wins_d15.build_orthogonal_features_d23 import (
    compute_ease_r_matrix,
    compute_loo_audience_cos,
    compute_near_dup_group_features,
)
from recipes_0400.v4_0410.quick_wins_d15.detect_rand_feeds_d5 import estimate_shuffle_score
from recipes_0400.v4_0410.quick_wins_d15.eval_d1_d2_d4_over_final6 import (
    align_score_distribution,
    make_user_folds,
    ndcg_pessimistic_fast,
)


def test_ease_r_zero_diag_and_negative_substitutes():

    X = np.array(
        [
            [1, 1, 0, 0],
            [1, 1, 0, 0],
            [1, 1, 0, 0],
            [0, 0, 1, 1],
            [0, 0, 1, 1],
            [0, 0, 1, 1],
            [1, 0, 1, 0],
        ],
        dtype=np.float32,
    )
    B = compute_ease_r_matrix(X.T @ X, reg=0.5)
    assert B.shape == (4, 4)
    assert np.allclose(np.diag(B), 0.0, atol=1e-6)
    assert B[0, 1] > 0.3, f'Expected strong positive co-occurrence weight, got {B[0, 1]}'
    assert B[1, 2] < 0.0, f'Expected negative substitute weight between disjoint clusters, got {B[1, 2]}'


def test_loo_audience_cos_zero_self_leakage():
    u0 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    u1 = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    aud_sum = {100: u0.copy(), 200: u0 + u1}
    aud_cnt = {100: 1, 200: 2}
    cos_v, cnt_v = compute_loo_audience_cos(
        np.array([100, 200]),
        np.vstack([u0, u0]),
        aud_sum,
        aud_cnt,
        in_own_hist=np.array([True, True]),
    )
    assert abs(cos_v[0]) < 1e-6 and cnt_v[0] == 0.0
    assert abs(cos_v[1]) < 1e-6 and cnt_v[1] > 0.0


def test_near_dup_group_requires_both_cos_and_df4():
    e = np.array([[1.0, 0.0], [0.999, 0.0447], [0.0, 1.0]], dtype=np.float32)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    f4 = np.array([0.5, 0.501, 0.5005], dtype=np.float32)
    f5 = np.array([10.0, 20.0, 5.0], dtype=np.float32)
    f1 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    coff = np.array([0, 3], dtype=np.int64)
    grp = compute_near_dup_group_features(e, f4, f5, f1, coff, cos_thr=0.98, df4_thr=0.002)
    assert grp['in_dup_group'].tolist() == [1.0, 1.0, 0.0]
    assert grp['dup_f5_pct'][1] == 1.0 and grp['dup_f5_pct'][0] == 0.0
    assert grp['dup_f5_to_max'][1] == 0.0 and grp['dup_f5_to_max'][0] == -10.0


def test_align_score_distribution_preserves_order_and_parent_scale():
    coff = np.array([0, 4], dtype=np.int64)
    rank_src = np.array([0.2, 0.9, 0.1, 0.5])
    parent = np.array([-2.0, 0.0, 0.1, 5.0])
    gt = align_score_distribution(coff, rank_src, parent)
    assert np.array_equal(np.argsort(gt), np.argsort(rank_src))
    assert np.allclose(np.sort(gt), np.sort(parent))


def test_anon_user_folds_are_isolated():
    uid = np.array([0, 0, 0, 0, 0, 0, 0, 0, 42, 42], dtype=np.int32)
    fid = np.arange(100, 110, dtype=np.int32)
    folds = make_user_folds(uid, fid, 5)

    assert folds[8] == folds[9]

    assert len(set(folds[:8].tolist())) >= 3


def test_pessimistic_ndcg_tie_break():
    coff = np.array([0, 2], dtype=np.int64)
    tgt = np.array([1, 0], dtype=np.int8)

    ndcg = ndcg_pessimistic_fast(coff, tgt, np.array([1.0, 1.0]))[0]
    assert abs(ndcg - (1.0 / np.log2(3.0))) < 1e-6


def test_pub_rand_detector_separates_prod_from_shuffled():
    rng = np.random.default_rng(7)
    m = 80

    base = np.linspace(1.0, 0.0, m)
    sp_p, _, rs_p = estimate_shuffle_score(base + rng.normal(0, 0.1, m), base, base)

    perm = rng.permutation(m)
    sp_r, _, rs_r = estimate_shuffle_score(base[perm], base[perm], base[perm])
    assert sp_p < -0.7, f'Expected strongly negative Spearman for prod feed, got {sp_p}'
    assert abs(sp_r) < 0.3, f'Expected near-zero Spearman for shuffled feed, got {sp_r}'
    assert rs_r > rs_p + 0.5


def test_sc_ease_rq2_and_blas_gram():
    from recipes_0400.v4_0410.quick_wins_d15.build_sc_ease_r import (
        accumulate_gram_batched,
        fit_rq2_codebooks,
    )

    rng = np.random.default_rng(123)
    X = rng.normal(size=(400, 16)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    C1, C2 = fit_rq2_codebooks(X, k1=8, k2=8, seed=1)
    assert C1.shape == (8, 16) and C2.shape == (8, 16)
    assert np.allclose(np.linalg.norm(C1, axis=1), 1.0, atol=1e-5)

    lists = [np.array([0, 2, 5]), np.array([2, 3]), np.array([0, 5]), np.array([], dtype=np.int64)]
    G = np.zeros((6, 6), dtype=np.float32)
    accumulate_gram_batched(G, lists, weight=2.0, batch_size=2)
    X_ref = np.zeros((4, 6), dtype=np.float32)
    for r, arr in enumerate(lists):
        if len(arr):
            X_ref[r, arr] = 1.0
    assert np.allclose(G, 2.0 * (X_ref.T @ X_ref), atol=1e-5)
