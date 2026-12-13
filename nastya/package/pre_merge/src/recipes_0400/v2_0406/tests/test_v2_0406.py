from __future__ import annotations

import numpy as np
import pytest
import torch

from recipes_0400.v2_0406.module_a_features import (
    MODA_FUT_SLICE,
    N_MODA_FEATURES,
    compute_future_f5_12h,
    compute_loo_f123,
    compute_module_a_for_arrays,
    compute_dup_group_and_wcat,
)
from recipes_0400.v2_0406.module_b_hstu_rankformer import (
    N_UEMB_PERP_FEATURES,
    build_v2_model,
    compute_uemb_perp_features,
)
from recipes_0400.v2_0406.module_c_top40_reranker import (
    Top40PairwiseRerankerV2,
    apply_expanded_link_k_leak,
    build_top40_edge_tensor,
    splice_top40_above_tail,
    verify_oof_six_halves_gate,
)
from recipes_0400.v2_0406.train_v2 import (
    N_V3_FEATURES,
    V3_HAWKES_FUT_SLICE,
    V3_SVD_SLICE,
    PairConcatView,
    SplitMmapConcat,
    apply_v2_moda_dropout,
    inject_berkson_deep_negatives,
)


def test_module_a_loo_strictly_excludes_own_person():
    """Modifying a person's other feed must NEVER leak into their own LOO-f123 stats."""
    item_id = np.array([10, 10, 10, 20], dtype=np.int64)
    person_key = np.array([100, 100, 200, 100], dtype=np.int64)
    world_key = np.zeros(4, dtype=np.int32)
    f_mat = np.array(
        [
            [0.2, 0.3, 0.4, 0.5, 0.1],
            [0.9, 0.9, 0.9, 0.5, 0.1],
            [0.6, 0.7, 0.8, 0.5, 0.1],
            [0.5, 0.5, 0.5, 0.5, 0.1],
        ],
        dtype=np.float32,
    )

    out = compute_loo_f123(item_id, person_key, world_key, f_mat)
    assert out.shape == (4, 10)
    assert np.isfinite(out).all()

    assert np.isclose(out[0, 0], 0.6, atol=1e-5)
    assert np.isclose(out[0, 1], 0.2 - 0.6, atol=1e-5)
    assert np.isclose(out[0, 3], 0.7, atol=1e-5)
    assert np.isclose(out[0, 6], 0.8, atol=1e-5)
    assert np.isclose(out[0, 9], np.log1p(1.0), atol=1e-5)

    assert np.isclose(out[2, 0], 0.55, atol=1e-5)
    assert np.isclose(out[2, 9], np.log1p(2.0), atol=1e-5)

    assert out[3, 9] == 0.0 and out[3, 0] == 0.0


def test_module_a_12h_lag_unclipped_f5_and_dup_group_knn():
    """Verify 12h-lag df5==0 penalty, unclipped negative df5, and near-duplicate kNN propagation to cold twin."""

    feed_id = np.array([1, 2], dtype=np.int64)
    user_id = np.array([101, 202], dtype=np.int64)
    ts = np.array([1000, 1000 + 54000], dtype=np.int64)
    c_off = np.array([0, 3, 5], dtype=np.int64)
    item_id = np.array([10, 11, 12, 10, 12], dtype=np.int64)
    cat = np.array([5, 5, 7, 5, 7], dtype=np.int64)
    f_mat = np.array(
        [
            [0.8, 0.2, 0.7, 0.500, 0.10],
            [0.6, 0.2, 0.5, 0.501, 0.00],
            [0.4, 0.2, 0.4, 0.200, 0.00],
            [0.7, 0.2, 0.6, 0.510, 0.30],
            [0.4, 0.2, 0.4, 0.210, 0.00],
        ],
        dtype=np.float32,
    )

    arr = compute_module_a_for_arrays(feed_id, user_id, ts, c_off, item_id, cat, f_mat, is_train=False)
    assert arr.shape == (5, N_MODA_FEATURES)
    assert np.isfinite(arr).all()

    assert arr[0, 10] == 1.0
    assert np.isclose(arr[0, 13], 0.20, atol=1e-5)
    assert arr[0, 16] == 0.0 and arr[0, 17] == 1.0

    assert arr[2, 10] == 1.0
    assert np.isclose(arr[2, 13], 0.0, atol=1e-6)
    assert arr[2, 16] == 1.0 and arr[2, 17] == 0.0

    assert arr[1, 10] == 0.0
    assert np.isclose(arr[1, 20], 0.20, atol=1e-5)
    assert np.isclose(arr[1, 21], 1.0, atol=1e-5)

    assert np.isclose(arr[0, 22], np.log1p(2.0), atol=1e-5)
    assert np.isclose(arr[1, 22], np.log1p(2.0), atol=1e-5)


def test_gpu_uemb_perp_orthogonality_and_empty_history():
    """Verify Woodbury ridge projection exact behavior for parallel, orthogonal, and H==0 cases."""
    B, H, M, D = 3, 4, 5, 128
    torch.manual_seed(0)
    h_emb = torch.zeros(B, H, D)
    h_has = torch.zeros(B, H, dtype=torch.bool)
    u_emb = torch.zeros(B, D)
    c_emb = torch.randn(B, M, D)
    c_has = torch.ones(B, M, dtype=torch.bool)

    h_emb[0, 0, 0] = 1.0
    h_has[0, 0] = True
    u_emb[0, 0] = 1.0

    h_emb[1, 0, 0] = 1.0
    h_has[1, 0] = True
    u_emb[1, 1] = 1.0

    u_emb[2, 2] = 1.0

    feats = compute_uemb_perp_features(u_emb, h_emb, h_has, c_emb, c_has, lam=0.05)
    assert feats.shape == (B, M, N_UEMB_PERP_FEATURES)
    assert torch.isfinite(feats).all()

    assert feats[0, 0, 3].item() < 0.06

    assert abs(feats[1, 0, 3].item() - 1.0) < 1e-4

    assert abs(feats[2, 0, 3].item() - 1.0) < 1e-4


@pytest.mark.parametrize('arch', ['hstu_rf', 'xdec_v2', 'joint_v2'])
def test_module_b_all_architectures_forward_backward_ssl(arch: str):
    """All 3 v2_0406 architectures run forward, return_aux, ssl_loss, and backward with finite gradients."""
    B, M, H = 2, 12, 8
    torch.manual_seed(42)
    b = {
        'cm': torch.ones(B, M, dtype=torch.bool),
        'hm': torch.ones(B, H, dtype=torch.bool),
        'c_emb': torch.randn(B, M, 128),
        'c_has': torch.ones(B, M, dtype=torch.bool),
        'h_emb': torch.randn(B, H, 128),
        'h_has': torch.ones(B, H, dtype=torch.bool),
        'u_emb': torch.randn(B, 128),
        'c_cat': torch.randint(0, 20, (B, M)),
        'h_cat': torch.randint(0, 20, (B, H)),
        'h_typ': torch.randint(0, 5, (B, H)),
        'h_src': torch.randint(0, 5, (B, H)),
        'f': torch.rand(B, M, 5),
        'tgt': torch.zeros(B, M),
        'pos': torch.arange(M).unsqueeze(0).expand(B, M),
        'is_user0': torch.tensor([0, 1], dtype=torch.bool),
        'dom': torch.tensor([0.0, 1.0]),
        'pop': torch.randn(B, M, 10),
        'x2': torch.randn(B, M, 47),
        'cf': torch.randn(B, M, 18),
        'moda': torch.randn(B, M, N_MODA_FEATURES),
    }
    b['cm'][1, 9:] = False
    b['hm'][1, 5:] = False

    b_drop = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
    apply_v2_moda_dropout(b_drop, moda_fut_drop=1.0)
    assert (b_drop['moda'][:, :, MODA_FUT_SLICE] == 0.0).all()
    assert torch.equal(b_drop['moda'][:, :, :10], b['moda'][:, :, :10])

    model = build_v2_model(arch, d=64)
    sc_only = model(b, return_aux=False)
    assert sc_only.shape == (B, M)
    assert torch.isfinite(sc_only).all()

    sc, order = model(b, return_aux=True)
    ssl = model.ssl_loss(b)
    fx2 = model.future_x2_loss(b)
    assert torch.isfinite(fx2)
    loss = sc[b['cm']].mean() + 0.1 * order[b['cm']].mean() + ssl + 0.3 * fx2
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_inject_berkson_deep_negatives():
    """Anti-Berkson injection expands candidate dimension, sets tgt=0 & pos=-1, and never samples own feed."""
    B, M = 3, 10
    torch.manual_seed(7)
    b = {
        'cm': torch.ones(B, M, dtype=torch.bool),
        'c_has': torch.ones(B, M, dtype=torch.bool),
        'c_emb': torch.randn(B, M, 128),
        'c_cat': torch.arange(B * M).view(B, M),
        'f': torch.rand(B, M, 5),
        'tgt': torch.zeros(B, M),
        'pos': torch.arange(M).unsqueeze(0).expand(B, M).clone(),
        'pop': torch.randn(B, M, 10),
        'x2': torch.randn(B, M, 47),
        'cf': torch.randn(B, M, 18),
        'moda': torch.randn(B, M, N_MODA_FEATURES),
    }
    b['tgt'][:, 0] = 1.0
    b_inj = inject_berkson_deep_negatives(b, inj_prob=1.0, inj_k=6, max_m_cap=32)
    assert b_inj['cm'].shape == (B, M + 6)
    assert (b_inj['tgt'][:, M:] == 0.0).all()
    assert (b_inj['pos'][:, M:] == -1).all()
    assert b_inj['cm'][:, M:].all()
    assert b_inj['x2'].shape == (B, M + 6, 47)
    assert b_inj['moda'].shape == (B, M + 6, N_MODA_FEATURES)


def test_module_c_pairwise_reranker_splice_and_expanded_link_k():
    B, K, S = 2, 16, 4
    torch.manual_seed(7)
    c_emb = torch.randn(B, K, 128)
    c_cat = torch.randint(0, 5, (B, K))
    f = torch.rand(B, K, 5)
    s1 = torch.randn(B, K, S)
    moda = torch.randn(B, K, N_MODA_FEATURES)
    valid = torch.ones(B, K, dtype=torch.bool)
    valid[1, 12:] = False

    edge = build_top40_edge_tensor(c_emb, c_cat, f, s1, moda, valid)
    assert edge.shape == (B, K, K, 3 + 5 + S + 4)

    anti = edge[0, :, :, 3:]
    assert torch.allclose(anti, -anti.transpose(0, 1), atol=1e-5)

    node_feat = torch.randn(B, K, 32)
    base_score = torch.randn(B, K)
    model = Top40PairwiseRerankerV2(node_dim=32, edge_dim=edge.shape[-1], d=64, n_heads=4, n_layers=2)

    out0 = model(node_feat, edge, base_score, valid)
    assert torch.allclose(out0[valid], base_score[valid], atol=1e-5)
    out0[valid].sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    c_off = np.array([0, 6], dtype=np.int64)
    base_np = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.0], dtype=np.float64)
    spliced = splice_top40_above_tail(
        c_off, base_np, [np.array([0, 1, 2])], [np.array([-10.0, -8.0, -9.0])], margin=0.01
    )
    assert spliced[:3].min() >= spliced[3:].max() + 0.01 - 1e-9
    assert spliced[1] > spliced[2] > spliced[0]

    shared_h = np.arange(100, 115, dtype=np.int64)

    fids = np.array([1, 2, 3], dtype=np.int64)
    uids = np.array([10, 0, 20], dtype=np.int64)
    tss = np.array([1000, 1100, 2000], dtype=np.int64)
    c_off_lk = np.array([0, 2, 4, 6], dtype=np.int64)
    c_it = np.array([999, 888, 999, 777, 1, 2], dtype=np.int64)
    h_it = np.concatenate([shared_h, shared_h, np.append(shared_h, 999)])
    h_off = np.array([0, 15, 30, 46], dtype=np.int64)
    sc_in = np.zeros(6, dtype=np.float64)
    sc_out, rep = apply_expanded_link_k_leak(
        fids,
        uids,
        tss,
        c_off_lk,
        c_it,
        h_off,
        h_it,
        sc_in,
        min_shared=12,
        min_jaccard=0.20,
        max_dt_sec=48 * 3600,
        include_cross_uid=True,
    )
    assert rep['anon_linked'] == 1 and rep['cross_uid_linked'] == 1 and rep['boosted_rows'] == 2
    assert sc_out[0] > sc_out[1] and sc_out[2] > sc_out[3]

    rng = np.random.default_rng(0)
    nf = 60
    fids_g = np.arange(nf, dtype=np.int64)
    uids_g = np.arange(1, nf + 1, dtype=np.int64)
    tss_g = np.arange(nf, dtype=np.int64) * 10
    coff_g = np.arange(0, (nf + 1) * 4, 4, dtype=np.int64)
    y_g = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), nf)
    bad_s = np.tile(np.array([0.0, 1.0, 2.0, 3.0]), nf)
    good_s = np.tile(np.array([3.0, 2.0, 1.0, 0.0]), nf)
    g_rep = verify_oof_six_halves_gate(fids_g, uids_g, tss_g, coff_g, y_g, bad_s, good_s, min_halves=6)
    assert g_rep['accepted'] is True and g_rep['halves_won'] == 6


@pytest.mark.parametrize('arch', ['xdec_v2', 'joint_v2'])
def test_v3_features_pal_tower_and_mmap_concat(tmp_path, arch: str):

    a0 = np.arange(12 * 28, dtype=np.float16).reshape(12, 28)
    a1 = np.arange(1000, 1000 + 8 * 28, dtype=np.float16).reshape(8, 28)
    b0 = np.arange(12 * 16, dtype=np.float16).reshape(12, 16)
    b1 = np.arange(500, 500 + 8 * 16, dtype=np.float16).reshape(8, 16)
    p_a0, p_a1 = tmp_path / 'a0.npy', tmp_path / 'a1.npy'
    p_b0, p_b1 = tmp_path / 'b0.npy', tmp_path / 'b1.npy'
    np.save(p_a0, a0)
    np.save(p_a1, a1)
    np.save(p_b0, b0)
    np.save(p_b1, b1)

    mm_a = SplitMmapConcat([p_a0, p_a1])
    mm_b = SplitMmapConcat([p_b0, p_b1])
    pv = PairConcatView(mm_a, mm_b)
    idx = np.array([[0, 11, 12], [5, 19, 13]], dtype=np.int64)
    got = pv[idx]
    expected = np.concatenate([np.concatenate([a0, a1], axis=0), np.concatenate([b0, b1], axis=0)], axis=1)[idx]
    assert got.shape == (2, 3, N_V3_FEATURES)
    assert np.allclose(got, expected.astype(np.float32), atol=1e-3)

    B, M, H = 2, 10, 6
    torch.manual_seed(11)
    b = {
        'cm': torch.ones(B, M, dtype=torch.bool),
        'hm': torch.ones(B, H, dtype=torch.bool),
        'c_emb': torch.randn(B, M, 128),
        'c_has': torch.ones(B, M, dtype=torch.bool),
        'h_emb': torch.randn(B, H, 128),
        'h_has': torch.ones(B, H, dtype=torch.bool),
        'u_emb': torch.randn(B, 128),
        'c_cat': torch.randint(0, 15, (B, M)),
        'h_cat': torch.randint(0, 15, (B, H)),
        'h_typ': torch.randint(0, 5, (B, H)),
        'h_src': torch.randint(0, 5, (B, H)),
        'f': torch.rand(B, M, 5),
        'tgt': torch.zeros(B, M),
        'pos': torch.arange(M).unsqueeze(0).expand(B, M).clone(),
        'is_user0': torch.tensor([0, 1], dtype=torch.bool),
        'dom': torch.tensor([0.0, 1.0]),
        'pop': torch.randn(B, M, 10),
        'x2': torch.randn(B, M, 47),
        'cf': torch.randn(B, M, 18),
        'moda': torch.randn(B, M, N_MODA_FEATURES),
        'v3': torch.randn(B, M, N_V3_FEATURES),
    }
    b['tgt'][:, 0] = 1.0
    b['cm'][1, 8:] = False

    b_inj = inject_berkson_deep_negatives(b, inj_prob=1.0, inj_k=4, max_m_cap=32)
    assert b_inj['v3'].shape == (B, M + 4, N_V3_FEATURES)
    assert (b_inj['pos'][:, M:] == -1).all()

    b_drop = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b_inj.items()}
    apply_v2_moda_dropout(b_drop, moda_fut_drop=1.0, v3_svd_drop=1.0)
    assert (b_drop['v3'][:, :, V3_HAWKES_FUT_SLICE] == 0.0).all()
    assert (b_drop['v3'][:, :, V3_SVD_SLICE] == 0.0).all()
    assert torch.equal(b_drop['v3'][:, :, :8], b_inj['v3'][:, :, :8])

    model = build_v2_model(arch, d=64, v3_dim=N_V3_FEATURES, pal_pos_bias=True)

    exam0 = model.pal_exam_bias(b_inj)
    assert exam0.shape == (B, M + 4)
    assert torch.allclose(exam0, torch.zeros_like(exam0))

    sc, order = model(b_inj, return_aux=True)
    loss = (sc + exam0)[b_inj['cm']].mean() + 0.1 * order[b_inj['cm']].mean() + 0.3 * model.future_x2_loss(b)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)

    with torch.no_grad():
        model.pal_exam_head[-1].bias.fill_(1.25)
    exam1 = model.pal_exam_bias(b_inj)
    assert (exam1[:, M:] == 0.0).all()
    assert (exam1[1, 8:M] == 0.0).all()
    assert (exam1[0, :M] > 0.5).all()


def test_injected_negatives_have_no_order_gradient():
    from recipes_0400.r1_unified_fusion.losses_fusion import order_cat_loss, order_prefix_loss

    scores = torch.tensor([[0.1, 0.2, 12.0]], requires_grad=True)
    pos = torch.tensor([[2, 1, -1]])
    cat = torch.ones_like(pos)
    valid = torch.ones_like(pos, dtype=torch.bool)
    loss = order_prefix_loss(scores, pos, valid) + order_cat_loss(scores, pos, cat, valid)
    loss.backward()
    assert scores.grad[0, 2] == 0
    assert scores.grad[0, :2].abs().sum() > 0


def test_no_click_or_duplicate_as_synthetic_negative():
    mask = torch.ones((2, 1), dtype=torch.bool)
    batch = {
        'cm': mask,
        'c_has': mask,
        'c_emb': torch.ones(2, 1, 128),
        'f': torch.zeros(2, 1, 5),
        'pos': torch.zeros(2, 1),
        'c_cat': torch.ones(2, 1),
        'tgt': torch.tensor([[1.0], [0.0]]),
        'item': torch.tensor([[1], [2]]),
    }
    out = inject_berkson_deep_negatives(batch, inj_prob=1, inj_k=4)
    assert out['cm'][:, 1:].sum(-1).tolist() == [1, 0]
    batch['item'][1, 0] = 1
    assert not inject_berkson_deep_negatives(batch, inj_prob=1, inj_k=4)['cm'][:, 1:].any()


def test_demand_targets_exclude_past_and_neighbor_only_evidence():
    from ln.x2 import FI
    from recipes_0400.v2_0406.module_b_hstu_rankformer import future_targets

    x = torch.zeros(4, 47)
    m = torch.zeros(4, 30)
    x[0, FI['x2_has_past']] = m[0, 21] = 1
    x[1, FI['x2_n_all']] = x[2, 46] = m[3, 10] = 1
    assert future_targets(x, m).tolist() == [[0, 0], [1, 0], [0, 1], [1, 0]]
