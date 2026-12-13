from __future__ import annotations

import numpy as np
import torch

from recipes_0400.v3_0410.causal_bipartite_svd64 import (
    N_SVD64_FEATURES,
    extract_svd64_features_for_arrays,
    fit_bipartite_item_svd,
)
from recipes_0400.v3_0410.edge_dr_transformer import (
    EdgeDRRankFormer,
    PairwiseEdgeEncoder,
    doubly_robust_ips_listnet_loss,
)
from recipes_0400.v3_0410.f5_hawkes_trace import N_HAWKES_FEATURES, compute_hawkes_trajectory_features


def test_hawkes_excludes_same_user_and_respects_horizon():

    item = np.array([10, 10, 10, 10], dtype=np.int64)
    ts = np.array([0, 1200, 1800, 7200], dtype=np.int64)
    uid = np.array([1, 1, 2, 3], dtype=np.int64)
    fid = np.array([100, 101, 102, 103], dtype=np.int64)
    f5 = np.array([0.10, 0.50, 0.10, 0.15], dtype=np.float32)
    f4 = np.array([0.2, 0.2, 0.2, 0.2], dtype=np.float32)
    M = np.array([50, 50, 50, 50], dtype=np.int64)

    hz = np.array([3600, 3600, 3600, 3600], dtype=np.int64)
    out = compute_hawkes_trajectory_features(item, ts, uid, fid, f5, f4, M, hz)
    assert out.shape == (4, N_HAWKES_FEATURES)
    assert np.isfinite(out).all()
    assert out[0, 20] == 1.0
    assert abs(out[0, 8]) < 1e-6
    assert out[0, 22] == 1.0

    hz2 = np.array([10000, 10000, 10000, 10000], dtype=np.int64)
    out2 = compute_hawkes_trajectory_features(item, ts, uid, fid, f5, f4, M, hz2)
    assert abs(out2[0, 12] - 0.05) < 1e-5
    assert out2[0, 22] == 1.0


def test_causal_bipartite_svd64_shapes_and_flags():
    rng = np.random.default_rng(7)
    u_ids = rng.integers(1, 40, size=300)
    i_ids = rng.integers(100, 160, size=300)
    w = rng.uniform(1.0, 7.0, size=300).astype(np.float32)
    item_to_row, V, i_deg = fit_bipartite_item_svd(u_ids, i_ids, w, n_components=64, seed=7)
    assert V.shape[1] == 64 and np.isfinite(V).all()

    c_off = np.array([0, 5, 10], dtype=np.int64)
    h_off = np.array([0, 4, 4], dtype=np.int64)
    c_item = np.array([101, 102, 103, 99999, 105, 101, 106, 107, 108, 109], dtype=np.int64)
    c_cat = np.array([1, 1, 2, 2, 1, 1, 2, 2, 3, 3], dtype=np.int32)
    h_item = np.array([101, 104, 105, 110], dtype=np.int64)
    h_et = np.array([1, 2, 3, 1], dtype=np.int8)

    feats = extract_svd64_features_for_arrays(
        c_off, h_off, c_item, c_cat, h_item, h_et, item_to_row, V, i_deg, warm_train_cand_set={101, 102}
    )
    assert feats.shape == (10, N_SVD64_FEATURES)
    assert np.isfinite(feats).all()

    assert feats[3, 8] == 0.0
    if 105 in item_to_row:
        assert feats[4, 15] == 1.0


def test_edge_dr_rankformer_forward_backward_with_zero_history():
    torch.manual_seed(42)
    B, M, H, E = 4, 12, 6, 32
    model = EdgeDRRankFormer(emb_dim=E, n_cats=16, d=48, n_heads=4, n_hist_layers=1, n_cand_layers=2)
    c_emb = torch.randn(B, M, E)
    c_cat = torch.randint(0, 16, (B, M))
    c_f = torch.randn(B, M, 5)
    c_mask = torch.ones(B, M, dtype=torch.bool)
    c_mask[0, -3:] = False
    h_emb = torch.randn(B, H, E)
    h_cat = torch.randint(0, 16, (B, H))
    h_et = torch.randint(0, 4, (B, H))
    h_dt = torch.rand(B, H)
    h_mask = torch.ones(B, H, dtype=torch.bool)
    h_mask[1, :] = False
    u_emb = torch.randn(B, E)
    dom = torch.tensor([1.0, 0.0, 0.0, 1.0])
    tgt = torch.zeros(B, M)
    tgt[:, 0] = 1.0

    c_pos = torch.arange(M).unsqueeze(0).expand(B, -1)
    out = model(
        c_emb=c_emb,
        c_cat=c_cat,
        c_f=c_f,
        c_mask=c_mask,
        h_emb=h_emb,
        h_cat=h_cat,
        h_et=h_et,
        h_dt=h_dt,
        h_mask=h_mask,
        u_emb=u_emb,
        dom_val=dom,
        c_pop=torch.randn(B, M, 10),
        c_moda=torch.randn(B, M, 30),
        c_x2=torch.randn(B, M, 47),
        c_cf=torch.randn(B, M, 18),
        c_hawkes=torch.randn(B, M, 28),
        c_svd64=torch.randn(B, M, 16),
        c_pos=c_pos,
    )
    assert out['scores'].shape == (B, M)
    assert torch.isfinite(out['scores']).all()
    assert torch.isfinite(out['train_scores']).all()
    assert not torch.allclose(out['train_scores'], out['scores'])
    assert torch.isfinite(out['prop_logit']).all()

    loss, prop_l = doubly_robust_ips_listnet_loss(out['train_scores'], tgt, c_mask, dom, out['prop_logit'], c_cat)
    assert torch.isfinite(loss) and torch.isfinite(prop_l)
    loss.backward()

    assert model.edge_enc.net[-1].weight.grad is not None
    assert torch.isfinite(model.edge_enc.net[-1].weight.grad).all()
    assert model.pos_emb.weight.grad is not None
    assert torch.isfinite(model.pos_emb.weight.grad).all()


def test_gbdt_v3_oof_block_and_spec_parser():
    """Verify OOF feature block (raw, z_feed, gap_max, z_cat) and --oof-spec parser."""
    from recipes_0400.v3_0410.train_gbdt_v3_300k import build_oof_feature_block, parse_oof_specs

    code = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    cat = np.array([10, 10, 20, 10, 20, 20], dtype=np.int32)
    sc = np.array([1.0, 3.0, 2.0, -1.0, 0.0, 1.0], dtype=np.float32)
    blk = build_oof_feature_block(code, cat, 2, [sc])
    assert blk.shape == (6, 4)
    assert np.isfinite(blk).all()

    assert blk[1, 2] == 0.0 and blk[0, 2] < 0.0
    assert blk[5, 2] == 0.0 and blk[3, 2] < 0.0

    parsed = parse_oof_specs(['a.pq,b.pq|v.pq|vk4.pq|vk7.pq|voff.pq|t.pq|toff.pq'])
    assert len(parsed['train'][0]) == 2
    assert parsed['val'][0][0].name == 'v.pq'
    assert parsed['test_x2off'][0][0].name == 'toff.pq'


def test_tdft_v3_soft_listnet_kl_zero_at_exact_teacher_and_finite_grad():
    """TDFT soft ListNet KL attains minimum when student == teacher/temp and produces finite gradients."""
    from recipes_0400.v3_0410.tdft_v3 import soft_listnet_kl

    B, M = 3, 12
    torch.manual_seed(0)
    teacher = torch.randn(B, M)
    cm = torch.ones(B, M, dtype=torch.bool)
    cm[1, 8:] = False
    cm[2, :] = False

    s_match = teacher.clone().requires_grad_(True)
    s_rand = torch.randn(B, M, requires_grad=True)
    l_match = soft_listnet_kl(s_match, teacher, cm, temp=1.0)
    l_rand = soft_listnet_kl(s_rand, teacher, cm, temp=1.0)
    assert torch.isfinite(l_match) and torch.isfinite(l_rand)
    assert l_match.item() < l_rand.item()
    l_rand.backward()
    assert torch.isfinite(s_rand.grad).all()
    assert (s_rand.grad[1, 8:] == 0.0).all()
    assert (s_rand.grad[2, :] == 0.0).all()


def test_dup_group_greedy_dedup_and_same_uid_earlier():
    """Greedy near-duplicate dedup preserves rank-1, demotes same-group duplicate, and same-uid is strictly causal."""
    from recipes_0400.v3_0410.dup_group_dedup import (
        apply_greedy_dup_group_dedup,
        compute_same_uid_earlier_mask,
    )

    fid = np.array([1, 2], dtype=np.int64)
    uid = np.array([77, 77], dtype=np.int64)
    ts = np.array([1000, 2000], dtype=np.int64)
    coff = np.array([0, 3, 6], dtype=np.int64)
    item = np.array([100, 101, 102, 100, 103, 104], dtype=np.int64)
    same_u = compute_same_uid_earlier_mask(fid, uid, ts, coff, item)
    assert same_u.tolist() == [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]

    coff1 = np.array([0, 3], dtype=np.int64)
    cat1 = np.array([5, 5, 9], dtype=np.int32)
    f4_1 = np.array([0.500, 0.501, 0.200], dtype=np.float64)
    sc1 = np.array([2.0, 1.9, 1.7], dtype=np.float64)
    out = apply_greedy_dup_group_dedup(
        coff1, cat1, f4_1, sc1, dup_penalty=0.80, tol_f4=0.003, top_k=3, mode='greedy_count'
    )

    assert np.argmax(out) == 0
    assert out[2] > out[1]


def test_graph_snapshots_use_only_past_graph_edges(tmp_path):
    from recipes_0400.v3_0410.causal_bipartite_svd64 import build_causal_svd64_for_store

    for name in ('train', 'val', 'test'):
        path = tmp_path / name
        path.mkdir()
        days = np.array([20702, 20702, 20710, 20710])
        if name != 'train':
            days[:] = 20720
        np.savez(path / 'feeds.npz', user_id=np.arange(1, 5), ts=days * 86400, c_off=np.arange(5), h_off=np.arange(5))
        np.savez(path / 'cand.npz', item=[3, 2, 1, 2], cat=[1] * 4)
        np.savez(path / 'hist.npz', typ=[1] * 4)
        np.save(path / 'hitem.npy', [1, 1, 2, 2] if name == 'train' else [3] * 4)
    build_causal_svd64_for_store(tmp_path, ['train'])
    assert np.load(tmp_path / 'train/svd64_16d.npy')[3, 14] == 0
    assert np.load(tmp_path / 'train/svd64_16d.npy')[2, 14] > 0
    assert np.load(tmp_path / 'val/svd64_16d_k7.npy')[1, 14] == 0
    assert np.load(tmp_path / 'val/svd64_16d_k4.npy')[1, 14] > 0
    assert np.load(tmp_path / 'test/svd64_16d.npy')[0, 14] == 0


def test_graph_recency_uses_head_of_history():
    vectors = np.eye(2, 64, dtype=np.float32)
    f = extract_svd64_features_for_arrays(
        np.array([0, 2]),
        np.array([0, 10]),
        np.array([1, 2]),
        np.array([1, 1]),
        np.array([1] * 5 + [2] * 5),
        np.ones(10, int),
        {1: 0, 2: 1},
        vectors,
        np.ones(2),
        {1, 2},
    )
    assert f[0, 1] > f[1, 1]
    assert f[0, 4] == 1 and f[1, 4] == 0
