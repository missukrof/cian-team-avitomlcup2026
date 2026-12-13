from __future__ import annotations

import numpy as np
import pytest
import torch

from recipes_0400.v4_0410.apex_ranker_v4 import (
    ApexRankerV4,
    exact_lambdarank_loss,
    ncl_correlation_penalty,
    safe_asinh_norm,
)
from recipes_0400.v4_0410.tdft_v4 import dual_temp_listnet_kl
from recipes_0400.v4_0410.train_v4 import apply_test_shift_augmentation, wsd_lr_and_aux


def _make_batch(B: int = 2, M: int = 10, H: int = 8, v3_dim: int = 44):
    torch.manual_seed(17)
    b = {
        'cm': torch.ones(B, M, dtype=torch.bool),
        'hm': torch.ones(B, H, dtype=torch.bool),
        'c_emb': torch.randn(B, M, 128),
        'c_has': torch.ones(B, M, dtype=torch.bool),
        'h_emb': torch.randn(B, H, 128),
        'h_has': torch.ones(B, H, dtype=torch.bool),
        'u_emb': torch.randn(B, 128),
        'c_cat': torch.randint(0, 16, (B, M)),
        'h_cat': torch.randint(0, 16, (B, H)),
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
        'moda': torch.randn(B, M, 30),
        'v3': torch.randn(B, M, v3_dim) * 30.0,
    }
    b['tgt'][:, 0] = 1.0
    b['cm'][1, 8:] = False
    b['hm'][1, :] = False
    b['h_has'][1, :] = False
    return b


def test_apex_ranker_v4_permutation_equivariance_and_extreme_tails():
    """ApexRankerV4 must be strictly permutation-equivariant over candidates and handle H==0 + extreme v3 values."""
    b = _make_batch(B=2, M=10, H=8, v3_dim=44)
    model = ApexRankerV4(
        d=64, heads=4, n_hist_layers=1, n_main_layers=2, retr_k=4, dropout=0.0, v3_dim=44, pal_pos_bias=True
    ).eval()

    with torch.no_grad():
        sc1 = model(b, return_aux=False)
    assert sc1.shape == (2, 10) and torch.isfinite(sc1).all()

    perm = torch.tensor([4, 1, 9, 0, 7, 2, 8, 5, 3, 6])
    bp = dict(b)
    for k in ('cm', 'c_emb', 'c_has', 'c_cat', 'f', 'tgt', 'pos', 'pop', 'x2', 'cf', 'moda', 'v3'):
        t = b[k].clone()
        t[0] = t[0, perm]
        bp[k] = t

    with torch.no_grad():
        sc2 = model(bp, return_aux=False)
    assert torch.allclose(sc2[0], sc1[0, perm], atol=1e-4)

    z = safe_asinh_norm(torch.tensor([-1e6, -50.0, 0.0, 50.0, 1e6, float('nan')]))
    assert torch.isfinite(z).all() and z.abs().max() <= 6.0


def test_apex_ranker_v4_full_losses_ncl_boosting_and_backward():
    """Verify forward/backward of ApexRankerV4 with LambdaRank + NCL + SSL + future_x2 + PAL."""
    b = _make_batch(B=2, M=10, H=8, v3_dim=44)
    model = ApexRankerV4(
        d=64, heads=4, n_hist_layers=1, n_main_layers=2, retr_k=4, dropout=0.05, v3_dim=44, pal_pos_bias=True
    )

    sc, order = model(b, return_aux=True)
    exam = model.pal_exam_bias(b)
    assert torch.allclose(exam, torch.zeros_like(exam))

    fw = torch.tensor([1.5, 0.8])
    l_lam = exact_lambdarank_loss(sc + exam, b['tgt'], b['cm'], feed_weight=fw)
    ref = sc.detach() + 0.01 * torch.randn_like(sc)
    l_ncl = ncl_correlation_penalty(sc, ref, b['cm'], corr_floor=0.82)
    l_ssl = model.ssl_loss(b)
    l_fx2 = model.future_x2_loss(b)
    assert l_ncl.item() > 0.0
    assert torch.isfinite(l_lam) and torch.isfinite(l_ssl) and torch.isfinite(l_fx2)

    loss = l_lam + 0.5 * l_ncl + 0.5 * l_ssl + 0.25 * l_fx2 + 0.1 * order[b['cm']].mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)


def test_wsd_schedule_test_shift_aug_and_dual_temp_kl():
    """Verify WSD cooldown decays both LR and aux_scale, cand_drop never drops clicks, and dual-temp KL works."""
    lr0, aux0 = wsd_lr_and_aux(0, 1000, 1e-3, warmup=100, cool_share=0.20)
    lr_mid, aux_mid = wsd_lr_and_aux(500, 1000, 1e-3, warmup=100, cool_share=0.20)
    lr_end, aux_end = wsd_lr_and_aux(1000, 1000, 1e-3, warmup=100, cool_share=0.20)
    assert lr0 < lr_mid and aux_mid == 1.0
    assert lr_end < 0.05 * lr_mid and abs(aux_end - 0.15) < 1e-6

    b = _make_batch(B=4, M=12, H=10, v3_dim=44)
    b['tgt'][:, 0] = 1.0
    b_aug = apply_test_shift_augmentation(b, cand_drop=0.80, hist_cut=1.0)

    assert b_aug['cm'][:, 0].all()
    assert (b_aug['cm'].sum(dim=1) >= 2).all()

    teacher = torch.randn(4, 12)
    s_same = teacher.clone().requires_grad_(True)
    s_other = torch.randn(4, 12, requires_grad=True)
    assert (
        dual_temp_listnet_kl(s_same, teacher, b['cm']).item() < dual_temp_listnet_kl(s_other, teacher, b['cm']).item()
    )


def test_full_gain_loss_weights_and_padding():
    from recipes_0400.v4_0410.apex_ranker_v4 import gain_list_loss

    x = torch.tensor([[0.0, 0.0, 0.0, 1.0]], requires_grad=True)
    y = torch.tensor([[1.0, 1.0, 0.0, 1.0]])
    mask = torch.tensor([[True, True, True, False]])
    value = gain_list_loss(x, y, mask)
    assert np.isclose(value.item(), 2 * np.log(3) / (1 + 1 / np.log2(3)))
    value.backward()
    assert x.grad[0, 3] == 0 and x.grad[0, 2] > 0
    assert gain_list_loss(x, y * 0, mask) == 0


def test_apex_v4_sfr_strictly_ignores_all_train_stats():
    torch.manual_seed(0)
    m = ApexRankerV4(d=64, heads=4, n_hist_layers=1, n_main_layers=1, v3_dim=44, sfr=True).eval()
    b1 = _make_batch()
    b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b1.items()}
    for k in ('pop', 'x2', 'cf', 'moda', 'v3'):
        b2[k] = torch.randn_like(b2[k]) * 100.0
    with torch.no_grad():
        s1 = m(b1)
        s2 = m(b2)
    assert torch.allclose(s1, s2, atol=1e-6), 'SFR mode must strictly ignore all wide train stats!'


def test_apex_v4_diff_head_grads_and_zero_eval_overhead():
    torch.manual_seed(1)
    m = ApexRankerV4(d=64, heads=4, n_hist_layers=1, n_main_layers=1, v3_dim=44, diff_head=True).train()
    b = _make_batch()
    _ = m(b, return_aux=True)
    loss = m.diff_aux_loss(b)
    assert torch.isfinite(loss) and loss.item() > 0
    loss.backward()

    assert m.h_proj.weight.grad is not None and m.h_proj.weight.grad.abs().sum().item() > 0
    assert m.head[0].weight.grad is None

    m.eval()
    with torch.no_grad():
        _ = m(b)
    assert m._last_u_tok is None
