import numpy as np
import torch

from recipes_0400.v5_omni.omni_arch import OmniRankerV5
from recipes_0400.v5_omni.omni_features import (
    N_OMNI_CTX,
    N_OMNI_FUT,
    compute_omni_ctx_features,
    compute_omni_fut_features,
)


def _make_dummy_batch(B=4, M=24, K=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    cm = torch.ones((B, M), dtype=torch.bool)
    cm[0, 15:] = False
    hm = torch.ones((B, K), dtype=torch.bool)
    hm[1, :] = False
    tgt = torch.zeros((B, M))
    tgt[:, 2] = 1.0
    pos = torch.arange(M, dtype=torch.float32).unsqueeze(0).expand(B, M).clone()
    return {
        'cm': cm,
        'hm': hm,
        'c_has': cm.clone(),
        'h_has': hm.clone(),
        'c_emb': torch.randn((B, M, 128), generator=g),
        'h_emb': torch.randn((B, K, 128), generator=g),
        'u_emb': torch.randn((B, 128), generator=g),
        'c_cat': torch.randint(0, 10, (B, M), generator=g),
        'h_cat': torch.randint(0, 10, (B, K), generator=g),
        'h_type': torch.randint(0, 8, (B, K), generator=g),
        'h_src': torch.randint(0, 12, (B, K), generator=g),
        'c_f': torch.randn((B, M, 5), generator=g),
        'tgt': tgt,
        'pos': pos,
        'pop': torch.randn((B, M, 12), generator=g),
        'x2': torch.randn((B, M, 47), generator=g),
        'cf': torch.randn((B, M, 18), generator=g),
        'moda': torch.randn((B, M, 30), generator=g),
        'v3': torch.randn((B, M, 44), generator=g),
        'omni_ctx': torch.randn((B, M, N_OMNI_CTX), generator=g),
        'omni_fut': torch.randn((B, M, N_OMNI_FUT), generator=g),
        'is_cold': torch.randint(0, 2, (B, M), generator=g).float(),
        'uid0': torch.tensor([0.0, 1.0, 0.0, 0.0]),
        'order_w': torch.tensor([1.0, 0.0, 1.0, 0.5]),
    }


def test_omni_ctx_and_fut_features():
    rng = np.random.default_rng(7)
    ce = rng.standard_normal((10, 128)).astype(np.float32)
    ce /= np.linalg.norm(ce, axis=1, keepdims=True)
    he = rng.standard_normal((6, 128)).astype(np.float32)
    he /= np.linalg.norm(he, axis=1, keepdims=True)
    ue = rng.standard_normal((2, 128)).astype(np.float32)
    ue /= np.linalg.norm(ue, axis=1, keepdims=True)
    ctx = compute_omni_ctx_features(
        ce,
        he,
        ue,
        np.array([0, 6, 10]),
        np.array([0, 6, 6]),
        np.array([1, 1, 2, 2, 1, 2, 3, 3, 3, 4]),
        rng.standard_normal((10, 5)).astype(np.float32),
        np.array([1, 1, 1, 2, 3, 4]),
        np.array([1, 2, 1, 1, 0, 1]),
    )
    assert ctx.shape == (10, N_OMNI_CTX) and np.isfinite(ctx).all()
    assert ctx[0, 15] > 0.0 and ctx[2, 15] == 0.0

    u_e0 = np.zeros(128, dtype=np.float32)
    u_e0[0] = 1.0
    u_e1 = np.zeros(128, dtype=np.float32)
    u_e1[1] = 1.0
    c_uemb = np.stack([u_e0, u_e0, u_e1, u_e1])
    h_uemb = np.stack([u_e0, u_e1, u_e1])
    fut = compute_omni_fut_features(
        c_item=np.array([100, 200, 100, 100]),
        c_ts=np.array([1000, 1000, 2000, 3000]),
        c_f1=np.array([0.5, 0.2, 0.5, 0.5], dtype=np.float32),
        c_f5=np.array([1.0, 0.0, 0.5, 1.5], dtype=np.float32),
        c_uid=np.array([1, 1, 2, 3]),
        h_item=np.array([100, 100, 100]),
        h_ts=np.array([1500, 1600, 2500]),
        h_pos=np.array([0, 0, 10]),
        h_uid=np.array([1, 9, 9]),
        h_type=np.array([1, 1, 2]),
        h_src=np.array([1, 1, 3]),
        c_uemb=c_uemb,
        h_uemb=h_uemb,
    )
    assert fut.shape == (4, N_OMNI_FUT) and np.isfinite(fut).all()
    assert fut[0, 0] == 1.0
    assert fut[0, 4] < 0.0
    assert fut[2, 3] > 0.0
    assert fut[0, 9] == 1.0
    assert np.isclose(fut[0, 10], np.log1p(1.0), atol=1e-3), f'Self-user leak in later_hist_head: {fut[0, 10]}'
    assert np.isclose(fut[0, 11], np.log1p(2.0), atol=1e-3), f'Self-user leak in later_hist_any: {fut[0, 11]}'
    assert np.isclose(fut[0, 12], np.exp(-10.0 / 60.0), atol=1e-3), f'Bad recency_later_hist_head: {fut[0, 12]}'
    assert np.isclose(fut[0, 13], np.log1p(1.0), atol=1e-3), f'Bad later_hist_click11: {fut[0, 13]}'

    assert np.isclose(fut[0, 14], 0.0, atol=1e-3) and np.isclose(fut[0, 15], np.log1p(1.0), atol=1e-3)
    assert np.isclose(fut[2, 14], 1.0 / np.sqrt(2.0), atol=1e-3) and np.isclose(fut[2, 15], np.log1p(2.0), atol=1e-3)


def test_omni_v5_forward_backward_and_cold_invariance():
    torch.manual_seed(42)
    m = OmniRankerV5(d=64, heads=4, n_hist_layers=1, n_cand_layers=2, diff_head=True)
    b = _make_dummy_batch(B=4, M=20, K=12)
    score, order, u_tok = m(b, return_aux=True)
    assert score.shape == (4, 20) and torch.isfinite(score).all()
    assert order.shape == (4, 20) and torch.isfinite(order).all()
    assert (score[0, 15:] == 0).all()

    eb = m.exposure_truncation_bias(b)
    dl = m.diff_aux_loss(b, u_tok)
    loss = (score + eb).pow(2).mean() + order.pow(2).mean() + dl
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f'Bad grad in {name}'

    m.eval()
    with torch.no_grad():
        m0 = OmniRankerV5(d=64, heads=4, n_hist_layers=1, n_cand_layers=2).eval()
        s1 = m0(b)
        b2 = dict(b)
        for k in ('pop', 'x2', 'cf', 'moda', 'v3', 'omni_fut'):
            b2[k] = torch.randn_like(b[k]) * 10.0
        s2 = m0(b2)
        assert torch.allclose(s1, s2, atol=1e-6), 'Cold head leaked warm/future features!'


if __name__ == '__main__':
    test_omni_ctx_and_fut_features()
    test_omni_v5_forward_backward_and_cold_invariance()
    print('ALL OMNI_V5 UNIT TESTS PASSED!')
