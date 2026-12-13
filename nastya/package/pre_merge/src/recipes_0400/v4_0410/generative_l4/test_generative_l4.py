from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from recipes_0400.v4_0410.generative_l4.cfm_dreamrec import ConditionalFlowMatcher
from recipes_0400.v4_0410.generative_l4.rq4_tiger import TigerRQ4Model, fit_rq4_gpu, novel_event_mask


def test_rq4_reduces_residual_energy_monotonically():
    torch.manual_seed(0)
    X = F.normalize(torch.randn(512, 32), dim=-1)
    cbs = fit_rq4_gpu(X, n_levels=4, codebook_size=8, n_iters=8, seed=0)
    assert len(cbs) == 4
    r = X.clone()
    energies = [float((r * r).sum(dim=1).mean())]
    for C in cbs:
        idx = ((C * C).sum(dim=1).unsqueeze(0) - 2.0 * (r @ C.T)).argmin(dim=1)
        r = r - C[idx]
        energies.append(float((r * r).sum(dim=1).mean()))
    assert energies[1] < energies[0] and energies[4] < energies[1]


def test_novel_event_mask_excludes_repeats():
    arr = np.array([10, 20, 10, 30, 20, -1, 40], dtype=np.int32)
    m = novel_event_mask(arr)
    assert m.tolist() == [True, True, False, True, False, False, True]


def test_tiger_causal_mask_and_null_pmi_zero():
    torch.manual_seed(1)
    m = TigerRQ4Model(k_code=16, d_model=32, n_heads=2, n_layers=2, max_len=8)
    m.eval()
    c1 = torch.randint(0, 16, (2, 6, 4))
    c2 = c1.clone()
    c2[:, 5, :] = (c2[:, 5, :] + 1) % 16
    t = torch.zeros(2, 6, dtype=torch.long)
    s = torch.zeros(2, 6, dtype=torch.long)
    pad = torch.zeros(2, 6, dtype=torch.bool)
    h1 = m.encode_history(c1, t, s, pad)
    h2 = m.encode_history(c2, t, s, pad)

    assert torch.allclose(h1[:, :5, :], h2[:, :5, :], atol=1e-5)

    cand = torch.randint(0, 16, (4, 4))
    _, pmi = m.compute_pmi(m.null_ctx.expand(4, -1), cand)
    assert torch.allclose(pmi, torch.zeros_like(pmi), atol=1e-6)


def test_cfm_cfg_llr_zero_on_null_and_ode_unit_norm():
    torch.manual_seed(2)
    m = ConditionalFlowMatcher(emb_dim=32, d_model=48, n_heads=2, n_layers=2, max_len=8)
    m.eval()
    ec = F.normalize(torch.randn(5, 32), dim=-1)
    llr, nmse = m.compute_cfg_llr(ec, m.null_ctx.expand(5, -1), t_levels=(0.2, 0.5, 0.8), n_antithetic_pairs=1)
    assert llr.shape == (5, 3) and nmse.shape == (5, 3)
    assert torch.allclose(llr, torch.zeros_like(llr), atol=1e-6)

    samp = m.sample_multimodal_ode(torch.randn(3, 48), k_samples=4, n_steps=4, cfg_scale=1.5)
    assert samp.shape == (3, 4, 32)
    assert torch.allclose(samp.norm(dim=-1), torch.ones(3, 4), atol=1e-5)
