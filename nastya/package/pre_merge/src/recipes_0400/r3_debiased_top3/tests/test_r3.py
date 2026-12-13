from __future__ import annotations

import numpy as np
import polars as pl
import torch

from recipes_0400.common.metrics import verify_submission_frame
from recipes_0400.common.synth_store import build_synthetic_ecosystem
from recipes_0400.r3_debiased_top3.audit_f4 import paired_contrast
from recipes_0400.r3_debiased_top3.detector_v2 import compute_feed_order_features, estimate_p_rand, kish_ess_share
from recipes_0400.r3_debiased_top3.nuisance import (
    DBNExaminationHead,
    ExtendedPositionNuisance,
    click_domain_weights_rd05,
)
from recipes_0400.r3_debiased_top3.train_r3 import run_recipe3


def test_nuisance_zero_init_and_zero_on_random_feeds():
    nuis = ExtendedPositionNuisance(hidden=32)
    B, M = 4, 20
    s_rel = torch.randn(B, M)
    pos = torch.arange(M).unsqueeze(0).expand(B, M).float()
    f4 = torch.rand(B, M)
    valid = torch.ones(B, M, dtype=torch.bool)
    p_rand = torch.tensor([0.0, 0.5, 1.0, 1.0])

    s_obs, bias = nuis(s_rel, pos, f4, valid, p_rand)
    assert torch.allclose(s_obs, s_rel, atol=1e-7)
    assert torch.allclose(bias, torch.zeros_like(bias), atol=1e-7)

    with torch.no_grad():
        nuis.net[-1].weight.fill_(0.5)
        nuis.net[-1].bias.fill_(0.2)
    s_obs2, _ = nuis(s_rel, pos, f4, valid, p_rand)
    assert torch.allclose(s_obs2[2:], s_rel[2:], atol=1e-6)
    assert not torch.allclose(s_obs2[0], s_rel[0], atol=1e-4)


def test_dbn_examination_and_rd05_kish():
    dbn = DBNExaminationHead(hidden=16)
    B, M = 4, 16
    s_rel = torch.randn(B, M, requires_grad=True)
    pos = torch.arange(M).unsqueeze(0).expand(B, M).float() * 2.0
    f4 = torch.rand(B, M)
    tgt = torch.zeros(B, M)
    tgt[:, 3] = 1.0
    valid = torch.ones(B, M, dtype=torch.bool)
    p_rand = torch.tensor([0.05, 0.1, 0.95, 0.98])
    fw = click_domain_weights_rd05(p_rand)
    assert abs(float(fw.mean()) - 1.0) < 1e-5
    loss = dbn.dbn_bce_loss(s_rel, pos, f4, tgt, valid, p_rand, feed_weights=fw)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(s_rel.grad).all()

    p_sim = np.concatenate([np.full(867, 0.05), np.full(133, 0.95)])
    ess = kish_ess_share((0.02 + p_sim) ** 0.5)
    assert 0.55 < ess < 0.85


def test_recipe3_paired_control_debiased_and_dbn(tmp_path):
    eco = build_synthetic_ecosystem(
        tmp_path, n_train_stores=2, feeds_per_train_store=40, n_val_feeds=30, n_test_feeds=30, seed=37
    )
    sample = pl.read_parquet(eco['sample_submission'])
    tags = ','.join(eco['train_tags'])

    results = {}
    for mode in ('control', 'debiased', 'dbn_debiased'):
        res = run_recipe3(
            [
                '--data',
                str(eco['data']),
                '--store',
                str(eco['store']),
                '--dom-table',
                str(eco['dom_table']),
                '--train-tags',
                tags,
                '--out-dir',
                str(tmp_path / f'r3_{mode}'),
                '--tag',
                f'r3_{mode}',
                '--mode',
                mode,
                '--seed',
                '82',
                '--d',
                '64',
                '--heads',
                '4',
                '--enc-layers',
                '1',
                '--dec-layers',
                '2',
                '--x2-draws',
                '2',
                '--epochs',
                '1',
                '--batch-feeds',
                '16',
                '--max-steps',
                '4',
                '--device',
                'cpu',
            ]
        )
        results[mode] = res
        assert 'fresh_lt1h' in res['f4_calibration']
        vstats = verify_submission_frame(pl.read_parquet(res['exports']['test']), sample=sample)
        assert vstats['ties'] == 0 and vstats['sample_exact_match']

    va_c = pl.read_parquet(results['control']['exports']['val'])['score'].to_numpy()
    va_d = pl.read_parquet(results['debiased']['exports']['val'])['score'].to_numpy()
    with np.load(eco['store'] / 'val' / 'feeds.npz') as f:
        M = np.diff(f['c_off'])
    with np.load(eco['store'] / 'val' / 'cand.npz') as c:
        tgt = c['tgt'].astype(np.float64)
    code = np.repeat(np.arange(len(M)), M)
    pc = paired_contrast(code, tgt, va_d, va_c, np.ones(len(M), dtype=np.bool_))
    assert np.isfinite(pc['delta']) and np.isfinite(pc['se'])
