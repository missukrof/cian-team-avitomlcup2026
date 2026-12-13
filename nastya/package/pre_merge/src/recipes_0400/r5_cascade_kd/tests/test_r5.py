from __future__ import annotations

import numpy as np
import polars as pl
import torch

from recipes_0400.common.metrics import verify_submission_frame
from recipes_0400.common.synth_store import build_synthetic_ecosystem
from recipes_0400.r5_cascade_kd.oof_kd import listwise_kd_loss
from recipes_0400.r5_cascade_kd.top40_reranker import TopKCascadeReranker, merge_top_k_with_tail
from recipes_0400.r5_cascade_kd.train_r5 import run_recipe5


def test_top40_zero_init_and_boundary_safe_merge():
    rr = TopKCascadeReranker(d=64, heads=4, layers=2, n_s1_models=3)
    B, K, L = 2, 10, 8
    b = {
        'cm': torch.ones(B, K, dtype=torch.bool),
        'hm': torch.ones(B, L, dtype=torch.bool),
        'c_emb': torch.randn(B, K, 128),
        'c_has': torch.ones(B, K, dtype=torch.bool),
        'h_emb': torch.randn(B, L, 128),
        'h_has': torch.ones(B, L, dtype=torch.bool),
        'u_emb': torch.randn(B, 128),
        'c_cat': torch.randint(0, 8, (B, K)),
        'h_cat': torch.randint(0, 8, (B, L)),
        'h_typ': torch.randint(1, 5, (B, L)),
        'h_src': torch.randint(1, 5, (B, L)),
        'f': torch.rand(B, K, 5),
        's1_mat': torch.randn(B, K, 3),
        's1_mean': torch.linspace(2.0, 0.0, K).unsqueeze(0).expand(B, K).clone(),
        's1_spread': torch.rand(B, K),
        's1_rank': torch.linspace(0.0, 1.0, K).unsqueeze(0).expand(B, K).clone(),
        'cf_sig': torch.rand(B, K),
    }
    s_out, delta = rr(b)
    assert torch.allclose(delta, torch.zeros_like(delta), atol=1e-6)
    assert torch.allclose(s_out, b['s1_mean'], atol=1e-6)

    full = np.array([10.0, 9.0, 8.0, 5.0, 4.0, 3.0], dtype=np.float64)
    c_off = np.array([0, 6], dtype=np.int64)
    merged = merge_top_k_with_tail(full, c_off, [np.array([0, 1, 2])], [np.array([-2.0, -1.0, 0.0])], margin=0.5)
    assert merged[[0, 1, 2]].min() >= merged[[3, 4, 5]].max() + 0.5 - 1e-9
    assert merged[2] > merged[1] > merged[0]


def test_listwise_kd_zero_when_identical():
    s = torch.randn(4, 12)
    valid = torch.ones(4, 12, dtype=torch.bool)
    assert float(listwise_kd_loss(s, s, valid, temp=1.2)) < 1e-6


def test_recipe5_end_to_end_top40_and_oof_kd(tmp_path):
    eco = build_synthetic_ecosystem(
        tmp_path, n_train_stores=2, feeds_per_train_store=40, n_val_feeds=30, n_test_feeds=30, seed=53
    )
    sample = pl.read_parquet(eco['sample_submission'])
    tags = ','.join(eco['train_tags'])

    res = run_recipe5(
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
            str(tmp_path / 'r5_out'),
            '--tag',
            'r5_test',
            '--mode',
            'both',
            '--top-k',
            '16',
            '--d-top40',
            '64',
            '--layers-top40',
            '2',
            '--d-kd',
            '64',
            '--kd-arch',
            'xdec',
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
    assert res['top40'] is not None and res['oof_kd'] is not None
    assert 0.0 < res['top40']['metrics']['val'] <= 1.0
    assert 0.0 < res['oof_kd']['val_k7_priv'] <= 1.0
    for path in (res['top40']['exports']['test'], res['oof_kd']['exports']['test']):
        vstats = verify_submission_frame(pl.read_parquet(path), sample=sample)
        assert vstats['ties'] == 0 and vstats['sample_exact_match']
