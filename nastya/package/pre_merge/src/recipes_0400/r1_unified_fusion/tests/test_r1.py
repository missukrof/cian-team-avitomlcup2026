from __future__ import annotations

import numpy as np
import polars as pl
import torch

from recipes_0400.common.metrics import count_within_feed_fp32_ties, verify_submission_frame
from recipes_0400.common.synth_store import build_synthetic_ecosystem
from recipes_0400.r1_unified_fusion.causal_cfcand import (
    CausalUserCF,
    N_CF_FEATURES,
    build_causal_cf_for_store,
    load_store_feeds,
)
from recipes_0400.r1_unified_fusion.hist_restore import build_hist_restore_maps
from recipes_0400.r1_unified_fusion.train_r1 import run_recipe1
from recipes_0400.r1_unified_fusion.x2_hist_ext import N_X2_EXT_FEATURES, build_x2_extended_for_store


def test_causal_cf_zero_future_leakage(tmp_path):
    """Prove mathematically that modifying TEST histories NEVER changes VAL or TRAIN CF features!"""
    eco = build_synthetic_ecosystem(
        tmp_path, n_train_stores=2, feeds_per_train_store=40, n_val_feeds=30, n_test_feeds=30, seed=7
    )
    meta1 = build_causal_cf_for_store(eco['store'], eco['train_tags'], out_name='cf_a', device='cpu')
    val_cf_1 = np.load(eco['store'] / 'val' / 'xcand_cf_a.npy').copy()
    tr0_cf_1 = np.load(eco['store'] / eco['train_tags'][0] / 'xcand_cf_a.npy').copy()
    assert val_cf_1.shape[1] == N_CF_FEATURES

    h_test = np.load(eco['store'] / 'test' / 'hitem.npy')
    np.save(eco['store'] / 'test' / 'hitem.npy', np.full_like(h_test, 999999))
    meta2 = build_causal_cf_for_store(eco['store'], eco['train_tags'], out_name='cf_b', device='cpu')
    val_cf_2 = np.load(eco['store'] / 'val' / 'xcand_cf_b.npy')
    tr0_cf_2 = np.load(eco['store'] / eco['train_tags'][0] / 'xcand_cf_b.npy')

    assert np.array_equal(val_cf_1, val_cf_2), 'LEAK: val CF changed when test histories were modified!'
    assert np.array_equal(tr0_cf_1, tr0_cf_2), 'LEAK: train CF changed when test histories were modified!'
    assert meta1['splits']['val']['coverage_k50'] == meta2['splits']['val']['coverage_k50']


def test_x2_ext_and_hist_restore(tmp_path):
    eco = build_synthetic_ecosystem(
        tmp_path, n_train_stores=2, feeds_per_train_store=40, n_val_feeds=30, n_test_feeds=30, seed=11
    )
    rstats = build_hist_restore_maps(eco['store'], eco['train_tags'], tmp_path / 'restore')
    assert rstats['splits']['val']['restored'] > 0
    assert rstats['splits']['test']['restored'] > 0

    xmeta = build_x2_extended_for_store(
        eco['store'], eco['train_tags'], eco['dom_table'], out_name='x2ext', draws=2, device='cpu'
    )
    assert xmeta['n_features'] == N_X2_EXT_FEATURES
    xv = np.load(eco['store'] / 'val' / 'xcand_x2ext.npy')
    assert xv.shape[1] == N_X2_EXT_FEATURES and np.isfinite(xv).all()


def test_recipe1_end_to_end_xdec_and_joint(tmp_path):
    eco = build_synthetic_ecosystem(
        tmp_path, n_train_stores=2, feeds_per_train_store=40, n_val_feeds=32, n_test_feeds=32, seed=19
    )
    sample = pl.read_parquet(eco['sample_submission'])
    tags = ','.join(eco['train_tags'])

    for arch in ('xdec', 'joint'):
        out_dir = tmp_path / f'out_{arch}'
        res = run_recipe1(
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
                str(out_dir),
                '--tag',
                f'r1_{arch}_test',
                '--arch',
                arch,
                '--d',
                '64',
                '--heads',
                '4',
                '--enc-layers',
                '1',
                '--dec-layers',
                '2',
                '--joint-layers',
                '2',
                '--metrics',
                '2',
                '--metric-dim',
                '16',
                '--x2-draws',
                '2',
                '--epochs',
                '1',
                '--batch-feeds',
                '16',
                '--max-steps',
                '4',
                '--warmup',
                '2',
                '--ssl-vt',
                '2',
                '--oof-fold',
                '0',
                '--device',
                'cpu',
            ]
        )
        assert 0.0 < res['val_fresh'] <= 1.0
        assert 0.0 < res['val_k7_priv'] <= 1.0
        assert 0.0 < res['val_k7_x2off'] <= 1.0
        assert 'train_oof' in res['exports']

        test_df = pl.read_parquet(res['exports']['test'])
        vstats = verify_submission_frame(test_df, sample=sample)
        assert vstats['ties'] == 0 and vstats['sample_exact_match']
        val_df = pl.read_parquet(res['exports']['val'])
        assert count_within_feed_fp32_ties(val_df['feed_id'].to_numpy(), val_df['score'].to_numpy()) == 0
