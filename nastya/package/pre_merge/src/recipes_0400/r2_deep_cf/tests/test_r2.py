from __future__ import annotations

import numpy as np
import polars as pl

from recipes_0400.common.metrics import verify_submission_frame
from recipes_0400.common.synth_store import build_synthetic_ecosystem
from recipes_0400.r2_deep_cf.behavioral_tables import SimHashColdTwins, orthogonal_procrustes, user_loo_fold
from recipes_0400.r2_deep_cf.train_r2 import run_recipe2


def test_procrustes_exact_orthogonality_and_recovery():
    rng = np.random.default_rng(123)
    A = rng.normal(size=(80, 32)).astype(np.float32)

    U, _, Vt = np.linalg.svd(rng.normal(size=(32, 32)))
    R = (U @ Vt).astype(np.float32)
    B = A @ R
    Q = orthogonal_procrustes(A, B)
    assert np.allclose(Q.T @ Q, np.eye(32), atol=1e-4)
    assert np.allclose(A @ Q, B, atol=1e-4)


def test_simhash_cold_twins_borrowing():
    rng = np.random.default_rng(7)
    warm = rng.normal(size=(50, 128)).astype(np.float32)
    warm /= np.linalg.norm(warm, axis=1, keepdims=True)
    cats = np.arange(50, dtype=np.int32) % 5
    idx = SimHashColdTwins(warm, cats, n_bits=8, n_tables=6, cos_thr=0.97, seed=1)

    q = warm[3:4] + rng.normal(0, 0.01, size=(1, 128)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    got_same = idx.query(q, np.array([cats[3]], dtype=np.int32))
    got_diff = idx.query(q, np.array([(cats[3] + 1) % 5], dtype=np.int32))
    assert got_same[0] == 3
    assert got_diff[0] == -1


def test_user_loo_splits_anonymous_distinctly():
    uid = np.array([0, 0, 0, 0, 0, 0, 0, 0, 500, 500], dtype=np.int64)
    fid = np.arange(1, 11, dtype=np.int64)
    folds = user_loo_fold(uid, fid, n_folds=4)
    assert folds[8] == folds[9]
    assert len(np.unique(folds[:8])) >= 2


def test_recipe2_end_to_end_full_and_primary(tmp_path):
    eco = build_synthetic_ecosystem(
        tmp_path, n_train_stores=2, feeds_per_train_store=36, n_val_feeds=24, n_test_feeds=24, seed=29
    )
    sample = pl.read_parquet(eco['sample_submission'])
    tags = ','.join(eco['train_tags'])

    for mode in ('cf_full', 'cf_primary'):
        out = tmp_path / f'r2_{mode}'
        res = run_recipe2(
            [
                '--data',
                str(eco['data']),
                '--store',
                str(eco['store']),
                '--train-tags',
                tags,
                '--out-dir',
                str(out),
                '--tag',
                f'r2_{mode}_t',
                '--mode',
                mode,
                '--d',
                '64',
                '--heads',
                '4',
                '--enc-layers',
                '1',
                '--dec-layers',
                '2',
                '--cf-dim',
                '16',
                '--cf-min-count',
                '2',
                '--cf-embed-steps',
                '15',
                '--epochs',
                '1',
                '--batch-feeds',
                '16',
                '--max-steps',
                '4',
                '--oof-fold',
                '0',
                '--device',
                'cpu',
            ]
        )
        assert 0.0 < res['val_fresh'] <= 1.0
        assert 0.0 < res['val_k7_priv'] <= 1.0
        assert 'train_oof' in res['exports']
        vstats = verify_submission_frame(pl.read_parquet(res['exports']['test']), sample=sample)
        assert vstats['ties'] == 0 and vstats['sample_exact_match']
