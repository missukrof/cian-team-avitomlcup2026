from __future__ import annotations

import numpy as np
import polars as pl

from recipes_0400.common.metrics import verify_submission_frame
from recipes_0400.common.synth_store import build_synthetic_ecosystem
from recipes_0400.r4_argus_stack.features_argus import GeometryProjector, compute_val_oof_ctr
from recipes_0400.r4_argus_stack.train_r4 import run_recipe4


def test_geometry_projector_orthogonality():
    rng = np.random.default_rng(7)
    emb = rng.normal(size=(400, 128)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    cats = rng.integers(0, 8, size=400)
    proj = GeometryProjector.fit(emb, cats, k_reg=8)

    gram = proj.reg_basis @ proj.reg_basis.T
    assert np.allclose(gram, np.eye(8), atol=1e-4)
    reg_u, ortho_u = proj.decompose(emb[:20], cats[:20])

    assert np.abs(ortho_u @ proj.reg_basis.T).max() < 1e-4


def test_val_oof_ctr_strict_user_isolation():

    items = np.array([100, 100, 200], dtype=np.int64)
    tgt = np.array([1, 1, 0], dtype=np.int8)
    uid = np.array([500, 500], dtype=np.int64)
    fid = np.array([1, 2], dtype=np.int64)
    c_off = np.array([0, 2, 3], dtype=np.int64)
    val_f, test_f = compute_val_oof_ctr(items, tgt, uid, fid, c_off, np.array([100, 200], dtype=np.int64))
    assert np.allclose(val_f[0, 0], 0.25 / 12.0, atol=1e-5)
    assert test_f[0, 0] > val_f[0, 0]


def test_recipe4_end_to_end_catboost_lgbm_tabm(tmp_path):
    eco = build_synthetic_ecosystem(
        tmp_path, n_train_stores=2, feeds_per_train_store=48, n_val_feeds=32, n_test_feeds=32, seed=43
    )
    sample = pl.read_parquet(eco['sample_submission'])
    tags = ','.join(eco['train_tags'])

    res = run_recipe4(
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
            str(tmp_path / 'r4_out'),
            '--tag',
            'r4_test',
            '--cb-iters',
            '25',
            '--lgb-iters',
            '25',
            '--tabm-epochs',
            '1',
            '--tabm-steps',
            '4',
            '--tabm-k',
            '4',
            '--device',
            'cpu',
        ]
    )
    assert res['n_features'] > 40
    for nm in ('catboost', 'lgbm', 'tabm', 'argus_ens'):
        assert 0.0 < res['metrics'][nm]['val'] <= 1.0
        assert 0.0 < res['metrics'][nm]['val_k7'] <= 1.0
        vstats = verify_submission_frame(pl.read_parquet(res['exports'][nm]['test']), sample=sample)
        assert vstats['ties'] == 0 and vstats['sample_exact_match']
