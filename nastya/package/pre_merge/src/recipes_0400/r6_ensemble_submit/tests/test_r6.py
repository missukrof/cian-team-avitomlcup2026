from __future__ import annotations

import json

import numpy as np
import polars as pl

from recipes_0400.common.metrics import break_ties_fp32, verify_submission_frame
from recipes_0400.common.synth_store import build_synthetic_ecosystem
from recipes_0400.r6_ensemble_submit.build_finals import build_final_submissions
from recipes_0400.r6_ensemble_submit.leak_boosters import align_score_distribution, apply_anon_history_overlap


def test_align_score_distribution_preserves_order_and_neural_spacing():
    code = np.array([0, 0, 0, 0], dtype=np.int64)
    rank_only = np.array([1.0, 4.0, 2.0, 3.0])
    neural_ref = np.array([10.0, 2.0, 0.5, -3.0])
    out = align_score_distribution(rank_only, neural_ref, code)

    assert out[1] == 10.0 and out[3] == 2.0 and out[2] == 0.5 and out[0] == -3.0


def test_anon_history_overlap_boosts_only_matched_anonymous_candidates():

    fid = np.array([10, 11], dtype=np.int64)
    uid = np.array([0, 500], dtype=np.int64)
    ts = np.array([100, 200], dtype=np.int64)
    c_off = np.array([0, 3, 5], dtype=np.int64)
    c_items = np.array([777, 999, 888, 1, 2], dtype=np.int64)
    shared = np.arange(1, 22, dtype=np.int64)
    h_items = np.concatenate([shared, shared, np.array([999], dtype=np.int64)])
    h_off = np.array([0, len(shared), len(h_items)], dtype=np.int64)
    base = np.array([1.0, 0.2, 0.5, 1.0, 0.0], dtype=np.float64)

    out, rep = apply_anon_history_overlap(fid, uid, ts, c_off, c_items, h_off, h_items, base, min_shared=20)
    assert rep['linked_feeds'] == 1 and rep['boosted_rows'] == 1
    assert out[1] > out[0]
    assert out[3] == base[3] and out[4] == base[4]


def test_recipe6_end_to_end_dual_finals_and_verifier(tmp_path):
    eco = build_synthetic_ecosystem(
        tmp_path, n_train_stores=1, feeds_per_train_store=20, n_val_feeds=40, n_test_feeds=40, seed=61
    )
    sample = pl.read_parquet(eco['sample_submission'])
    rng = np.random.default_rng(61)

    with np.load(eco['store'] / 'val' / 'feeds.npz') as f:
        va_fid, va_M = f['feed_id'], np.diff(f['c_off'])
    with np.load(eco['store'] / 'val' / 'cand.npz') as c:
        va_item, va_tgt = c['item'], c['tgt'].astype(np.float64)
    va_f_row = np.repeat(va_fid, va_M)

    with np.load(eco['store'] / 'test' / 'feeds.npz') as f:
        te_fid, te_M = f['feed_id'], np.diff(f['c_off'])
    with np.load(eco['store'] / 'test' / 'cand.npz') as c:
        te_item = c['item']
    te_f_row = np.repeat(te_fid, te_M)

    pred_dir = tmp_path / 'preds'
    pred_dir.mkdir()
    manifest = {'families': {}}

    for fam, x2_h, signal_w in (('r1_xdec', True, 1.2), ('r2_cf_primary', False, 1.0), ('r4_argus', False, 0.9)):
        entry = {'x2_heavy': x2_h}
        for rg in ('val_k4', 'val_k7', 'val_k7_x2off'):
            sig = signal_w * (0.4 if (x2_h and rg == 'val_k7_x2off') else 1.0)
            sc = sig * va_tgt + rng.normal(0, 1.0, size=len(va_tgt))
            p = pred_dir / f'{fam}_{rg}.parquet'
            pl.DataFrame(
                {'feed_id': va_f_row, 'item_id': va_item, 'score': break_ties_fp32(va_f_row, va_item, sc)}
            ).write_parquet(p)
            entry[rg] = [str(p)]
        sc_t = rng.normal(0, 1.0, size=len(te_item))
        pt = pred_dir / f'{fam}_test.parquet'
        pl.DataFrame(
            {'feed_id': te_f_row, 'item_id': te_item, 'score': break_ties_fp32(te_f_row, te_item, sc_t)}
        ).write_parquet(pt)
        entry['test'] = [str(pt)]
        manifest['families'][fam] = entry

    man_path = tmp_path / 'manifest.json'
    man_path.write_text(json.dumps(manifest))

    rep = build_final_submissions(
        [
            '--store',
            str(eco['store']),
            '--manifest',
            str(man_path),
            '--sample-submission',
            str(eco['sample_submission']),
            '--out-dir',
            str(tmp_path / 'finals'),
            '--enable-anon-leak',
            '--enable-val-oof-cal',
        ]
    )

    assert rep['judge']['weights_private_shield']['r1_xdec'] <= rep['judge']['weights_balanced']['r1_xdec']
    for key in ('final1_balanced', 'final2_private_shield'):
        sub_df = pl.read_parquet(rep[key]['path'])
        vstats = verify_submission_frame(sub_df, sample=sample)
        assert vstats['ties'] == 0 and vstats['sample_exact_match']
