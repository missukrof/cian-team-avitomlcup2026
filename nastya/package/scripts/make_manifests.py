#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


MB = 'pre_merge/main_branch/hack'
BS = 'pre_merge/best-solution'
W = 'weights/pre_merge'
SRC = 'pre_merge/src'
V8 = 'pre_merge/src/avito_ranker_v8'
WEIGHTS = [
    (
        'pre_merge',
        'b96_members',
        'e7v3_s29',
        '29',
        f'{V8}/scripts/run_e4.sh e7v3',
        f'{W}/main_branch_members/h100_2026-11-21/e7v3/model_e7v3_s29.pt',
        f'{MB}/h100_2026-11-21/e7v3/e5_e7v3_s29_val.parquet',
        f'{MB}/h100_2026-11-21/e7v3/e5_e7v3_s29_test.parquet',
        '',
    ),
    (
        'pre_merge',
        'b96_members',
        's9_s60',
        '60',
        f'{V8}/scripts/run_e4.sh s9',
        f'{W}/main_branch_members/s9_results_2026-11-21/x/model_s9_s60.pt',
        f'{MB}/s9_results_2026-11-21/x/e4_s9_s60_val.parquet',
        f'{MB}/s9_results_2026-11-21/x/e4_s9_s60_test.parquet',
        '',
    ),
    (
        'pre_merge',
        'b96_members',
        'e7_dro_s52',
        '52',
        f'{V8}/scripts/run_e4.sh e7_dro',
        f'{W}/main_branch_members/m3_results_2026-11-22/x/model_e7_dro_s52.pt',
        f'{MB}/m3_results_2026-11-22/x/e4_e7_dro_s52_val.parquet',
        f'{MB}/m3_results_2026-11-22/x/e4_e7_dro_s52_test.parquet',
        '',
    ),
    (
        'pre_merge',
        'b96_members',
        'e9_s29',
        '29',
        f'{V8}/scripts/run_e4.sh e9',
        f'{W}/main_branch_members/e9_results_2026-11-24/x/model_e9_s29.pt',
        f'{MB}/e9_results_2026-11-24/x/e5j_e9_s29_val.parquet',
        f'{MB}/e9_results_2026-11-24/x/e5j_e9_s29_test.parquet',
        '',
    ),
    (
        'pre_merge',
        'form89_Z6',
        'stats_calibrated_g1p5_s50',
        '50',
        f'{V8}/scripts/run_e4.sh',
        f'{W}/main_branch_members/h100_2026-11-21/g1/model_stats_calibrated_g1p5_s50.pt',
        f'{MB}/h100_2026-11-21/g1/e4_stats_calibrated_g1p5_s50_val.parquet',
        f'{MB}/h100_2026-11-21/g1/e4_stats_calibrated_g1p5_s50_test.parquet',
        '',
    ),
    (
        'pre_merge',
        'form89_Z6',
        'e5_gate_s26',
        '26',
        f'{V8}/scripts/run_e4.sh e5_gate',
        f'{W}/main_branch_members/a100_e5_2026-11-21/x/model_e5_gate_s26.pt',
        f'{MB}/a100_e5_2026-11-21/x/e5_e5_gate_s26_val.parquet',
        f'{MB}/a100_e5_2026-11-21/x/e5_e5_gate_s26_test.parquet',
        '',
    ),
    (
        'pre_merge',
        'form89_Z6',
        'e7v2_s28',
        '28',
        f'{V8}/scripts/run_e4.sh e7v2',
        f'{W}/main_branch_members/h100_2026-11-21/e7v2/model_e7v2_s28.pt',
        f'{MB}/h100_2026-11-21/e7v2/e5_e7v2_s28_val.parquet',
        f'{MB}/h100_2026-11-21/e7v2/e5_e7v2_s28_test.parquet',
        '',
    ),
    (
        'pre_merge',
        'form89_Z6',
        'joint_free_p5_s42',
        '42',
        f'{V8}/scripts/run_jx_a100.sh',
        f'{W}/main_branch_members/h100_2026-11-21/jxp5/model_joint_free_p5_s42.pt',
        f'{MB}/h100_2026-11-21/jxp5/jx_joint_free_p5_s42_val.parquet',
        f'{MB}/h100_2026-11-21/jxp5/jx_joint_free_p5_s42_test.parquet',
        '',
    ),
    (
        'pre_merge',
        'form89_Z6',
        'stats_calibrated_mw_s33',
        '33',
        f'{V8}/scripts/run_e4.sh',
        f'{W}/main_branch_members/a100_day_2026-11-21/mw/model_stats_calibrated_mw_s33.pt',
        f'{MB}/a100_day_2026-11-21/mw/e4_stats_calibrated_mw_s33_val.parquet',
        f'{MB}/a100_day_2026-11-21/mw/e4_stats_calibrated_mw_s33_test.parquet',
        '',
    ),
    (
        'pre_merge',
        'form89_Z6',
        'stats_calibrated_age_b_s25',
        '25',
        f'{V8}/scripts/run_e4.sh stats_calibrated_age_b',
        f'{W}/main_branch_members/a100_day_2026-11-21/age/model_stats_calibrated_age_b_s25.pt',
        f'{MB}/a100_day_2026-11-21/age/e4_stats_calibrated_age_b_s25_val.parquet',
        f'{MB}/a100_day_2026-11-21/age/e4_stats_calibrated_age_b_s25_test.parquet',
        '',
    ),
    (
        'pre_merge',
        'fm_layer',
        'fm_A',
        '0',
        f'{SRC}/avito_ranker/avito_ranker/future_model.py (avito-ranker fm-train)',
        f'{MB}/avito-ranker/artifacts/future_model/fm_A.txt',
        f'{MB}/avito-ranker/artifacts/future_model/fm_val_test.parquet',
        f'{MB}/avito-ranker/artifacts/future_model/fm_test.parquet',
        '',
    ),
    (
        'pre_merge',
        'fm_layer',
        'fm_B',
        '0',
        f'{SRC}/avito_ranker/avito_ranker/future_model.py (avito-ranker fm-train)',
        f'{MB}/avito-ranker/artifacts/future_model/fm_B.txt',
        f'{MB}/avito-ranker/artifacts/future_model/fm_val_test.parquet',
        f'{MB}/avito-ranker/artifacts/future_model/fm_test.parquet',
        '',
    ),
    (
        'pre_merge',
        'final6_member',
        'e10j80',
        '80',
        f'{BS}/training/main-branch/e10/run_e10.sh',
        f'{W}/main_branch_members/e10_results/x/model_e10_s80.pt',
        f'{BS}/inputs/scores/e10j80/e10j80_val.parquet',
        f'{BS}/inputs/scores/e10j80/e10j80_test.parquet',
        '',
    ),
    (
        'pre_merge',
        'final6_member',
        'e11j82',
        '82',
        f'{BS}/training/main-branch/e11/run_e11.sh',
        '',
        f'{BS}/inputs/scores/e11j82/e11j82_val.parquet',
        f'{BS}/inputs/scores/e11j82/e11j82_test.parquet',
        'LOST (trained on Colab; only scores and result json kept)',
    ),
    (
        'pre_merge',
        'final6_member',
        'e5_ns_T1 (base e8_s80)',
        '80',
        f'{BS}/training/alt-branch/e8ns/tdft.py',
        f'{W}/main_branch_members/e8_results_2026-11-24/x/model_e8_s80.pt',
        f'{BS}/inputs/scores/e5_ns_T1/e5_ns_T1_val.parquet',
        f'{BS}/inputs/scores/e5_ns_T1/e5_ns_T1_test.parquet',
        'BASE_ONLY (3 fold models of the label-free fine-tune not saved)',
    ),
    (
        'pre_merge',
        'final6_member',
        'ln_t1',
        '951',
        f'{SRC}/ln/train.py',
        f'{W}/ln/t1/final.pt',
        f'{BS}/inputs/scores/ln_all6/ln_all6_val.parquet',
        f'{BS}/inputs/scores/ln_all6/ln_all6_test.parquet',
        'member of ln_all6 (mean z of 6 nets)',
    ),
    (
        'pre_merge',
        'final6_member',
        'ln_t2',
        '952',
        f'{SRC}/ln/train.py',
        f'{W}/ln/t2/final.pt',
        f'{BS}/inputs/scores/ln_all6/ln_all6_val.parquet',
        f'{BS}/inputs/scores/ln_all6/ln_all6_test.parquet',
        'member of ln_all6',
    ),
    (
        'pre_merge',
        'final6_member',
        'ln_t3',
        '953',
        f'{SRC}/ln/train.py',
        f'{W}/ln/t3/final.pt',
        f'{BS}/inputs/scores/ln_all6/ln_all6_val.parquet',
        f'{BS}/inputs/scores/ln_all6/ln_all6_test.parquet',
        'member of ln_all6',
    ),
    (
        'pre_merge',
        'final6_member',
        'ln_s1',
        '961',
        f'{SRC}/ln/train.py',
        f'{W}/ln/s1/final.pt',
        f'{BS}/inputs/scores/ln_all6/ln_all6_val.parquet',
        f'{BS}/inputs/scores/ln_all6/ln_all6_test.parquet',
        'member of ln_all6 (KD 0.5 to mean t1-t3)',
    ),
    (
        'pre_merge',
        'final6_member',
        'ln_s2',
        '962',
        f'{SRC}/ln/train.py',
        f'{W}/ln/s2/final.pt',
        f'{BS}/inputs/scores/ln_all6/ln_all6_val.parquet',
        f'{BS}/inputs/scores/ln_all6/ln_all6_test.parquet',
        'member of ln_all6',
    ),
    (
        'pre_merge',
        'final6_member',
        'ln_s3',
        '963',
        f'{SRC}/ln/train.py',
        f'{W}/ln/s3/final.pt',
        f'{BS}/inputs/scores/ln_all6/ln_all6_val.parquet',
        f'{BS}/inputs/scores/ln_all6/ln_all6_test.parquet',
        'member of ln_all6',
    ),
    (
        'pre_merge',
        'final6_member',
        'f5t2',
        '0',
        f'{BS}/training/alt-branch/f5t2/train_f5t2.py',
        '',
        f'{BS}/inputs/scores/f5t2/f5t2_val.parquet',
        f'{BS}/inputs/scores/f5t2/f5t2_test.parquet',
        'LOST (LightGBM boosters not saved; retrain ~9 min CPU from train)',
    ),
    (
        'pre_merge',
        'final6_member',
        'r1_joint_s82',
        '82',
        f'{SRC}/recipes_0400/r1_unified_fusion/train_r1.py',
        'post_merge/model_library/avito_models_nastya/r1_joint_s82/best_r1_joint_s82.pt',
        f'{BS}/inputs/scores/r1_joint_s82/r1_joint_s82_val.parquet',
        f'{BS}/inputs/scores/r1_joint_s82/r1_joint_s82_test.parquet',
        '',
    ),
    (
        'pre_merge',
        'final6_member',
        'r1_xdec_s82',
        '82',
        f'{SRC}/recipes_0400/r1_unified_fusion/train_r1.py',
        '',
        f'{BS}/inputs/scores/r1_xdec_s82/r1_xdec_s82_val.parquet',
        f'{BS}/inputs/scores/r1_xdec_s82/r1_xdec_s82_test.parquet',
        'LOST (only result json on Drive run_r1_xdec_s82)',
    ),
    (
        'pre_merge',
        'final6_member',
        'r2_cf_full_s82',
        '82',
        f'{SRC}/recipes_0400/r2_deep_cf/train_r2.py',
        f'{W}/recipes/run_r2_cf_full_s82/best_r2_cf_full_s82.pt',
        f'{BS}/inputs/scores/r2_cf_full_s82/r2_cf_full_s82_val.parquet',
        f'{BS}/inputs/scores/r2_cf_full_s82/r2_cf_full_s82_test.parquet',
        '',
    ),
    (
        'pre_merge',
        'final6_member',
        'r3_debiased_s82',
        '82',
        f'{SRC}/recipes_0400/r3_debiased_top3/train_r3.py',
        f'{W}/recipes/run_r3_debiased_s82/best_r3_debiased_s82.pt',
        f'{BS}/inputs/scores/r3_debiased_s82/r3_debiased_s82_val.parquet',
        f'{BS}/inputs/scores/r3_debiased_s82/r3_debiased_s82_test.parquet',
        '',
    ),
    (
        'pre_merge',
        'final6_member',
        'joint_v2_s82',
        '82',
        f'{SRC}/recipes_0400/v2_0406/train_v2.py',
        f'{W}/recipes/run_joint_v2_s82_best80k/best_joint_v2_s82.pt',
        f'{BS}/inputs/scores/joint_v2_s82/joint_v2_s82_val.parquet',
        f'{BS}/inputs/scores/joint_v2_s82/joint_v2_s82_test.parquet',
        '',
    ),
    (
        'pre_merge',
        'final6_member',
        'joint_v2_s83',
        '83',
        f'{SRC}/recipes_0400/v2_0406/train_v2.py',
        f'{W}/recipes/run_joint_v2_s83/best_joint_v2_s83.pt',
        f'{BS}/inputs/scores/joint_v2_s83/joint_v2_s83_val.parquet',
        f'{BS}/inputs/scores/joint_v2_s83/joint_v2_s83_test.parquet',
        '',
    ),
    (
        'pre_merge',
        'final6_member',
        'xdec_v2_s82',
        '82',
        f'{SRC}/recipes_0400/v2_0406/train_v2.py',
        f'{W}/recipes/run_xdec_v2_s82/best_xdec_v2_s82.pt',
        f'{BS}/inputs/scores/xdec_v2_s82/xdec_v2_s82_val.parquet',
        f'{BS}/inputs/scores/xdec_v2_s82/xdec_v2_s82_test.parquet',
        '',
    ),
    (
        'pre_merge',
        'final6_member',
        'hstu_rf_s82',
        '82',
        f'{SRC}/recipes_0400/v2_0406/train_v2.py',
        f'{W}/recipes/run_hstu_rf_s82/best_hstu_rf_s82.pt',
        f'{BS}/inputs/scores/hstu_rf_s82/hstu_rf_s82_val.parquet',
        f'{BS}/inputs/scores/hstu_rf_s82/hstu_rf_s82_test.parquet',
        '',
    ),
    (
        'pre_merge',
        'final6_member',
        'hstu_rf_s83',
        '83',
        f'{SRC}/recipes_0400/v2_0406/train_v2.py',
        f'{W}/recipes/run_hstu_rf_s83/best_hstu_rf_s83.pt',
        f'{BS}/inputs/scores/hstu_rf_s83/hstu_rf_s83_val.parquet',
        f'{BS}/inputs/scores/hstu_rf_s83/hstu_rf_s83_test.parquet',
        '',
    ),
    (
        'pre_merge',
        'stacker',
        'final6 ResidualGateNet (5 folds)',
        '82+fold',
        f'{BS}/src/stacker/build_final6.py',
        '',
        f'{BS}/outputs/final6.parquet',
        f'{BS}/outputs/final6.parquet',
        'WEIGHTS_IN_JSON (w_glob / w_seg per fold: model_submissions/post_merge/team_delivery/weights.json; final6_audit.json)',
    ),
    (
        'post_merge',
        'model_library',
        'maxnet_mxA_d384_s4101',
        '4101',
        'post_merge/model_library/avito_models_nastya/code/maxnet_code.zip (src/maxnet.py)',
        'post_merge/model_library/avito_models_nastya/maxnet_mxA_d384_s4101/pre.pt',
        'post_merge/model_library/avito_models_nastya/maxnet_mxA_d384_s4101/maxnet_mxA_d384_s4101_val.parquet',
        'post_merge/model_library/avito_models_nastya/maxnet_mxA_d384_s4101/maxnet_mxA_d384_s4101_test.parquet',
        'not in the final',
    ),
    (
        'post_merge',
        'model_library',
        'maxnet_mxB_gru_d384_s4102',
        '4102',
        'post_merge/model_library/avito_models_nastya/code/maxnet_code.zip (src/maxnet.py)',
        'post_merge/model_library/avito_models_nastya/maxnet_mxB_gru_d384_s4102/pre.pt',
        'post_merge/model_library/avito_models_nastya/maxnet_mxB_gru_d384_s4102/maxnet_mxB_gru_d384_s4102_val.parquet',
        'post_merge/model_library/avito_models_nastya/maxnet_mxB_gru_d384_s4102/maxnet_mxB_gru_d384_s4102_test.parquet',
        'not in the final',
    ),
    (
        'post_merge',
        'model_library',
        'maxnet_mxC_ab40_c4_d384_s4103',
        '4103',
        'post_merge/model_library/avito_models_nastya/code/maxnet_code.zip (src/maxnet.py)',
        'post_merge/model_library/avito_models_nastya/maxnet_mxC_ab40_c4_d384_s4103/pre.pt',
        'post_merge/model_library/avito_models_nastya/maxnet_mxC_ab40_c4_d384_s4103/maxnet_mxC_ab40_c4_d384_s4103_val.parquet',
        'post_merge/model_library/avito_models_nastya/maxnet_mxC_ab40_c4_d384_s4103/maxnet_mxC_ab40_c4_d384_s4103_test.parquet',
        'not in the final',
    ),
    (
        'post_merge',
        'model_library',
        'joint_v2_s84',
        '84',
        f'{SRC}/recipes_0400/v2_0406/train_v2.py',
        'post_merge/model_library/avito_models_nastya/joint_v2_s84/best_joint_v2_s84.pt',
        'post_merge/model_library/avito_models_nastya/joint_v2_s84/joint_v2_s84_val.parquet',
        'post_merge/model_library/avito_models_nastya/joint_v2_s84/joint_v2_s84_test.parquet',
        'not in the final',
    ),
    (
        'post_merge',
        'model_library',
        'long_m100_joint_v2_s84',
        '84',
        'pre_merge/src/recipes_0400/v3_0410/rand_long_ft.py',
        'post_merge/model_library/avito_models_nastya/long_m100_joint_v2_s84/best_long_m100_joint_v2_s84.pt',
        'post_merge/model_library/avito_models_nastya/long_m100_joint_v2_s84/long_m100_joint_v2_s84_val.parquet',
        'post_merge/model_library/avito_models_nastya/long_m100_joint_v2_s84/long_m100_joint_v2_s84_test.parquet',
        'not in the final',
    ),
    (
        'post_merge',
        'model_library',
        'rand_ft_joint_v2_s84',
        '84',
        'pre_merge/src/recipes_0400/v3_0410/rand_long_ft.py',
        'post_merge/model_library/avito_models_nastya/rand_ft_joint_v2_s84/best_rand_ft_joint_v2_s84.pt',
        'post_merge/model_library/avito_models_nastya/rand_ft_joint_v2_s84/rand_ft_joint_v2_s84_val.parquet',
        'post_merge/model_library/avito_models_nastya/rand_ft_joint_v2_s84/rand_ft_joint_v2_s84_test.parquet',
        'not in the final',
    ),
    (
        'post_merge',
        'model_library',
        'tdft_joint_v2_s84 / tdft_joint_v3_pal_s85 / tdft_xdec_v3_pal_s85',
        '84/85',
        'pre_merge/src/recipes_0400/v4_0410/tdft_v4.py',
        '',
        'post_merge/model_library/avito_models_nastya/tdft_joint_v2_s84/tdft_joint_v2_s84_val.parquet',
        'post_merge/model_library/avito_models_nastya/tdft_joint_v2_s84/tdft_joint_v2_s84_test.parquet',
        'LOST by design (4 fold models of the label-free TDFT not saved)',
    ),
    (
        'post_merge',
        'research_prism',
        'bbridge_model (BehaviorBridge T_theta)',
        '0',
        'research/prism/prism_phase0/code/module4_behavior_bridge.py',
        'research/prism/prism_phase0/behavior_bridge/bbridge_model.pt',
        'research/prism/prism_phase0/bundle/prism_phase0_70d_val.npy',
        'research/prism/prism_phase0/bundle/prism_phase0_70d_test.npy',
        'research, not in the final',
    ),
]


SUBS = [
    ('cand_probe_family_pool_2026_11_20', '2026-11-20', 0.3941049562874248, '#83'),
    ('cand_83_c_short_2026_11_20', '2026-11-20', 0.39438929577647863, '#84'),
    ('cand_84_short_free_f3_2026_11_20', '2026-11-20', 0.39434966651328285, '#85'),
    ('cand_84_combo_k3_2026_11_20', '2026-11-20', 0.39451530289606374, '#86'),
    ('cand_86_lib2_2026_11_20', '2026-11-20', 0.3944412372994401, '#87'),
    ('cand_lib3_v0_2026_11_21', '2026-11-21', 0.3949537330209946, '#88'),
    ('cand_lib4_j1_2026_11_21', '2026-11-21', 0.3949699857675585, '#89'),
    ('cand_probe0_m7_2026_11_21', '2026-11-21', 0.3945226247626191, '#90'),
    ('cand_zf0_h50_2026_11_22', '2026-11-22', 0.3954215093780952, '#91'),
    ('cand_probe1_q3_2026_11_22', '2026-11-22', 0.3964217662289032, '#92'),
    ('cand_zf4_mdro_2026_11_22', '2026-11-22', 0.39619165226282377, '#93'),
    ('cand_zf5_fgj_2026_11_23', '2026-11-23', 0.39623130589240674, '#94'),
    ('cand_zf4_pe9j_2026_11_24', '2026-11-24', 0.39677243602803525, '#95'),
    ('cand_zf4_d75_2026_11_24', '2026-11-24', 0.39693556999290025, '#96 = ensemble #96, input b96 of the stacker'),
    ('cand_zf18_lwar1em1_2026_11_24', '2026-11-24', 0.39691841598113875, '#97'),
    ('cand_zf17pp_MAat75_2026_11_24', '2026-11-24', 0.3971223032132272, '#98 (Public probe)'),
    ('cand_zfv_FOat75_2026_11_25', '2026-11-25', 0.3969433269361348, '#99 (Public probe)'),
    ('alt03_base96_cohist', '2026-11-24', 0.39668277590827483, 'alt03'),
    ('alt04_base96_f5t2', '2026-11-25', 0.3973205566343832, 'alt04'),
    ('alt08_base96_f5pos_avg_domclick_valclick', '2026-11-25', 0.3969827709484665, 'alt08'),
    ('alt05_base96_f5pos', '2026-11-25', 0.3974112932560294, 'alt05'),
    ('cand_alt05_fmt_2026_11_26', '2026-11-26', 0.3972917207435488, 'alt05 + FM-T'),
    ('cand_alt05_ed10_2026_11_26', '2026-11-26', 0.3970822981790063, 'alt05 + edits layer'),
    ('alt09_alt05_e10j05', '2026-11-26', 0.3977086230443216, 'alt09'),
    ('alt10_alt09_e11jlong20', '2026-11-26', 0.39790992508660195, 'alt10 (base of final4 / final6)'),
    ('alt11_alt10_skipmem075', '2026-11-27', 0.3978571385044698, 'alt11'),
    ('alt12_alt10_lnpool4_g02', '2026-11-27', 0.39786401756907736, 'alt12'),
    ('alt13_alt10_ma75pub', '2026-11-28', 0.3975926911562999, 'alt13 (Public probe)'),
    ('alt14_alt10_segbest', '2026-11-28', 0.39775755237423194, 'alt14'),
    ('alt15_alt10_lnall6_w03', '2026-11-28', 0.39757111719915034, 'alt15'),
    ('alt16_alt10_e11xadj02', '2026-11-30', 0.3978918734685527, 'alt16 (Public probe of X2)'),
    ('final2_private_shield', '2026-12-02', 0.3978553401319251, 'recipe 6 Private-Shield'),
    ('final3_seg_alt9_ln_r1', '2026-12-02', 0.3976232215354555, 'seg_v2_ln_only'),
    ('final4_alt10_r1_verified', '2026-12-02', 0.3984516613048593, 'final4 = alt10 + segment-weighted r1_joint'),
    ('final5_v2_prelim', '2026-12-04', 0.39795097232350995, 'preliminary v2 blend (no build code kept)'),
    ('final6_v2_record_verified', '2026-12-04', 0.39924180995091135, 'final6 stacker (best solo)'),
    ('final7_v3_record_verified', '2026-12-04', 0.39901056576905986, 'final7'),
    ('final6_sp_dedup_verified', '2026-12-04', 0.3989133776123589, 'final6 + near-dup dedup'),
    ('final8_bag_coh_skm', '2026-12-05', 0.3990203086985185, 'final8 bag of stackers'),
    ('final6_anonlink', '2026-12-05', 0.39924180995091135, 'final6 + anonlink (best Public)'),
    ('final10_dec6_champion_verified', '2026-12-06', 0.3992025604877439, 'final6 + EASE layers'),
    ('final67_clean_x2off_anonlink', '2026-12-06', 0.3988865052944884, 'clean 5-seed stacker'),
    ('dec6_mid_ease_sp', '2026-12-06', 0.3988408341690311, 'EASE + pack dedup + final8 mid'),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg-root', default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument(
        '--artifacts-root', default=os.environ.get('ARTIFACTS_ROOT') or str(Path(__file__).resolve().parents[3] / '..')
    )
    a = ap.parse_args()
    pkg = Path(a.pkg_root).resolve()
    art = (Path(a.artifacts_root) / 'nastya/package').resolve()

    rows = []
    for phase, fam, name, seed, trainer, wpath, vpath, tpath, note in WEIGHTS:
        p = art / wpath if wpath else None
        if p is not None and p.is_file():
            status, size, md5 = 'PRESENT', round(p.stat().st_size / 1e6, 2), md5_file(p)
        else:
            status, size, md5 = (note.split(' (')[0] if note else 'LOST'), 0.0, ''
        rows.append(
            {
                'phase': phase,
                'family': fam,
                'model_name': name,
                'seed': seed,
                'trainer_script': trainer,
                'weight_status': status + (f' ({note})' if note and status == 'PRESENT' else '')
                if status == 'PRESENT'
                else (note or status),
                'weight_path': wpath,
                'weight_size_mb': size,
                'weight_md5': md5,
                'val_sub_parquet': vpath,
                'test_sub_parquet': tpath,
            }
        )
    inv = pkg / 'weights/WEIGHTS_INVENTORY.csv'
    inv.parent.mkdir(parents=True, exist_ok=True)
    with inv.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    present = sum(1 for r in rows if r['weight_status'].startswith('PRESENT'))
    print(f'WEIGHTS_INVENTORY.csv: {len(rows)} rows, {present} PRESENT')

    man = {
        'schema_version': 1,
        'format': 'unified_team_package_avito_cup2026',
        'owner': 'participant',
        'solo_best_public_lb': 0.39924180995091135,
        'solo_best_file': 'final6_anonlink.parquet / final6_v2_record_verified.parquet',
        'team_podium_private_lb': {
            'rank': 3,
            'public': 0.4048761767731622,
            'private': 0.4035904159,
            'file': 'SUB3_NO_XT_LPM15_PE5_exactleak.parquet',
            'block': 'N_final weight 0.045 (+0.039 in LogProbMix)',
        },
        'full_solo_submissions': {},
        'team_delivery': {},
        'key_blocks': {},
    }
    sub_dir = art / 'model_submissions/pre_merge/full_solo_submissions'
    md5_lines = []
    for name, date, lb, note in SUBS:
        p = sub_dir / f'{name}.parquet'
        h = md5_file(p)
        man['full_solo_submissions'][str(p.relative_to(art))] = {
            'date': date,
            'public_lb': lb,
            'md5': h,
            'size_mb': round(p.stat().st_size / 1e6, 2),
            'note': note,
        }
        md5_lines.append(f'{h}  {name}.parquet')
    (sub_dir / 'MD5.txt').write_text('\n'.join(md5_lines) + '\n', encoding='utf-8')
    td = art / 'model_submissions/post_merge/team_delivery'
    for p in sorted(td.glob('*.parquet')):
        man['team_delivery'][str(p.relative_to(art))] = {
            'md5': md5_file(p),
            'size_mb': round(p.stat().st_size / 1e6, 2),
        }
    for rel in [
        'pre_merge/best-solution/inputs/scores/b96parts/b96parts_test.parquet',
        'pre_merge/best-solution/inputs/scores/b96parts/b96parts_val.parquet',
        'pre_merge/best-solution/reference/final6_submitted.parquet',
        'pre_merge/best-solution/reference/final6_anonlink_submitted.parquet',
        'pre_merge/main_branch/alt_interface/base96_test.parquet',
        'pre_merge/main_branch/alt_interface/base96_val.parquet',
        'pre_merge/main_branch/hack/submissions/cand_lib4_j1_2026_11_21.parquet',
        'pre_merge/main_branch/hack/avito-ranker/artifacts/future_model/fm_test.parquet',
        'research/prism/prism_phase0/bundle/prism_phase0_70d_test.npy',
        'research/monetization_prodassess/final_2026-12-08/data/x_t_test.parquet',
        'research/monetization_prodassess/final_2026-12-08/X1_m1a_prodassess.parquet',
    ]:
        p = art / rel
        if p.is_file():
            man['key_blocks'][rel] = {'md5': md5_file(p), 'size_mb': round(p.stat().st_size / 1e6, 2)}
    (pkg / 'STACK_MANIFEST.json').write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding='utf-8')
    print(
        f'STACK_MANIFEST.json: {len(man["full_solo_submissions"])} solo submissions, {len(man["team_delivery"])} delivery files, {len(man["key_blocks"])} key blocks'
    )


if __name__ == '__main__':
    main()
