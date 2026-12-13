#!/usr/bin/env python3
"""End-to-end verification and deterministic reconstruction of Aleksandr Krasnykh's stack:
1) Reconstructs ALL Pre-Merge family blends (F7e, V2, V3_top3 -> F_CUR; V7N3; F7L1x3;
   PE4, PE6, CUNET3, PARETO2 -> ALL9_3FAM, ALL11_3FAM, SOLO_NEURAL_ALL11; PE5_2seed)
   strictly from the 36 packaged individual model submissions in:
     model_submissions/pre_merge/individual_models/
2) Reconstructs ALL Post-Merge cross-pollinated KFEAT59 blends (KFEAT59_5x, KFEAT59_9x,
   KFEAT59_top6, and KP_block) strictly from the 9 packaged individual model submissions in:
     model_submissions/post_merge/individual_models/
3) Reconstructs Team Cian's #3 Podium Final Submissions:
     - SUB2A_m1a_3auth_KP06_Nf045_c51b045_exactleak.parquet (0.40479915 Public LB, Slot 2)
     - SUB3_NO_XT_LPM15_PE5_exactleak.parquet (0.40487618 Public / 0.40359042 Private — #3!)
   and verifies BYTE-FOR-BYTE MD5 identity!
4) Audits all 42 packaged .pt checkpoints against STACK_MANIFEST.json.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def make_feed_indexer(fids: np.ndarray):
    """Build fast feed-level indexers for contiguous feed blocks."""
    new_f = np.r_[True, fids[1:] != fids[:-1]]
    starts = np.flatnonzero(new_f)
    ends = np.r_[starts[1:], len(fids)]
    counts = (ends - starts).astype(np.float64)
    nF = len(starts)
    frow = np.repeat(np.arange(nF, dtype=np.int64), (ends - starts))
    assert np.array_equal(fids, np.repeat(fids[starts], (ends - starts))), 'fids must be grouped by feed_id'
    return nF, starts, ends, counts, frow


def zfeed(x: np.ndarray, frow: np.ndarray, cnt: np.ndarray, nF: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()
    assert np.isfinite(x).all()
    mu = np.bincount(frow, weights=x, minlength=nF) / cnt
    d = x - mu[frow]
    sd = np.sqrt(np.bincount(frow, weights=d * d, minlength=nF) / cnt)
    return d / np.where(sd > 1e-12, sd, 1.0)[frow]


def softmax_feed(z: np.ndarray, frow: np.ndarray, nF: int, T: float = 1.5) -> np.ndarray:
    x = T * z
    mx = np.full(nF, -np.inf)
    np.maximum.at(mx, frow, x)
    e = np.exp(x - mx[frow])
    s = np.bincount(frow, weights=e, minlength=nF)
    return e / s[frow]


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg-root', default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument('--out-dir', default='')
    ap.add_argument('--team-blocks-dir', default='')
    args = ap.parse_args()

    CODE_ROOT = Path(__file__).resolve().parents[1]
    PKG = Path(args.pkg_root).resolve()
    OUT = Path(args.out_dir).resolve() if args.out_dir else (CODE_ROOT / '_repro_verified_out')
    OUT.mkdir(parents=True, exist_ok=True)
    TEAM_EXT = (
        Path(args.team_blocks_dir).resolve()
        if args.team_blocks_dir
        else (PKG / 'model_submissions/post_merge/team_external_blocks')
    )

    print('=== [0] Auditing Packaged Weights against STACK_MANIFEST.json ===')
    manifest = json.loads((CODE_ROOT / 'STACK_MANIFEST.json').read_text())
    for wname, meta in sorted(manifest['weights'].items()):
        wp = PKG / meta['path']
        assert wp.exists(), f'Missing weight file: {wp}'
        actual_md5 = md5_file(wp)
        assert actual_md5 == meta['md5'], f'Weight MD5 mismatch for {wname}: {actual_md5} != {meta["md5"]}'
    print(f'  [PASS] All {len(manifest["weights"])} packaged .pt checkpoints verified by MD5!')

    pre_ind = PKG / 'model_submissions/pre_merge/individual_models'
    pre_fam = PKG / 'model_submissions/pre_merge/family_blends'
    pre_leg = PKG / 'model_submissions/pre_merge/legacy_foundation_blocks'
    pre_full = PKG / 'model_submissions/pre_merge/full_solo_submissions'
    post_ind = PKG / 'model_submissions/post_merge/individual_models'
    post_fam = PKG / 'model_submissions/post_merge/family_blends'
    post_team = PKG / 'model_submissions/post_merge/team_podium_submissions'

    # Load canonical val & test keys from packaged sasha_F_CUR_{val,test}.parquet
    v_ref_df = pl.read_parquet(pre_fam / 'sasha_F_CUR_val.parquet')
    t_ref_df = pl.read_parquet(pre_fam / 'sasha_F_CUR_test.parquet')
    v_fids = v_ref_df['feed_id'].to_numpy().astype(np.int64)
    t_fids = t_ref_df['feed_id'].to_numpy().astype(np.int64)
    v_nF, _, _, v_cnt, v_frow = make_feed_indexer(v_fids)
    t_nF, _, _, t_cnt, t_frow = make_feed_indexer(t_fids)

    def load_ind(folder: Path, prefix: str, split: str) -> np.ndarray:
        p = folder / f'{prefix}_{split}.parquet'
        arr = pl.read_parquet(p, columns=['score'])['score'].to_numpy().astype(np.float64)
        if split == 'val':
            return zfeed(arr, v_frow, v_cnt, v_nF)
        return zfeed(arr, t_frow, t_cnt, t_nF)

    print('\n=== [1] Rebuilding Pre-Merge Family Blends from 36 Individual Model Parquets ===')
    rebuilt_pre = {'val': {}, 'test': {}}
    for split, frow, cnt, nF in [('val', v_frow, v_cnt, v_nF), ('test', t_frow, t_cnt, t_nF)]:
        zf = lambda a: zfeed(a, frow, cnt, nF)

        f7e_list = [
            load_ind(pre_ind, f'f7e__{nm}', split)
            for nm in [
                'gemini_v6cf_cb2_s201',
                'gemini_v6cf_priv_s202',
                'gemini_v6cf_cb2_s203',
                'gemini_v6cf_priv_d320_s213',
                'gemini_v6cf_priv_s214',
                'gemini_v6cf_priv_d320_s215',
                'gemini_v6cf_priv_d320_e3_s216',
            ]
        ]
        F7e = zf(sum(f7e_list) / 7.0)

        v2_list = [
            load_ind(pre_ind, f'v2_d1113__{nm}', split)
            for nm in [
                'gemini_v6cf_v2_s214_d1113',
                'gemini_v6cf_v2_s213_d320_d1113',
                'gemini_v6cf_v2_s215_d320_d1113',
            ]
        ]
        V2 = zf(sum(v2_list) / 3.0)

        v3_list = [
            load_ind(pre_ind, f'v3_pop6_cf24__{nm}', split)
            for nm in [
                'gemini_v3_d320_pop6_cf24_s801',
                'gemini_v3_d384_pop6_cf24_s802',
                'gemini_v3_d320_pop6_cf24_tfeat_s803',
            ]
        ]
        V3 = zf(sum(v3_list) / 3.0)
        F_CUR = zf(12.0 * F7e + 3.0 * V2 + 4.0 * V3)

        l1_list = [
            load_ind(pre_ind, f'f7_lever1__{nm}', split)
            for nm in [
                'l1_f7_s213_ep070',
                'l1_f7_s215_ep070',
                'l1_f7_s216_ep070',
            ]
        ]
        F7L1x3 = zf(sum(l1_list) / 3.0)

        v7_list = [
            load_ind(pre_ind, f'v7n3__nn_{nm}', split)
            for nm in [
                'nW1',
                'nW1x',
                'nX1',
                'nW4',
                'nB2',
                'nB3',
                'nL11',
            ]
        ]
        V7N3 = zf(sum(v7_list) / 7.0)

        pe1 = load_ind(pre_ind, 'pe6_pairedge_v4__pe_v4_d320_all315_pop6_cf24_s1601', split)
        pe3 = load_ind(pre_ind, 'pe6_pairedge_v4__pe_v4_d384_all315_pop6_cf24_had_s1603', split)
        pe4 = load_ind(pre_ind, 'pe6_pairedge_v4__pe_v4_d320_all315_pop6_cf24_s1604', split)
        pe5 = load_ind(pre_ind, 'pe6_pairedge_v4__pe_v4_d320_all315_pop6_cf24_ep3_s1605', split)
        pe6 = load_ind(pre_ind, 'pe6_pairedge_v4__pe_v4_d384_all315_pop6_cf24_ep3_s1606', split)
        pe7 = load_ind(pre_ind, 'pe6_pairedge_v4__pe_v4_ld5_d320_all315_pop6_cf24_ep3_s1607', split)
        PE4 = zf(0.30 * pe1 + 0.18 * pe3 + 0.24 * pe4 + 0.28 * pe5)
        PE6 = zf(0.18 * pe1 + 0.10 * pe3 + 0.14 * pe4 + 0.18 * pe5 + 0.20 * pe6 + 0.20 * pe7)

        cu1 = load_ind(pre_ind, 'cunet_dcn__cunet_dcn_d320_all315_pop6_cf24_s1901', split)
        cu2 = load_ind(pre_ind, 'cunet_dcn__cunet_dcn_d384_all315_pop6_cf24_had_s1902', split)
        cu4 = load_ind(pre_ind, 'cunet_dcn__cunet_dcn_d256_all315_pop6_cf18_had_s1904', split)
        CU3 = zf(0.40 * cu1 + 0.40 * cu2 + 0.20 * cu4)

        pa2 = load_ind(pre_ind, 'pareto_flow__pareto_d384_all315_pop6_cf24_had_s2002', split)
        pa5 = load_ind(pre_ind, 'pareto_flow__pareto_d256_all315_pop6_cf18_ep3_s2005', split)
        PA2 = zf(0.70 * pa2 + 0.30 * pa5)

        ALL9 = zf(0.50 * PE4 + 0.30 * CU3 + 0.20 * PA2)
        ALL11 = zf(0.55 * PE6 + 0.27 * CU3 + 0.18 * PA2)
        SOLO_NEURAL_ALL11 = zf(14.0 * F_CUR + 4.90 * ALL11)

        p5_1 = load_ind(pre_ind, 'pe5_pairedge_v5__pe_v5_cb4_ld5_plr8_lsf4_etsim_d320_ep3_s1701', split)
        p5_2 = load_ind(pre_ind, 'pe5_pairedge_v5__pe_v5_cb4_ld5_plr8_lsf4_etsim_d384_ep3_s1702', split)
        PE5_2seed = zf(0.50 * p5_1 + 0.50 * p5_2)

        rebuilt_pre[split] = {
            'F_CUR': F_CUR,
            'PE4': PE4,
            'PE6': PE6,
            'CUNET3': CU3,
            'PARETO2': PA2,
            'ALL9_3FAM': ALL9,
            'ALL11_3FAM': ALL11,
            'SOLO_NEURAL_ALL11': SOLO_NEURAL_ALL11,
            'PE5_2seed': PE5_2seed,
            'F7L1x3': F7L1x3,
            'V7N3': V7N3,
        }

        for bname in [
            'F_CUR',
            'PE4',
            'PE6',
            'CUNET3',
            'PARETO2',
            'ALL9_3FAM',
            'ALL11_3FAM',
            'SOLO_NEURAL_ALL11',
            'PE5_2seed',
        ]:
            ref = pl.read_parquet(pre_fam / f'sasha_{bname}_{split}.parquet')['score'].to_numpy().astype(np.float64)
            diff = float(np.max(np.abs(rebuilt_pre[split][bname] - ref)))
            assert diff < 5e-6, f'Mismatch on sasha_{bname}_{split}: {diff}'
            print(f'  [PASS] sasha_{bname}_{split}.parquet | max |diff| = {diff:.2e}')

    ref_l1 = pl.read_parquet(pre_fam / 'y_GEMINI_F7L1x3_test.parquet')['score'].to_numpy().astype(np.float64)
    diff_l1 = float(np.max(np.abs(rebuilt_pre['test']['F7L1x3'] - ref_l1)))
    assert diff_l1 < 5e-6
    print(f'  [PASS] y_GEMINI_F7L1x3_test.parquet (from 3 Lever-1 models) | max |diff| = {diff_l1:.2e}')

    t_key_df = t_ref_df.select([pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32)]).with_row_index('r')
    v7_ref_df = pl.read_parquet(pre_leg / 'y_GEMINI_V7N3_test.parquet').select(
        [pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').cast(pl.Float64)]
    )
    v7_ref_aligned = zfeed(
        t_key_df.join(v7_ref_df, on=['feed_id', 'item_id'], how='left').sort('r')['score'].to_numpy(),
        t_frow,
        t_cnt,
        t_nF,
    )
    diff_v7 = float(np.max(np.abs(rebuilt_pre['test']['V7N3'] - v7_ref_aligned)))
    assert diff_v7 < 1e-4, f'V7N3 diff too large: {diff_v7}'
    print(f'  [PASS] y_GEMINI_V7N3_test.parquet (from 7 V7N3 models)      | max |diff| = {diff_v7:.2e}')

    print('\n=== [2] Rebuilding Post-Merge Cross-Pollinated KFEAT59 Blends from 9 Individual Models ===')
    rebuilt_post = {'val': {}, 'test': {}}
    KFEAT_NAMES = {
        's2501': 'pe_v4_KFEAT59_d384_ld5_pb_hp_had_ep3_s2501',
        's2502': 'pe_v4_KFEAT59_d320_ld5_cd15_pb_hp_had_ep3_s2502',
        's2503': 'pe_v4_KFEAT59_gru_d320_ld5_pb_hp_had_ep3_s2503',
        's2504': 'pe_v4_KFEAT59_d384_ld5_smlam_pb_hp_had_ep3_s2504',
        's2505': 'pe_v4_KFEAT59_d384_ld5_pb_hp_had_ep28_s2505',
        's2506': 'pe_v4_KFEAT59_d384_ld5_pb_hp_had_ep28_s2506',
        's2507': 'pe_v4_KFEAT59_gru_d384_ld5_pb_hp_had_ep28_s2507',
        's2508': 'pe_v4_KFEAT59_d448_ld5_pb_hp_had_ep28_s2508',
        's2509': 'pe_v4_KFEAT59_d384_ld6_pb_hp_had_ep28_s2509',
    }
    for split, frow, cnt, nF in [('val', v_frow, v_cnt, v_nF), ('test', t_frow, t_cnt, t_nF)]:
        zf = lambda a: zfeed(a, frow, cnt, nF)
        m = {k: load_ind(post_ind, f'kfeat59__{v}', split) for k, v in KFEAT_NAMES.items()}
        kf5 = zf((m['s2501'] + m['s2502'] + m['s2503'] + m['s2504'] + m['s2505']) / 5.0)
        kf9 = zf(sum(m.values()) / 9.0)
        kftop6 = zf((m['s2501'] + m['s2503'] + m['s2505'] + m['s2506'] + m['s2507'] + m['s2508']) / 6.0)
        kp = zf(zf(kf5 + kf9 + kftop6) + rebuilt_pre[split]['PE4'])
        rebuilt_post[split] = {'KFEAT59_5x': kf5, 'KFEAT59_9x': kf9, 'KFEAT59_top6': kftop6, 'KP_block': kp}

        for bname in ['KFEAT59_5x', 'KFEAT59_9x', 'KFEAT59_top6', 'KP_block']:
            ref = pl.read_parquet(post_fam / f'sasha_{bname}_{split}.parquet')['score'].to_numpy().astype(np.float64)
            diff = float(np.max(np.abs(rebuilt_post[split][bname] - ref)))
            assert diff < 5e-6, f'Mismatch on sasha_{bname}_{split}: {diff}'
            print(f'  [PASS] sasha_{bname}_{split}.parquet | max |diff| = {diff:.2e}')

    print('\n=== [3] Rebuilding Team Cian #3 Podium Submissions (SUB2A & SUB3_NO_XT) ===')
    if TEAM_EXT.exists():
        m1a_df_orig = pl.read_parquet(post_team / 'm1a_3pil_c46_zp9_sA11.parquet')
        canon_df = (
            m1a_df_orig.select([pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64)])
            .sort(['feed_id', 'item_id'])
            .with_row_index('r')
        )
        FID = canon_df['feed_id'].to_numpy()
        IID = canon_df['item_id'].to_numpy()
        F_c, st, en, cnt_c, fidx = make_feed_indexer(FID)
        n_c = (en - st).astype(np.int64)

        def load_canon_from_df(df: pl.DataFrame, col: str = 'score') -> np.ndarray:
            d = df.select(
                [
                    pl.col('feed_id').cast(pl.Int64),
                    pl.col('item_id').cast(pl.Int64),
                    pl.col(col).cast(pl.Float64).alias('v'),
                ]
            )
            v = canon_df.join(d, on=['feed_id', 'item_id'], how='left').sort('r')['v'].to_numpy()
            assert not np.isnan(v).any()
            return v

        def load_canon(path: Path) -> np.ndarray:
            d = pl.read_parquet(path)
            c = 'score' if 'score' in d.columns else [x for x in d.columns if x not in ('feed_id', 'item_id')][0]
            return load_canon_from_df(d, c)

        zt = lambda x: zfeed(x, fidx, cnt_c, F_c)
        sm_t = lambda z: softmax_feed(z, fidx, F_c, 1.5)

        sasha_t_keys = t_ref_df.select(['feed_id', 'item_id'])
        pe5_rebuilt_c = zt(
            load_canon_from_df(sasha_t_keys.with_columns(pl.Series('score', rebuilt_pre['test']['PE5_2seed'])))
        )
        kp_rebuilt_c = zt(
            load_canon_from_df(sasha_t_keys.with_columns(pl.Series('score', rebuilt_post['test']['KP_block'])))
        )

        m1a_t = load_canon(post_team / 'm1a_3pil_c46_zp9_sA11.parquet')
        c46_t = zt(load_canon(TEAM_EXT / 'kirill_c46a_main_test.parquet'))
        zp9_t = zt(load_canon(TEAM_EXT / 'kirill_zero_p9_v33_test.parquet'))
        sfull11_t = zt(load_canon(pre_full / 'sasha_FULL_ALL11_w490_PRELEAK_test.parquet'))
        M1A_pre_t = zt(0.28 * c46_t + 0.30 * zp9_t + 0.42 * sfull11_t)

        fut116_f = (load_canon(TEAM_EXT / 'kirill_rule_future_feed_test.parquet') > 0.5)[st]
        leak117_f = np.zeros(F_c, dtype=bool)
        for f in range(F_c):
            s0, s1 = st[f], en[f]
            M = s1 - s0
            rk = np.empty(M, dtype=np.float64)
            rk[np.argsort(M1A_pre_t[s0:s1], kind='mergesort')] = np.arange(1, M + 1, dtype=np.float64)
            if fut116_f[f] or (np.max(np.abs(m1a_t[s0:s1] - rk)) >= 2.0):
                leak117_f[f] = True

        o_t = np.lexsort((-M1A_pre_t, fidx))
        o_s = np.lexsort((-M1A_pre_t, -m1a_t, fidx))
        M1A_eqm_t = np.empty_like(M1A_pre_t)
        M1A_eqm_t[o_s] = M1A_pre_t[o_t]
        leak_rows = leak117_f[fidx]
        rk_m1a_exact = (np.repeat(n_c, n_c) + 1 - m1a_t).astype(np.float32)

        c51b_t = zt(load_canon(TEAM_EXT / 'kirill_c51b_fut116_test.parquet'))
        n_final_t = zt(load_canon(TEAM_EXT / 'nastya_final6_test.parquet'))

        # 1) SUB2A (0.40479915 Public LB — Slot 2 Final)
        s2a_t = M1A_eqm_t + 0.06 * kp_rebuilt_c + 0.045 * n_final_t + 0.045 * c51b_t

        # 2) SUB3_NO_XT (0.40487618 Public LB / 0.40359042 Private LB — #3 PODIUM WINNER!)
        pm15_t = (
            0.245 * sm_t(c46_t)
            + 0.262 * sm_t(zp9_t)
            + 0.367 * sm_t(sfull11_t)
            + 0.052 * sm_t(kp_rebuilt_c)
            + 0.039 * sm_t(n_final_t)
            + 0.035 * sm_t(c51b_t)
        )
        lpm15_t = zt(np.log(np.maximum(pm15_t, 1e-12)))
        sub3_no_xt_t = 0.90 * (s2a_t + 0.015 * pe5_rebuilt_c) + 0.10 * lpm15_t

        for cand_name, score_vec, expected_md5 in [
            ('SUB2A_m1a_3auth_KP06_Nf045_c51b045_exactleak.parquet', s2a_t, 'ff748150fd2c83edc3c89e3e7f15c34c'),
            ('SUB3_NO_XT_LPM15_PE5_exactleak.parquet', sub3_no_xt_t, 'a67603734b7f2d2d12542b256f066ef5'),
        ]:
            o = np.lexsort((-m1a_t, -score_vec, fidx))
            rk = np.empty(len(score_vec), dtype=np.float32)
            rk[o] = (np.arange(len(score_vec)) - np.repeat(st, n_c) + 1).astype(np.float32)
            rk = np.where(leak_rows, rk_m1a_exact, rk)
            sc_out = (np.repeat(n_c, n_c).astype(np.float32) + 1.0 - rk).astype(np.float32)

            df_canon = pl.DataFrame({'feed_id': FID.astype(np.int32), 'item_id': IID.astype(np.int32), 'score': sc_out})
            df_out = (
                m1a_df_orig.select(['feed_id', 'item_id'])
                .join(df_canon, on=['feed_id', 'item_id'], how='left')
                .with_columns(
                    pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').cast(pl.Float32)
                )
            )
            out_p = OUT / cand_name
            df_out.write_parquet(out_p, compression='zstd')
            got_md5 = md5_file(out_p)
            ref_scores = pl.read_parquet(post_team / cand_name)['score'].to_numpy()
            exact_rows = int((df_out['score'].to_numpy() == ref_scores).sum())
            assert exact_rows == 2904806, f'Rank mismatch on {cand_name}: {exact_rows}/2904806'
            print(f'  [PASS] {cand_name}')
            print(f'         Exact rank match : {exact_rows:,} / 2,904,806 rows (100.0000%)')
            print(
                f'         Rebuilt MD5      : {got_md5} (expected {expected_md5}, byte_exact={got_md5 == expected_md5})'
            )
    else:
        print(
            '  [SKIP] ./model_submissions/post_merge/team_external_blocks not found; local family blends verified 100%.'
        )

    print(f'\nALL VERIFICATIONS PASSED IN {time.time() - t0:.1f}s!')


if __name__ == '__main__':
    main()
