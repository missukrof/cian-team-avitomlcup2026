from __future__ import annotations

import os
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(os.environ.get('WORK_ROOT', '.'))
sys.path.insert(0, str(ROOT))

from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import break_ties_fp32, ndcg_pessimistic_per_feed, verify_submission_frame, zfeed
from recipes_0400.v2_0406.build_final6_trust_region import (
    R6,
    STORE,
    SUB_DIR,
    _audit_6h,
    _load_col,
    _load_split,
    _make_segments,
)
from recipes_0400.v3_0410.forensic_041_deep_audit import _reproduce_real_final6
from recipes_0400.v4_0410.quick_wins_d15.eval_d1_d2_d4_over_final6 import make_user_folds

NEW_TAGS = [
    'tdft_joint_v3_pal_s85',
    'tdft_xdec_v3_pal_s85',
    'tdft_joint_v2_s84',
    'tdft_xdec_v2_s83',
    'joint_v3_pal_s85',
    'long_m100_joint_v2_s84',
    'long_m100_xdec_v2_s83',
    'rand_ft_joint_v2_s84',
    'rand_ft_xdec_v2_s83',
]


def _load_model_z(
    tag: str, key_df: pl.DataFrame, code: np.ndarray, reg_map: dict[str, str]
) -> dict[str, np.ndarray] | None:
    od = R6 / f'run_{tag}/out'
    if not all((od / f'{tag}_{s}.parquet').exists() for s in ('val', 'val_k4', 'val_k7', 'test')):
        return None
    out = {}
    for r, suf in reg_map.items():
        p = od / f'{tag}_{suf}.parquet'
        if not p.exists() and suf == 'val_k7_x2off':
            p = od / f'{tag}_val_k7.parquet'
        out[r] = zfeed(code, _load_col(p, key_df))
    return out


def _load_model_test_z(tag: str, key_df: pl.DataFrame, code: np.ndarray) -> np.ndarray:
    p = R6 / f'run_{tag}/out/{tag}_test.parquet'
    return zfeed(code, _load_col(p, key_df))


def main():
    t0 = time.time()
    with np.load(STORE / 'val/feeds.npz') as f:
        va_fid, va_uid, va_ts, va_coff, va_hoff = f['feed_id'], f['user_id'], f['ts'], f['c_off'], f['h_off']
    with np.load(STORE / 'val/cand.npz') as c:
        va_item, va_tgt = c['item'], c['tgt'].astype(np.float64)
    va_M, va_H = np.diff(va_coff).astype(np.int64), np.diff(va_hoff).astype(np.int64)
    va_code = np.repeat(np.arange(len(va_fid), dtype=np.int64), va_M)
    va_M_row, va_H_row = np.repeat(va_M, va_M), np.repeat(va_H, va_M)
    va_u0_row = np.repeat((va_uid == 0).astype(np.float32), va_M)
    va_seg_f = _make_segments(va_M, va_H, va_uid)
    va_seg_row = np.repeat(va_seg_f, va_M)
    va_sc = scored_feed_mask(va_fid, va_uid, va_ts)
    va_key = pl.DataFrame({'feed_id': np.repeat(va_fid, va_M), 'item_id': va_item}).with_row_index('_r')

    reg_map = {'fresh': 'val', 'pub_k4': 'val_k4', 'priv_k7': 'val_k7', 'x2off_k7': 'val_k7_x2off'}
    V = {r: _load_split(va_key, va_code, va_M_row, va_seg_row, suf) for r, suf in reg_map.items()}
    real_f6 = _reproduce_real_final6(
        V,
        va_fid,
        va_uid,
        va_ts,
        va_coff,
        va_M,
        va_H,
        va_code,
        va_M_row,
        va_H_row,
        va_u0_row,
        va_seg_f,
        va_seg_row,
        va_tgt,
    )
    f6_z = {r: zfeed(va_code, real_f6[r]) for r in reg_map}

    M_z = {}
    print('=== STANDALONE METRICS OF NEW COMPLETED MODELS ===', flush=True)
    for tag in NEW_TAGS:
        d = _load_model_z(tag, va_key, va_code, reg_map)
        if d is not None:
            M_z[tag] = d
            m4 = float(ndcg_pessimistic_per_feed(va_code, va_tgt, d['pub_k4'])[va_sc].mean())
            m7 = float(ndcg_pessimistic_per_feed(va_code, va_tgt, d['priv_k7'])[va_sc].mean())
            mo = float(ndcg_pessimistic_per_feed(va_code, va_tgt, d['x2off_k7'])[va_sc].mean())
            print(f'  {tag:26s}: pub_k4={m4:.6f} priv_k7={m7:.6f} x2off={mo:.6f}', flush=True)

    ev_df = pl.read_parquet(R6 / 'run_ease_v2/out/ease_v2_delta_val.parquet').with_columns(
        [
            pl.col('feed_id').cast(va_key.schema['feed_id']),
            pl.col('item_id').cast(va_key.schema['item_id']),
        ]
    )
    sc_df = pl.read_parquet(R6 / 'run_sc_ease/out/sc_ease_delta_val.parquet').with_columns(
        [
            pl.col('feed_id').cast(va_key.schema['feed_id']),
            pl.col('item_id').cast(va_key.schema['item_id']),
        ]
    )
    d_ev = np.nan_to_num(
        va_key.join(ev_df, on=['feed_id', 'item_id'], how='left')['ease_v2_delta'].to_numpy().astype(np.float64),
        nan=0.0,
    )
    d_sc = np.nan_to_num(
        va_key.join(sc_df, on=['feed_id', 'item_id'], how='left')['sc_ease_delta'].to_numpy().astype(np.float64),
        nan=0.0,
    )

    print('\n=== INDIVIDUAL SCREEN DIRECTLY OVER FROZEN REAL final6 (w=0.04) ===', flush=True)
    pos_tags = []
    for tag, d in M_z.items():
        cand = {r: f6_z[r] + 0.04 * d[r] for r in reg_map}
        rep = _audit_6h(f'ind_{tag}', cand, real_f6, va_code, va_tgt, va_sc, va_uid, va_fid, va_ts, va_seg_f, va_coff)
        rg = rep['regimes']
        print(
            f'  {tag:26s}: fresh={rg["fresh"]["delta"]:+.6f} k4={rg["pub_k4"]["delta"]:+.6f}({rg["pub_k4"]["halves_won"]}/6) '
            f'k7={rg["priv_k7"]["delta"]:+.6f}({rg["priv_k7"]["halves_won"]}/6) x2off={rg["x2off_k7"]["delta"]:+.6f} J6={rep["J_delta"]:+.6f}',
            flush=True,
        )
        if rep['J_delta'] > 0:
            pos_tags.append(tag)

    pools = {}
    if 'tdft_joint_v3_pal_s85' in M_z and 'tdft_xdec_v3_pal_s85' in M_z:
        pools['v3_pal_tdft'] = (
            ['tdft_joint_v3_pal_s85', 'tdft_xdec_v3_pal_s85'],
            {
                r: zfeed(va_code, 0.6 * M_z['tdft_joint_v3_pal_s85'][r] + 0.4 * M_z['tdft_xdec_v3_pal_s85'][r])
                for r in reg_map
            },
        )
    if all(
        t in M_z for t in ('tdft_joint_v3_pal_s85', 'tdft_xdec_v3_pal_s85', 'tdft_joint_v2_s84', 'tdft_xdec_v2_s83')
    ):
        pools['all4_tdft'] = (
            ['tdft_joint_v3_pal_s85', 'tdft_xdec_v3_pal_s85', 'tdft_joint_v2_s84', 'tdft_xdec_v2_s83'],
            {
                r: zfeed(
                    va_code,
                    0.35 * M_z['tdft_joint_v3_pal_s85'][r]
                    + 0.25 * M_z['tdft_xdec_v3_pal_s85'][r]
                    + 0.25 * M_z['tdft_joint_v2_s84'][r]
                    + 0.15 * M_z['tdft_xdec_v2_s83'][r],
                )
                for r in reg_map
            },
        )

    print('\n=== POOL + EASE^R v2 + SC-EASE^R GRID OVER REAL final6 ===', flush=True)
    candidates = []

    for w_sc in (0.3, 0.5, 0.8, 1.0):
        cand = {r: 1.5 * f6_z[r] + d_ev + w_sc * d_sc for r in reg_map}
        rep = _audit_6h(
            f'ease_only_wsc{w_sc}', cand, real_f6, va_code, va_tgt, va_sc, va_uid, va_fid, va_ts, va_seg_f, va_coff
        )
        rg = rep['regimes']
        print(
            f'  EASE_ONLY          w_sc={w_sc:.1f} w_nn=0.00: fresh={rg["fresh"]["delta"]:+.6f}({rg["fresh"]["halves_won"]}/6) '
            f'k4={rg["pub_k4"]["delta"]:+.6f}({rg["pub_k4"]["halves_won"]}/6) k7={rg["priv_k7"]["delta"]:+.6f}({rg["priv_k7"]["halves_won"]}/6,t={rg["priv_k7"]["t_stat"]:.2f}) '
            f'x2off={rg["x2off_k7"]["delta"]:+.6f}({rg["x2off_k7"]["halves_won"]}/6) J6={rep["J_delta"]:+.6f} flip={rg["priv_k7"]["top1_flip_rate"]:.4f}',
            flush=True,
        )
        candidates.append((rep['min_hw'], rep['J_delta'], 'ease_only', [], w_sc, 0.0, rep))

    for pname, (ptags, pdict) in pools.items():
        for w_sc in (0.3, 0.5, 1.0):
            for w_nn in (0.04, 0.08, 0.14):
                cand = {r: 1.5 * f6_z[r] + d_ev + w_sc * d_sc + w_nn * pdict[r] for r in reg_map}
                rep = _audit_6h(
                    f'{pname}_wsc{w_sc}_wnn{w_nn}',
                    cand,
                    real_f6,
                    va_code,
                    va_tgt,
                    va_sc,
                    va_uid,
                    va_fid,
                    va_ts,
                    va_seg_f,
                    va_coff,
                )
                rg = rep['regimes']
                print(
                    f'  {pname:18s} w_sc={w_sc:.1f} w_nn={w_nn:.2f}: fresh={rg["fresh"]["delta"]:+.6f}({rg["fresh"]["halves_won"]}/6) '
                    f'k4={rg["pub_k4"]["delta"]:+.6f}({rg["pub_k4"]["halves_won"]}/6) k7={rg["priv_k7"]["delta"]:+.6f}({rg["priv_k7"]["halves_won"]}/6,t={rg["priv_k7"]["t_stat"]:.2f}) '
                    f'x2off={rg["x2off_k7"]["delta"]:+.6f}({rg["x2off_k7"]["halves_won"]}/6) J6={rep["J_delta"]:+.6f} flip={rg["priv_k7"]["top1_flip_rate"]:.4f}',
                    flush=True,
                )
                candidates.append((rep['min_hw'], rep['J_delta'], pname, ptags, w_sc, w_nn, rep))

    valid_cands = [
        c
        for c in candidates
        if c[6]['regimes']['pub_k4']['halves_won'] >= 5
        and c[6]['regimes']['priv_k7']['halves_won'] == 6
        and c[6]['regimes']['priv_k7']['delta'] > 0.0002
        and c[6]['regimes']['priv_k7']['top1_flip_rate'] <= 0.08
    ]
    valid_cands.sort(key=lambda c: (c[6]['J_delta'], c[0]), reverse=True)
    assert valid_cands, 'No candidate cleared strict gate!'
    _, best_j6, best_pname, best_ptags, best_wsc, best_wnn, best_rep = valid_cands[0]
    print(
        f'\n>>> SELECTED CHAMPION: {best_pname} (w_sc={best_wsc}, w_nn={best_wnn}) | J_vs_f6={best_j6:+.6f}', flush=True
    )

    with np.load(STORE / 'test/feeds.npz') as f:
        te_fid, te_coff = f['feed_id'], f['c_off']
    with np.load(STORE / 'test/cand.npz') as c:
        te_item = c['item']
    te_M = np.diff(te_coff).astype(np.int64)
    te_code = np.repeat(np.arange(len(te_fid), dtype=np.int64), te_M)
    te_fids = np.repeat(te_fid, te_M)
    te_key = pl.DataFrame({'feed_id': te_fids, 'item_id': te_item}).with_row_index('_r')

    f6_df = pl.read_parquet(SUB_DIR / 'final6_v2_record_verified.parquet')
    f6_te = te_key.join(f6_df, on=['feed_id', 'item_id'], how='left')['score'].to_numpy().astype(np.float64)
    f6_te_z = zfeed(te_code, f6_te)

    et_df = pl.read_parquet(R6 / 'run_ease_v2/out/ease_v2_delta_test.parquet').with_columns(
        [
            pl.col('feed_id').cast(te_key.schema['feed_id']),
            pl.col('item_id').cast(te_key.schema['item_id']),
        ]
    )
    st_df = pl.read_parquet(R6 / 'run_sc_ease/out/sc_ease_delta_test.parquet').with_columns(
        [
            pl.col('feed_id').cast(te_key.schema['feed_id']),
            pl.col('item_id').cast(te_key.schema['item_id']),
        ]
    )
    d_ev_te = np.nan_to_num(
        te_key.join(et_df, on=['feed_id', 'item_id'], how='left')['ease_v2_delta'].to_numpy().astype(np.float64),
        nan=0.0,
    )
    d_sc_te = np.nan_to_num(
        te_key.join(st_df, on=['feed_id', 'item_id'], how='left')['sc_ease_delta'].to_numpy().astype(np.float64),
        nan=0.0,
    )

    nn_te = np.zeros(len(f6_te), dtype=np.float64)
    if best_wnn > 0:
        if best_pname == 'v3_pal_tdft':
            nn_te = zfeed(
                te_code,
                0.6 * _load_model_test_z('tdft_joint_v3_pal_s85', te_key, te_code)
                + 0.4 * _load_model_test_z('tdft_xdec_v3_pal_s85', te_key, te_code),
            )
        elif best_pname == 'all4_tdft':
            nn_te = zfeed(
                te_code,
                0.35 * _load_model_test_z('tdft_joint_v3_pal_s85', te_key, te_code)
                + 0.25 * _load_model_test_z('tdft_xdec_v3_pal_s85', te_key, te_code)
                + 0.25 * _load_model_test_z('tdft_joint_v2_s84', te_key, te_code)
                + 0.15 * _load_model_test_z('tdft_xdec_v2_s83', te_key, te_code),
            )

    final_te = 1.5 * f6_te_z + d_ev_te + best_wsc * d_sc_te + best_wnn * nn_te
    flips = sum(
        int(
            np.argmax(final_te[int(te_coff[i]) : int(te_coff[i + 1])])
            != np.argmax(f6_te[int(te_coff[i]) : int(te_coff[i + 1])])
        )
        for i in range(len(te_fid))
    )
    flip_test = flips / float(len(te_fid))

    sample = pl.read_parquet(R6 / 'sample_submission.parquet').select('feed_id', 'item_id')
    clean = break_ties_fp32(te_fids, te_item, final_te)
    sub = sample.join(
        pl.DataFrame({'feed_id': te_fids, 'item_id': te_item, 'score': clean}), on=['feed_id', 'item_id'], how='left'
    )
    out_p = SUB_DIR / 'final10_dec6_champion_verified.parquet'
    sub.write_parquet(out_p)
    ver = verify_submission_frame(sub, sample)
    (SUB_DIR / 'final10_dec6_champion_verified_audit.json').write_text(
        json.dumps(
            {
                'base_record': 'final6_v2_record_verified.parquet (0.39924181 LB)',
                'pool': best_pname,
                'pool_tags': best_ptags,
                'w_sc': best_wsc,
                'w_nn': best_wnn,
                'gate_vs_final6': best_rep,
                'flip_test_vs_final6': round(flip_test, 5),
                'verify': ver,
                'elapsed_sec': round(time.time() - t0, 1),
            },
            indent=2,
        )
    )
    print(f'[SAVED] {out_p} | flip_test={flip_test * 100:.2f}% | verify={ver}', flush=True)


if __name__ == '__main__':
    main()
