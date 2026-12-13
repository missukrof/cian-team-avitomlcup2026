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
from recipes_0400.r6_ensemble_submit.judge_0400 import make_six_user_halves

R6 = ROOT / 'r6_prelim_work'
STORE = R6 / 'store'
SUB_DIR = R6 / 'submissions'


def _load(path: Path, key_df: pl.DataFrame) -> np.ndarray:
    d = pl.read_parquet(path).select(
        pl.col('feed_id').cast(pl.Int64),
        pl.col('item_id').cast(pl.Int64),
        pl.col('score').cast(pl.Float64).alias('s'),
    )
    j = key_df.join(d, on=['feed_id', 'item_id'], how='left').sort('_r')
    assert j['s'].null_count() == 0, f'nulls in {path}'
    return j['s'].to_numpy()


def _make_segments(M: np.ndarray, H: np.ndarray, uid: np.ndarray) -> np.ndarray:
    seg = np.zeros(len(M), dtype=np.int32)
    seg[(M > 40) & (M <= 120)] = 1
    seg[M > 120] = 2
    seg[(uid == 0) | (H == 0)] = 3
    return seg


def _load_split(
    key_df: pl.DataFrame, code: np.ndarray, M_row: np.ndarray, seg_row: np.ndarray, suf: str
) -> dict[str, np.ndarray]:
    alt_suf = 'val_k7' if suf == 'val_k7_x2off' else suf
    b96 = zfeed(code, _load(R6 / f'recipes_0400/anchor_base96/base96_{alt_suf}.parquet', key_df))
    f5t2 = _load(ROOT / f'deliveries/f5t2/f5t2_{alt_suf}.parquet', key_df)
    e10j = zfeed(code, _load(R6 / f'alt10_parts/e10j80_{alt_suf}.parquet', key_df))
    e11j = zfeed(code, _load(R6 / f'alt10_parts/e11j82_{alt_suf}.parquet', key_df))
    alt10 = b96 + 0.3 * np.maximum(f5t2, 0.0) + 0.05 * e10j + 0.2 * (M_row > 120).astype(np.float64) * e11j

    out = {'alt10': alt10}
    for name in ('r1_joint_s82', 'joint_v2_s82', 'xdec_v2_s82', 'hstu_rf_s82', 'hstu_rf_s83'):
        p = R6 / f'run_{name}/out/{name}_{suf}.parquet'
        if not p.exists() and suf == 'val_k7_x2off':
            p = R6 / f'run_{name}/out/{name}_val_k7.parquet'
        out[name] = zfeed(code, _load(p, key_df))
    w_lut = np.array([0.0, 0.12, 0.06, 0.22], dtype=np.float64)
    out['final4'] = alt10 + w_lut[seg_row] * out['r1_joint_s82']
    return out


def _audit(
    name: str,
    cands: dict[str, np.ndarray],
    bases: dict[str, np.ndarray],
    va_code,
    va_tgt,
    va_sc,
    va_uid,
    va_ts,
    va_seg_f,
) -> dict:
    halves = make_six_user_halves(va_uid, va_sc)
    days = (va_ts // 86400).astype(np.int64)
    udays = np.sort(np.unique(days[va_sc]))
    day_bins = np.array_split(udays, 3)

    rep = {'name': name, 'regimes': {}, 'pass_all_4': True, 'min_hw': 6, 'min_dw': 3}
    for rname in ('fresh', 'pub_k4', 'priv_k7', 'x2off_k7'):
        sb = ndcg_pessimistic_per_feed(va_code, va_tgt, bases[rname])
        sc = ndcg_pessimistic_per_feed(va_code, va_tgt, cands[rname])
        diff = sc[va_sc] - sb[va_sc]
        delta = float(diff.mean())
        se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
        hw = sum(1 for hm in halves if float((sc[hm] - sb[hm]).mean()) > 0)
        min_hd = min(float((sc[hm] - sb[hm]).mean()) for hm in halves)
        dw = sum(
            1 for db in day_bins if float((sc[va_sc & np.isin(days, db)] - sb[va_sc & np.isin(days, db)]).mean()) > 0
        )
        segs = {}
        for si, sn in enumerate(('short<=40', 'mid_40..120', 'long>120', 'anon_or_H0')):
            sm = va_sc & (va_seg_f == si)
            segs[sn] = round(float((sc[sm] - sb[sm]).mean()), 6) if sm.any() else 0.0
        rep['regimes'][rname] = {
            'base': round(float(sb[va_sc].mean()), 6),
            'cand': round(float(sc[va_sc].mean()), 6),
            'delta': round(delta, 6),
            't_stat': round(delta / max(se, 1e-12), 2),
            'halves_won': hw,
            'min_half_delta': round(min_hd, 6),
            'days_won': dw,
            'segs': segs,
        }
        if delta <= 0 or hw < 5 or dw < 2:
            rep['pass_all_4'] = False
        rep['min_hw'] = min(rep['min_hw'], hw)
        rep['min_dw'] = min(rep['min_dw'], dw)
    return rep


def main():
    t0 = time.time()
    with np.load(STORE / 'val/feeds.npz') as f:
        va_fid, va_uid, va_ts, va_coff, va_hoff = f['feed_id'], f['user_id'], f['ts'], f['c_off'], f['h_off']
    with np.load(STORE / 'val/cand.npz') as c:
        va_item, va_tgt = c['item'], c['tgt'].astype(np.float64)
    va_M = np.diff(va_coff).astype(np.int64)
    va_H = np.diff(va_hoff).astype(np.int64)
    va_code = np.repeat(np.arange(len(va_fid), dtype=np.int64), va_M)
    va_M_row = np.repeat(va_M, va_M)
    va_seg_f = _make_segments(va_M, va_H, va_uid)
    va_seg_row = np.repeat(va_seg_f, va_M)
    va_sc = scored_feed_mask(va_fid, va_uid, va_ts)
    va_key = pl.DataFrame({'feed_id': np.repeat(va_fid, va_M), 'item_id': va_item}).with_row_index('_r')

    reg_map = {'fresh': 'val', 'pub_k4': 'val_k4', 'priv_k7': 'val_k7', 'x2off_k7': 'val_k7_x2off'}
    V = {r: _load_split(va_key, va_code, va_M_row, va_seg_row, suf) for r, suf in reg_map.items()}
    bases = {r: V[r]['final4'] for r in reg_map}

    configs = [
        ('jv2_add_mild', 0.00, 0.16, 0.08, 0.28, 0.55, 0.45, 0.00, 0.00),
        ('jv2_add_med', 0.00, 0.20, 0.12, 0.34, 0.45, 0.55, 0.00, 0.00),
        ('jv2_add_strong', 0.00, 0.24, 0.16, 0.40, 0.40, 0.60, 0.00, 0.00),
        ('jv2_replace_50_50', 0.00, 0.12, 0.06, 0.22, 0.50, 0.50, 0.00, 0.00),
        ('jv2_replace_100', 0.00, 0.16, 0.10, 0.30, 0.00, 1.00, 0.00, 0.00),
        ('jv2_short_04', 0.04, 0.20, 0.12, 0.34, 0.40, 0.60, 0.00, 0.00),
        ('jv2_short_08', 0.08, 0.22, 0.14, 0.36, 0.35, 0.65, 0.00, 0.00),
        ('jv2_xv2_mix', 0.00, 0.22, 0.14, 0.36, 0.35, 0.50, 0.15, 0.00),
        ('jv2_xv2_hstu_mix', 0.00, 0.22, 0.14, 0.36, 0.35, 0.45, 0.12, 0.08),
        ('jv2_pure_plus_f4', 0.00, 0.20, 0.12, 0.32, 0.60, 0.40, 0.00, 0.00),
    ]

    best = None
    best_J = -1e9
    for cfg in configs:
        name, ws, wm, wl, wc, sr1, sjv2, sxv2, shs = cfg
        w_lut = np.array([ws, wm, wl, wc], dtype=np.float64)
        w_row = w_lut[va_seg_row]
        cands = {}
        for r in reg_map:
            d = V[r]
            hstu = 0.5 * (d['hstu_rf_s82'] + d['hstu_rf_s83'])
            comb = sr1 * d['r1_joint_s82'] + sjv2 * d['joint_v2_s82'] + sxv2 * d['xdec_v2_s82'] + shs * hstu
            cands[r] = d['alt10'] + w_row * comb
        rep = _audit(name, cands, bases, va_code, va_tgt, va_sc, va_uid, va_ts, va_seg_f)
        j_delta = (
            0.25 * rep['regimes']['pub_k4']['delta']
            + 0.55 * rep['regimes']['priv_k7']['delta']
            + 0.20 * rep['regimes']['x2off_k7']['delta']
        )
        print(
            f'[{name:18s}] pass={str(rep["pass_all_4"]):5s} '
            f'fresh={rep["regimes"]["fresh"]["delta"]:+.6f} '
            f'k4={rep["regimes"]["pub_k4"]["delta"]:+.6f} '
            f'k7={rep["regimes"]["priv_k7"]["delta"]:+.6f} '
            f'x2off={rep["regimes"]["x2off_k7"]["delta"]:+.6f} '
            f'hw={rep["min_hw"]}/6 dw={rep["min_dw"]}/3 J_d={j_delta:+.6f}',
            flush=True,
        )
        if rep['pass_all_4'] and j_delta > best_J:
            best_J = j_delta
            best = (cfg, rep)

    if best is None:
        print('\n[GATE] No config passed strict 4-regime gate over final4.', flush=True)
        return

    cfg, rep = best
    name, ws, wm, wl, wc, sr1, sjv2, sxv2, shs = cfg
    print(f'\n[WINNER] {name} PASSED strict 4-regime gate (J_delta={best_J:+.6f})!', flush=True)
    print(json.dumps(rep, indent=2), flush=True)

    with np.load(STORE / 'test/feeds.npz') as f:
        te_fid, te_uid, te_coff, te_hoff = f['feed_id'], f['user_id'], f['c_off'], f['h_off']
    with np.load(STORE / 'test/cand.npz') as c:
        te_item = c['item']
    te_M = np.diff(te_coff).astype(np.int64)
    te_H = np.diff(te_hoff).astype(np.int64)
    te_code = np.repeat(np.arange(len(te_fid), dtype=np.int64), te_M)
    te_M_row = np.repeat(te_M, te_M)
    te_seg_f = _make_segments(te_M, te_H, te_uid)
    te_seg_row = np.repeat(te_seg_f, te_M)
    te_key = pl.DataFrame({'feed_id': np.repeat(te_fid, te_M), 'item_id': te_item}).with_row_index('_r')

    td = _load_split(te_key, te_code, te_M_row, te_seg_row, 'test')
    w_lut = np.array([ws, wm, wl, wc], dtype=np.float64)
    hstu_t = 0.5 * (td['hstu_rf_s82'] + td['hstu_rf_s83'])
    comb_t = sr1 * td['r1_joint_s82'] + sjv2 * td['joint_v2_s82'] + sxv2 * td['xdec_v2_s82'] + shs * hstu_t
    final_te = td['alt10'] + w_lut[te_seg_row] * comb_t

    sample = pl.read_parquet(R6 / 'sample_submission.parquet').select('feed_id', 'item_id')
    fids_te = np.repeat(te_fid, te_M)
    clean_te = break_ties_fp32(fids_te, te_item, final_te)
    sub = sample.join(
        pl.DataFrame({'feed_id': fids_te, 'item_id': te_item, 'score': clean_te}), on=['feed_id', 'item_id'], how='left'
    )
    assert sub['score'].null_count() == 0

    out_path = SUB_DIR / 'final6_v2_gated.parquet'
    sub.write_parquet(out_path)
    ver = verify_submission_frame(sub, sample)
    audit = {
        'winner': name,
        'config': {
            'w_short': ws,
            'w_mid': wm,
            'w_long': wl,
            'w_anon_or_H0': wc,
            'r1_joint_s82': sr1,
            'joint_v2_s82': sjv2,
            'xdec_v2_s82': sxv2,
            'hstu_rf_avg': shs,
        },
        'gate_audit': rep,
        'verify_submission_frame': ver,
        'elapsed_sec': round(time.time() - t0, 1),
        'path': str(out_path),
    }
    (SUB_DIR / 'final6_v2_gated_audit.json').write_text(json.dumps(audit, indent=2))
    print(f'[SAVED] {out_path} | verify={ver}', flush=True)


if __name__ == '__main__':
    main()
