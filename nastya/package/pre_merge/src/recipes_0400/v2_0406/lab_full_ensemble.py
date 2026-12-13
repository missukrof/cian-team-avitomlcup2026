from __future__ import annotations

import os
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(os.environ.get('WORK_ROOT', '.'))
sys.path.insert(0, str(ROOT))

from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import break_ties_fp32, ndcg_pessimistic_per_feed, verify_submission_frame, zfeed
from recipes_0400.r6_ensemble_submit.judge_0400 import make_six_user_halves

R6 = ROOT / 'r6_prelim_work'
STORE = R6 / 'store'
SUB_DIR = R6 / 'submissions'


def _load_col(path: Path, key_df: pl.DataFrame, col: str = 'score') -> np.ndarray:
    d = pl.read_parquet(path).select(
        pl.col('feed_id').cast(pl.Int64),
        pl.col('item_id').cast(pl.Int64),
        pl.col(col).cast(pl.Float64).alias('s'),
    )
    j = key_df.join(d, on=['feed_id', 'item_id'], how='left').sort('_r')
    assert j['s'].null_count() == 0, f'Nulls in {path} col={col}'
    return j['s'].to_numpy()


def _make_segments(M: np.ndarray, H: np.ndarray, uid: np.ndarray) -> np.ndarray:
    seg = np.zeros(len(M), dtype=np.int32)
    seg[(M > 40) & (M <= 120)] = 1
    seg[M > 120] = 2
    seg[(uid == 0) | (H == 0)] = 3
    return seg


def _softmax_prob_by_feed(code: np.ndarray, s: np.ndarray, tau: float = 0.5) -> np.ndarray:
    nf = int(code.max()) + 1
    x = s / max(tau, 1e-4)
    mx = np.full(nf, -1e9, dtype=np.float64)
    np.maximum.at(mx, code, x)
    ex = np.exp(np.clip(x - mx[code], -30.0, 0.0))
    denom = np.bincount(code, weights=ex, minlength=nf)
    return ex / np.maximum(denom[code], 1e-12)


def _load_all_components(
    key_df: pl.DataFrame,
    code: np.ndarray,
    M_row: np.ndarray,
    seg_row: np.ndarray,
    suf: str,
    fm_w0: float,
    fm_clip: float,
    fm_dose: float,
    has_jv2_s83: bool,
) -> dict[str, np.ndarray]:
    alt_suf = 'val_k7' if suf == 'val_k7_x2off' else suf
    b96p = ROOT / f'interface/b96parts/b96parts_{alt_suf}.parquet'
    out: dict[str, np.ndarray] = {}
    for c in ('zform', 'zm5', 'zm6', 'fm', 'mean', 's'):
        out[f'b96_{c}'] = _load_col(b96p, key_df, c)

    out['b96'] = zfeed(code, out['b96_s'])
    out['f5t2'] = _load_col(ROOT / f'deliveries/f5t2/f5t2_{alt_suf}.parquet', key_df)
    out['e10j'] = zfeed(code, _load_col(R6 / f'alt10_parts/e10j80_{alt_suf}.parquet', key_df))
    out['e11j'] = zfeed(code, _load_col(R6 / f'alt10_parts/e11j82_{alt_suf}.parquet', key_df))
    out['ln_all6'] = zfeed(code, _load_col(ROOT / f'deliveries/ln_all6/ln_all6_{alt_suf}.parquet', key_df))
    out['e5_ns_T1'] = zfeed(code, _load_col(ROOT / f'e8ns/results/e5_ns_T1_{alt_suf}.parquet', key_df))
    out['skipmem'] = _load_col(ROOT / f'deliveries/skipmem/skipmem_{alt_suf}.parquet', key_df)
    out['cohist1'] = _load_col(ROOT / f'deliveries/cohist1/cohist1_{alt_suf}.parquet', key_df)

    run_names = [
        'r1_joint_s82',
        'r1_xdec_s82',
        'r2_cf_full_s82',
        'r2_cf_primary_s91',
        'r3_debiased_s82',
        'joint_v2_s82',
        'xdec_v2_s82',
        'hstu_rf_s82',
        'hstu_rf_s83',
    ]
    if has_jv2_s83:
        run_names.append('joint_v2_s83')

    for name in run_names:
        p = R6 / f'run_{name}/out/{name}_{suf}.parquet'
        if not p.exists() and suf == 'val_k7_x2off':
            p = R6 / f'run_{name}/out/{name}_val_k7.parquet'
        out[name] = zfeed(code, _load_col(p, key_df))

    out['alt10'] = (
        out['b96']
        + 0.3 * np.maximum(out['f5t2'], 0.0)
        + 0.05 * out['e10j']
        + 0.2 * (M_row > 120).astype(np.float64) * out['e11j']
    )
    w_lut = np.array([0.0, 0.12, 0.06, 0.22], dtype=np.float64)
    out['final4'] = out['alt10'] + w_lut[seg_row] * out['r1_joint_s82']
    return out


def _core96_with_zm(
    d: dict[str, np.ndarray],
    code: np.ndarray,
    zm_new: np.ndarray,
    fm_w0: float,
    fm_clip: float,
    fm_dose: float,
    fm_scale: float = 1.0,
) -> np.ndarray:
    inner = np.clip(zfeed(code, (1.0 + fm_w0) * zm_new + fm_scale * d['b96_fm']), -fm_clip, fm_clip)
    return zfeed(code, (1.0 - fm_dose) * d['b96_zform'] + fm_dose * inner)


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

    rep = {'name': name, 'regimes': {}, 'pass_strict': True, 'min_hw': 6, 'min_dw': 3}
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
            rep['pass_strict'] = False
        rep['min_hw'] = min(rep['min_hw'], hw)
        rep['min_dw'] = min(rep['min_dw'], dw)
    rep['J_delta'] = round(
        0.25 * rep['regimes']['pub_k4']['delta']
        + 0.55 * rep['regimes']['priv_k7']['delta']
        + 0.20 * rep['regimes']['x2off_k7']['delta'],
        6,
    )
    return rep


def _print_row(rep: dict):
    r = rep['regimes']
    print(
        f'[{rep["name"]:28s}] pass={str(rep["pass_strict"]):5s} '
        f'fresh={r["fresh"]["delta"]:+.6f} k4={r["pub_k4"]["delta"]:+.6f}({r["pub_k4"]["halves_won"]}/6) '
        f'k7={r["priv_k7"]["delta"]:+.6f}({r["priv_k7"]["halves_won"]}/6) '
        f'x2off={r["x2off_k7"]["delta"]:+.6f}({r["x2off_k7"]["halves_won"]}/6) '
        f'dw={rep["min_dw"]}/3 J_d={rep["J_delta"]:+.6f}',
        flush=True,
    )


def main():
    t0 = time.time()
    fm_meta = json.loads((ROOT / 'interface/b96parts/fm_w.json').read_text())
    fm_w0, fm_clip, fm_dose = float(fm_meta['FM_W'][0]), float(fm_meta['clip']), float(fm_meta['dose'])
    has_jv2_s83 = (R6 / 'run_joint_v2_s83/out/joint_v2_s83_val.parquet').exists() and (
        R6 / 'run_joint_v2_s83/out/joint_v2_s83_test.parquet'
    ).exists()
    print(f'[lab] fm_w0={fm_w0:.5f} clip={fm_clip} dose={fm_dose} has_joint_v2_s83={has_jv2_s83}', flush=True)

    with np.load(STORE / 'val/feeds.npz') as f:
        va_fid, va_uid, va_ts, va_coff, va_hoff = f['feed_id'], f['user_id'], f['ts'], f['c_off'], f['h_off']
    with np.load(STORE / 'val/cand.npz') as c:
        va_item, va_f, va_tgt = c['item'], c['f'].astype(np.float32), c['tgt'].astype(np.float64)
    va_M = np.diff(va_coff).astype(np.int64)
    va_H = np.diff(va_hoff).astype(np.int64)
    va_code = np.repeat(np.arange(len(va_fid), dtype=np.int64), va_M)
    va_M_row = np.repeat(va_M, va_M)
    va_seg_f = _make_segments(va_M, va_H, va_uid)
    va_seg_row = np.repeat(va_seg_f, va_M)
    va_sc = scored_feed_mask(va_fid, va_uid, va_ts)
    va_key = pl.DataFrame({'feed_id': np.repeat(va_fid, va_M), 'item_id': va_item}).with_row_index('_r')

    reg_map = {'fresh': 'val', 'pub_k4': 'val_k4', 'priv_k7': 'val_k7', 'x2off_k7': 'val_k7_x2off'}
    V = {
        r: _load_all_components(va_key, va_code, va_M_row, va_seg_row, suf, fm_w0, fm_clip, fm_dose, has_jv2_s83)
        for r, suf in reg_map.items()
    }
    bases = {r: V[r]['final4'] for r in reg_map}

    ctrl = _core96_with_zm(V['fresh'], va_code, V['fresh']['b96_zm5'], fm_w0, fm_clip, fm_dose)
    print(f'[control] core96(zm5) vs z(base96) max|diff| = {np.abs(ctrl - V["fresh"]["b96"]).max():.2e}', flush=True)

    for k in ('b96_zform', 'b96_zm5', 'b96_zm6', 'b96_mean', 'b96'):
        sf = ndcg_pessimistic_per_feed(va_code, va_tgt, V['fresh'][k])[va_sc].mean()
        s4 = ndcg_pessimistic_per_feed(va_code, va_tgt, V['pub_k4'][k])[va_sc].mean()
        s7 = ndcg_pessimistic_per_feed(va_code, va_tgt, V['priv_k7'][k])[va_sc].mean()
        print(f'  [b96part {k:10s}] fresh={sf:.6f} k4={s4:.6f} k7={s7:.6f}', flush=True)

    print('\n=== EXP 1: Core96 Internal Neural Core Upgrade (BEFORE fm + zform) ===', flush=True)
    w_f4 = np.array([0.0, 0.12, 0.06, 0.22])[va_seg_row]

    def _build_from_zm(zm_fn, fm_scale=1.0, add_f4_r1=True, f5_w=0.3, skip_w=0.0, coh_w=0.0):
        cands = {}
        for r in reg_map:
            d = V[r]
            c96 = _core96_with_zm(d, va_code, zm_fn(d), fm_w0, fm_clip, fm_dose, fm_scale=fm_scale)
            sc = (
                c96
                + f5_w * np.maximum(d['f5t2'], 0.0)
                + 0.05 * d['e10j']
                + 0.2 * (va_M_row > 120).astype(np.float64) * d['e11j']
            )
            if add_f4_r1:
                sc = sc + w_f4 * d['r1_joint_s82']
            if skip_w != 0.0:
                sc = sc + skip_w * d['skipmem']
            if coh_w != 0.0:
                sc = sc + coh_w * d['cohist1']
            cands[r] = sc
        return cands

    exp1_specs = [
        ('core_zm6', lambda d: d['b96_zm6'], 1.0, True, 0.3, 0.0, 0.0),
        ('core_zm6_f5_35', lambda d: d['b96_zm6'], 1.0, True, 0.35, 0.0, 0.0),
        (
            'core_zm5_plus_jv2_15',
            lambda d: zfeed(va_code, 0.85 * d['b96_zm5'] + 0.15 * d['joint_v2_s82']),
            1.0,
            True,
            0.3,
            0.0,
            0.0,
        ),
        (
            'core_zm5_plus_jv2_25',
            lambda d: zfeed(va_code, 0.75 * d['b96_zm5'] + 0.25 * d['joint_v2_s82']),
            1.0,
            True,
            0.3,
            0.0,
            0.0,
        ),
        (
            'core_zm6_plus_jv2_15',
            lambda d: zfeed(va_code, 0.85 * d['b96_zm6'] + 0.15 * d['joint_v2_s82']),
            1.0,
            True,
            0.3,
            0.0,
            0.0,
        ),
        (
            'core_zm6_plus_r1jv2',
            lambda d: zfeed(va_code, 0.80 * d['b96_zm6'] + 0.10 * d['joint_v2_s82'] + 0.10 * d['r1_joint_s82']),
            1.0,
            True,
            0.3,
            0.0,
            0.0,
        ),
        (
            'core_zm6_plus_v2pool',
            lambda d: zfeed(
                va_code,
                0.80 * d['b96_zm6']
                + 0.08 * d['joint_v2_s82']
                + 0.04 * d['xdec_v2_s82']
                + 0.04 * d['r3_debiased_s82']
                + 0.04 * 0.5 * (d['hstu_rf_s82'] + d['hstu_rf_s83']),
            ),
            1.0,
            True,
            0.3,
            0.0,
            0.0,
        ),
        (
            'core_zm6_plus_ln_e5',
            lambda d: zfeed(va_code, 0.80 * d['b96_zm6'] + 0.10 * d['ln_all6'] + 0.10 * d['e5_ns_T1']),
            1.0,
            True,
            0.3,
            0.0,
            0.0,
        ),
        (
            'core_zm6_full_mega',
            lambda d: zfeed(
                va_code,
                0.72 * d['b96_zm6']
                + 0.08 * d['joint_v2_s82']
                + 0.06 * d['ln_all6']
                + 0.06 * d['e5_ns_T1']
                + 0.04 * d['xdec_v2_s82']
                + 0.04 * 0.5 * (d['hstu_rf_s82'] + d['hstu_rf_s83']),
            ),
            1.0,
            True,
            0.3,
            0.0,
            0.0,
        ),
        ('core_zm6_skip05', lambda d: d['b96_zm6'], 1.0, True, 0.3, 0.5, 0.0),
        ('core_zm6_fm085', lambda d: d['b96_zm6'], 0.85, True, 0.3, 0.0, 0.0),
        ('core_zm6_fm115', lambda d: d['b96_zm6'], 1.15, True, 0.3, 0.0, 0.0),
    ]
    if has_jv2_s83:
        exp1_specs.append(
            (
                'core_zm6_jv2_82_83',
                lambda d: zfeed(va_code, 0.78 * d['b96_zm6'] + 0.11 * d['joint_v2_s82'] + 0.11 * d['joint_v2_s83']),
                1.0,
                True,
                0.3,
                0.0,
                0.0,
            )
        )
        exp1_specs.append(
            (
                'core_zm5_jv2_82_83',
                lambda d: zfeed(va_code, 0.78 * d['b96_zm5'] + 0.11 * d['joint_v2_s82'] + 0.11 * d['joint_v2_s83']),
                1.0,
                True,
                0.3,
                0.0,
                0.0,
            )
        )

    all_results = []
    for name, zm_fn, fms, add_r1, f5w, skw, chw in exp1_specs:
        cands = _build_from_zm(zm_fn, fm_scale=fms, add_f4_r1=add_r1, f5_w=f5w, skip_w=skw, coh_w=chw)
        rep = _audit(name, cands, bases, va_code, va_tgt, va_sc, va_uid, va_ts, va_seg_f)
        _print_row(rep)
        all_results.append((rep, cands))

    print('\n=== EXP 2: Top-10 Sharpened Probability-Pool (Softmax Mixture) ===', flush=True)
    for tau in (0.35, 0.50, 0.70):
        for alpha in (0.08, 0.15, 0.25):
            cands = {}
            for r in reg_map:
                d = V[r]
                pf4 = _softmax_prob_by_feed(va_code, zfeed(va_code, d['final4']), tau=tau)
                pjv = _softmax_prob_by_feed(va_code, d['joint_v2_s82'], tau=tau)
                pln = _softmax_prob_by_feed(va_code, d['ln_all6'], tau=tau)
                pe5 = _softmax_prob_by_feed(va_code, d['e5_ns_T1'], tau=tau)
                pxv = _softmax_prob_by_feed(va_code, d['xdec_v2_s82'], tau=tau)
                phs = _softmax_prob_by_feed(va_code, 0.5 * (d['hstu_rf_s82'] + d['hstu_rf_s83']), tau=tau)
                pool_p = 0.30 * pjv + 0.25 * pln + 0.25 * pe5 + 0.10 * pxv + 0.10 * phs
                if has_jv2_s83:
                    pj3 = _softmax_prob_by_feed(va_code, d['joint_v2_s83'], tau=tau)
                    pool_p = 0.25 * pjv + 0.25 * pj3 + 0.20 * pln + 0.15 * pe5 + 0.08 * pxv + 0.07 * phs
                cands[r] = np.log(np.maximum((1.0 - alpha) * pf4 + alpha * pool_p, 1e-12))
            rep = _audit(f'probpool_t{tau}_a{alpha}', cands, bases, va_code, va_tgt, va_sc, va_uid, va_ts, va_seg_f)
            _print_row(rep)
            all_results.append((rep, cands))

    print('\n=== EXP 3: 5-fold User-OOF Differentiable Residual ListNet+Pairwise Meta-Combiner ===', flush=True)
    feat_keys = [
        'b96_zform',
        'b96_zm5',
        'b96_zm6',
        'b96_fm',
        'f5t2',
        'e10j',
        'e11j',
        'ln_all6',
        'e5_ns_T1',
        'r1_joint_s82',
        'joint_v2_s82',
        'r1_xdec_s82',
        'r3_debiased_s82',
        'xdec_v2_s82',
        'hstu_rf_s82',
        'hstu_rf_s83',
        'r2_cf_full_s82',
    ]
    if has_jv2_s83:
        feat_keys.append('joint_v2_s83')

    def _build_X(d: dict[str, np.ndarray], M_r: np.ndarray, H_r: np.ndarray, u0_r: np.ndarray) -> np.ndarray:
        cols = []
        for k in feat_keys:
            if k in ('f5t2', 'b96_fm'):
                cols.append(np.clip(d[k], -5.0, 5.0))
                if k == 'f5t2':
                    cols.append(np.maximum(d[k], 0.0))
                    cols.append(np.minimum(d[k], 0.0))
            else:
                cols.append(zfeed(va_code, d[k]))

        zf4 = zfeed(va_code, d['final4'])
        stack = np.column_stack([d['joint_v2_s82'], d['ln_all6'], d['e5_ns_T1'], d['xdec_v2_s82'], d['r1_joint_s82']])
        cols.extend(
            [
                zf4,
                stack.mean(axis=1) - zf4,
                stack.std(axis=1),
                (M_r <= 40).astype(np.float64),
                ((M_r > 40) & (M_r <= 120)).astype(np.float64),
                (M_r > 120).astype(np.float64),
                ((u0_r > 0.5) | (H_r == 0)).astype(np.float64),
            ]
        )
        return np.column_stack(cols).astype(np.float32)

    va_H_row = np.repeat(va_H, va_M)
    va_u0_row = np.repeat((va_uid == 0).astype(np.float32), va_M)
    X_all = {r: _build_X(V[r], va_M_row, va_H_row, va_u0_row) for r in reg_map}
    in_dim = X_all['fresh'].shape[1]

    u_hash = (np.abs(va_uid.astype(np.int64)) * np.int64(2654435761) + va_fid.astype(np.int64) * (va_uid == 0)) % 5
    has_clk = np.add.reduceat((va_tgt > 0.5).astype(np.int32), va_coff[:-1]) > 0

    class ResidualLinearGate(nn.Module):
        """Zero-initialized linear + segment-gated residual over final4 (strong L2 reg -> cannot overfit!)."""

        def __init__(self, d_in: int):
            super().__init__()
            self.w_glob = nn.Linear(d_in, 1, bias=False)
            self.w_seg = nn.Linear(d_in, 4, bias=False)
            nn.init.zeros_(self.w_glob.weight)
            nn.init.zeros_(self.w_seg.weight)

        def forward(self, x: torch.Tensor, base: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
            dg = self.w_glob(x).squeeze(-1)
            ds = self.w_seg(x).gather(1, seg.unsqueeze(-1)).squeeze(-1)
            return base + dg + 0.5 * ds

    K_PAD = 64
    nf = len(va_fid)

    def _pack_topK(reg: str):
        base_z = zfeed(va_code, V[reg]['final4'])
        X = X_all[reg]
        Xp = np.zeros((nf, K_PAD, in_dim), dtype=np.float32)
        bp = np.full((nf, K_PAD), -1e4, dtype=np.float32)
        yp = np.zeros((nf, K_PAD), dtype=np.float32)
        mp = np.zeros((nf, K_PAD), dtype=np.float32)
        for i in range(nf):
            a, b = int(va_coff[i]), int(va_coff[i + 1])
            m = b - a
            if m <= K_PAD:
                idx = np.arange(a, b)
            else:
                loc = np.argpartition(base_z[a:b], -K_PAD)[-K_PAD:]
                idx = a + loc
            L = len(idx)
            Xp[i, :L] = X[idx]
            bp[i, :L] = base_z[idx]
            yp[i, :L] = (va_tgt[idx] > 0.5).astype(np.float32)
            mp[i, :L] = 1.0
        return torch.from_numpy(Xp), torch.from_numpy(bp), torch.from_numpy(yp), torch.from_numpy(mp)

    pack_k4 = _pack_topK('pub_k4')
    pack_k7 = _pack_topK('priv_k7')
    seg_t = torch.from_numpy(va_seg_f.astype(np.int64))

    for wd in (0.10, 0.30, 1.0):
        oof_E3 = {r: np.zeros(len(va_code), dtype=np.float64) for r in reg_map}
        for fk in range(5):
            torch.manual_seed(82 + fk)
            tr_idx = np.flatnonzero((u_hash != fk) & has_clk)
            va_mask_r = (u_hash == fk)[va_code]
            model = ResidualLinearGate(in_dim)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=wd)

            for ep in range(25):
                perm = np.random.default_rng(82 + fk * 100 + ep).permutation(tr_idx)
                for bi in range(0, len(perm), 256):
                    fi = perm[bi : bi + 256]
                    loss_tot = 0.0
                    for Xp, bp, yp, mp in (pack_k4, pack_k7):
                        xb = Xp[fi]
                        bb = bp[fi]
                        yb = yp[fi]
                        mb = mp[fi]
                        sb = seg_t[fi].unsqueeze(1).expand(-1, K_PAD)
                        scores = model(xb.reshape(-1, in_dim), bb.reshape(-1), sb.reshape(-1)).reshape(len(fi), K_PAD)
                        scores = scores.masked_fill(mb < 0.5, -1e9)

                        logp = F.log_softmax(scores, dim=-1)
                        y_sum = yb.sum(dim=-1, keepdim=True).clamp(min=1.0)
                        y_dist = yb / y_sum
                        valid = (yb.sum(dim=-1) > 0).float()
                        ln_loss = (-(y_dist * logp).sum(dim=-1) * valid).sum() / valid.sum().clamp(min=1.0)
                        loss_tot = loss_tot + ln_loss
                    opt.zero_grad()
                    loss_tot.backward()
                    opt.step()

            model.eval()
            with torch.no_grad():
                seg_r_t = torch.from_numpy(va_seg_row[va_mask_r].astype(np.int64))
                for r in reg_map:
                    xr = torch.from_numpy(X_all[r][va_mask_r])
                    br = torch.from_numpy(zfeed(va_code, V[r]['final4'])[va_mask_r].astype(np.float32))
                    oof_E3[r][va_mask_r] = model(xr, br, seg_r_t).numpy().astype(np.float64)

        rep = _audit(f'res_listnet_wd{wd}', oof_E3, bases, va_code, va_tgt, va_sc, va_uid, va_ts, va_seg_f)
        _print_row(rep)
        all_results.append((rep, oof_E3))

    all_results.sort(key=lambda x: (x[0]['pass_strict'], x[0]['J_delta']), reverse=True)
    print('\n=== TOP 5 CANDIDATES BY (PASS_STRICT, J_DELTA) ===', flush=True)
    for rep, _ in all_results[:5]:
        _print_row(rep)
    print(f'Elapsed: {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
