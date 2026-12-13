from __future__ import annotations

import os
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

ROOT = Path(os.environ.get('WORK_ROOT', '.'))
sys.path.insert(0, str(ROOT))

from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import break_ties_fp32, verify_submission_frame, zfeed
from recipes_0400.v2_0406.build_final6_trust_region import (
    R6,
    STORE,
    SUB_DIR,
    ResidualGateNet,
    _audit_6h,
    _build_clean_X,
    _make_segments,
    _top1_flip,
)
from recipes_0400.v3_0410.build_final7_record import _load_split_v7


def _within_cat_z(code: np.ndarray, cat: np.ndarray, x: np.ndarray) -> np.ndarray:
    key = code.astype(np.int64) * 1000003 + (cat.astype(np.int64) & 0xFFFFF)
    _, inv = np.unique(key, return_inverse=True)
    ng = int(inv.max()) + 1 if len(inv) else 0
    cnt = np.bincount(inv, minlength=ng).astype(np.float64)
    mean = np.bincount(inv, weights=x, minlength=ng) / np.maximum(cnt, 1.0)
    diff = x - mean[inv]
    std = np.sqrt(np.maximum(np.bincount(inv, weights=diff * diff, minlength=ng) / np.maximum(cnt, 1.0), 1e-12))
    return np.clip(diff / std[inv], -5.0, 5.0)


def _gap_to_max(code: np.ndarray, x: np.ndarray, nf: int) -> np.ndarray:
    mx = np.full(nf, -1e9, dtype=np.float64)
    np.maximum.at(mx, code, x)
    return np.clip(x - mx[code], -10.0, 0.0)


def _build_X_exact_f6_plus(
    d: dict[str, np.ndarray],
    code: np.ndarray,
    M_row: np.ndarray,
    H_row: np.ndarray,
    u0_row: np.ndarray,
    *,
    add_xdec83: bool,
    add_hawkes_neg: bool,
) -> tuple[np.ndarray, list[str]]:
    X0, names0 = _build_clean_X(d, code, M_row, H_row, u0_row, include_e5_ns=True)
    extra_cols, extra_names = [], []
    zf4 = zfeed(code, d['final4'])
    if add_xdec83:
        x83 = zfeed(code, d['xdec_v2_s83'])
        extra_cols.append(x83)
        extra_names.append('xdec_v2_s83')
        extra_cols.append(x83 - zf4)
        extra_names.append('xdec83_minus_f4')
    if add_hawkes_neg:
        h_neg = np.clip(np.minimum(d['f5_hawkes_v3'], 0.0), -5.0, 0.0)
        extra_cols.append(h_neg)
        extra_names.append('f5_hawkes_v3_neg')
    if not extra_cols:
        return X0, names0
    X = np.nan_to_num(np.column_stack([X0, *extra_cols]).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return X, names0 + extra_names


def main():
    t0 = time.time()
    with np.load(STORE / 'val/feeds.npz') as f:
        va_fid, va_uid, va_ts, va_coff, va_hoff = f['feed_id'], f['user_id'], f['ts'], f['c_off'], f['h_off']
    with np.load(STORE / 'val/cand.npz') as c:
        va_item, va_cat, va_tgt = c['item'], c['cat'], c['tgt'].astype(np.float64)
    va_M = np.diff(va_coff).astype(np.int64)
    va_H = np.diff(va_hoff).astype(np.int64)
    va_code = np.repeat(np.arange(len(va_fid), dtype=np.int64), va_M)
    va_M_row = np.repeat(va_M, va_M)
    va_H_row = np.repeat(va_H, va_M)
    va_u0_row = np.repeat((va_uid == 0).astype(np.float32), va_M)
    va_seg_f = _make_segments(va_M, va_H, va_uid)
    va_seg_row = np.repeat(va_seg_f, va_M)
    va_sc = scored_feed_mask(va_fid, va_uid, va_ts)
    va_key = pl.DataFrame({'feed_id': np.repeat(va_fid, va_M), 'item_id': va_item}).with_row_index('_r')

    reg_map = {'fresh': 'val', 'pub_k4': 'val_k4', 'priv_k7': 'val_k7', 'x2off_k7': 'val_k7_x2off'}
    V = {r: _load_split_v7(va_key, va_code, va_M_row, va_seg_row, suf) for r, suf in reg_map.items()}
    bases = {r: V[r]['final4'] for r in reg_map}
    bases_z = {r: zfeed(va_code, bases[r]) for r in reg_map}

    u_hash = (np.abs(va_uid.astype(np.int64)) * np.int64(2654435761) + va_fid.astype(np.int64) * (va_uid == 0)) % 5
    has_clk = np.add.reduceat((va_tgt > 0.5).astype(np.int32), va_coff[:-1]) > 0
    seg_t = torch.from_numpy(va_seg_f.astype(np.int64))
    nf = len(va_fid)
    K_PAD = 64
    non_cold_va = (va_seg_row != 3).astype(np.float64)

    def _fit_oof_from_X(
        X_val: dict[str, np.ndarray],
        base_dict: dict[str, np.ndarray],
        wd: float,
        use_seg: bool,
        seeds: tuple[int, ...],
        epochs: int = 25,
    ):
        d_in = next(iter(X_val.values())).shape[1]

        def _pack(reg: str):
            bz = base_dict[reg]
            X = X_val[reg]
            Xp = np.zeros((nf, K_PAD, d_in), dtype=np.float32)
            bp = np.full((nf, K_PAD), -1e4, dtype=np.float32)
            yp = np.zeros((nf, K_PAD), dtype=np.float32)
            mp = np.zeros((nf, K_PAD), dtype=np.float32)
            for i in range(nf):
                a, b = int(va_coff[i]), int(va_coff[i + 1])
                idx = np.arange(a, b) if (b - a) <= K_PAD else (a + np.argpartition(bz[a:b], -K_PAD)[-K_PAD:])
                L = len(idx)
                Xp[i, :L], bp[i, :L], yp[i, :L], mp[i, :L] = (
                    X[idx],
                    bz[idx],
                    (va_tgt[idx] > 0.5).astype(np.float32),
                    1.0,
                )
            return torch.from_numpy(Xp), torch.from_numpy(bp), torch.from_numpy(yp), torch.from_numpy(mp)

        packs = [_pack('pub_k4'), _pack('priv_k7')]
        oof_delta = {r: np.zeros(len(va_code), dtype=np.float64) for r in reg_map}
        models = []
        for fk in range(5):
            tr_idx = np.flatnonzero((u_hash != fk) & has_clk & (va_seg_f != 3))
            va_mask_r = (u_hash == fk)[va_code]
            sr = torch.from_numpy(va_seg_row[va_mask_r].astype(np.int64))
            for sd in seeds:
                torch.manual_seed(sd + fk)
                model = ResidualGateNet(d_in, use_seg=use_seg)
                opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=wd)
                for ep in range(epochs):
                    perm = np.random.default_rng(sd + fk * 100 + ep).permutation(tr_idx)
                    for bi in range(0, len(perm), 256):
                        fi = perm[bi : bi + 256]
                        loss_tot = 0.0
                        for Xp, bp, yp, mp in packs:
                            xb, bb, yb, mb = Xp[fi], bp[fi], yp[fi], mp[fi]
                            sb = seg_t[fi].unsqueeze(1).expand(-1, K_PAD)
                            scores = model(xb.reshape(-1, d_in), bb.reshape(-1), sb.reshape(-1)).reshape(len(fi), K_PAD)
                            sm = scores.masked_fill(mb < 0.5, -1e9)
                            logp = F.log_softmax(sm, dim=-1)
                            ys = yb.sum(dim=-1, keepdim=True).clamp(min=1.0)
                            valid = (yb.sum(dim=-1) > 0).float()
                            loss_tot = loss_tot + (-(yb / ys * logp).sum(dim=-1) * valid).sum() / valid.sum().clamp(
                                min=1.0
                            )
                        opt.zero_grad()
                        loss_tot.backward()
                        opt.step()
                model.eval()
                models.append(model)
                with torch.no_grad():
                    for r in reg_map:
                        xr = torch.from_numpy(X_val[r][va_mask_r])
                        oof_delta[r][va_mask_r] += model.delta(xr, sr).numpy().astype(np.float64) / float(len(seeds))
        return oof_delta, models

    X_f6 = {}
    for r in reg_map:
        X_f6[r], f6_names = _build_X_exact_f6_plus(
            V[r], va_code, va_M_row, va_H_row, va_u0_row, add_xdec83=False, add_hawkes_neg=False
        )
    f6_d, f6_models = _fit_oof_from_X(X_f6, bases_z, wd=0.5, use_seg=True, seeds=(82,))
    real_f6 = {r: bases_z[r] + 0.35 * non_cold_va * f6_d[r] for r in reg_map}
    real_f6_z = {r: zfeed(va_code, real_f6[r]) for r in reg_map}
    rep_f6 = _audit_6h(
        'REAL_final6_0.39924', real_f6, bases, va_code, va_tgt, va_sc, va_uid, va_fid, va_ts, va_seg_f, va_coff
    )
    print(
        f'=== REAL final6 (0.39924 LB): J_d={rep_f6["J_delta"]:+.6f} '
        f'fresh={rep_f6["regimes"]["fresh"]["delta"]:+.6f}({rep_f6["regimes"]["fresh"]["halves_won"]}/6) '
        f'k4={rep_f6["regimes"]["pub_k4"]["delta"]:+.6f}({rep_f6["regimes"]["pub_k4"]["halves_won"]}/6) '
        f'k7={rep_f6["regimes"]["priv_k7"]["delta"]:+.6f}({rep_f6["regimes"]["priv_k7"]["halves_won"]}/6,t={rep_f6["regimes"]["priv_k7"]["t_stat"]:.2f}) '
        f'x2off={rep_f6["regimes"]["x2off_k7"]["delta"]:+.6f}({rep_f6["regimes"]["x2off_k7"]["halves_won"]}/6) '
        f'flip={rep_f6["regimes"]["priv_k7"]["top1_flip_rate"]:.3f} ===',
        flush=True,
    )

    best = None

    def _eval_cand(name: str, cands: dict[str, np.ndarray], payload: dict):
        nonlocal best
        rep4 = _audit_6h(name, cands, bases, va_code, va_tgt, va_sc, va_uid, va_fid, va_ts, va_seg_f, va_coff)
        rep6 = _audit_6h(
            f'{name}_vs_f6', cands, real_f6, va_code, va_tgt, va_sc, va_uid, va_fid, va_ts, va_seg_f, va_coff
        )
        rg4, rg6 = rep4['regimes'], rep6['regimes']
        strict_beat_f6 = (
            rep4['pass_6_6']
            and rg4['priv_k7']['top1_flip_rate'] <= 0.105
            and rg6['fresh']['delta'] > 0
            and rg6['pub_k4']['delta'] > 0
            and rg6['priv_k7']['delta'] > 0
            and rg6['x2off_k7']['delta'] >= 0
            and rep6['min_hw'] >= 5
        )
        print(
            f'  [{name:34s}] 6/6={str(rep4["pass_6_6"]):5s} BEAT_F6={str(strict_beat_f6):5s} '
            f'J4={rep4["J_delta"]:+.6f} flip4={rg4["priv_k7"]["top1_flip_rate"]:.3f} | '
            f'vs_REAL_f6: fresh={rg6["fresh"]["delta"]:+.6f} k4={rg6["pub_k4"]["delta"]:+.6f}({rg6["pub_k4"]["halves_won"]}/6) '
            f'k7={rg6["priv_k7"]["delta"]:+.6f}({rg6["priv_k7"]["halves_won"]}/6,t={rg6["priv_k7"]["t_stat"]:.2f}) '
            f'x2off={rg6["x2off_k7"]["delta"]:+.6f}({rg6["x2off_k7"]["halves_won"]}/6) J6={rep6["J_delta"]:+.6f} min_hw6={rep6["min_hw"]}/6',
            flush=True,
        )
        if strict_beat_f6:
            key = (rep6['min_hw'], rep6['min_dw'], rep6['J_delta'])
            if best is None or key > best[0]:
                best = (key, name, rep4, rep6, payload)

    f6_d5, f6_m5 = _fit_oof_from_X(X_f6, bases_z, wd=0.5, use_seg=True, seeds=(82, 182, 282, 382, 482))
    print('\n=== M0: Exact final6 (5-seed bag variance reduction) ===', flush=True)
    for g in (0.35, 0.40):
        _eval_cand(
            f'M0_f6_5seed_g{g:.2f}',
            {r: bases_z[r] + g * non_cold_va * f6_d5[r] for r in reg_map},
            {'kind': 'direct', 'add_xdec83': False, 'add_hawkes_neg': False, 'models': f6_m5, 'gamma': g},
        )

    X_m1 = {}
    for r in reg_map:
        X_m1[r], m1_names = _build_X_exact_f6_plus(
            V[r], va_code, va_M_row, va_H_row, va_u0_row, add_xdec83=True, add_hawkes_neg=False
        )
    m1_d, m1_models = _fit_oof_from_X(X_m1, bases_z, wd=0.5, use_seg=True, seeds=(82, 182, 282, 382, 482))
    print('\n=== M1: Exact final6 (use_seg=True, wd=0.5) + xdec_v2_s83 ===', flush=True)
    for g in (0.30, 0.35, 0.40):
        _eval_cand(
            f'M1_f6_x83_g{g:.2f}',
            {r: bases_z[r] + g * non_cold_va * m1_d[r] for r in reg_map},
            {'kind': 'direct', 'add_xdec83': True, 'add_hawkes_neg': False, 'models': m1_models, 'gamma': g},
        )

    X_m2 = {}
    for r in reg_map:
        X_m2[r], m2_names = _build_X_exact_f6_plus(
            V[r], va_code, va_M_row, va_H_row, va_u0_row, add_xdec83=True, add_hawkes_neg=True
        )
    m2_d, m2_models = _fit_oof_from_X(X_m2, bases_z, wd=0.5, use_seg=True, seeds=(82, 182, 282, 382, 482))
    print('\n=== M2: Exact final6 (use_seg=True, wd=0.5) + xdec_v2_s83 + hawkes_neg ===', flush=True)
    for g in (0.30, 0.35, 0.40):
        _eval_cand(
            f'M2_f6_x83_hneg_g{g:.2f}',
            {r: bases_z[r] + g * non_cold_va * m2_d[r] for r in reg_map},
            {'kind': 'direct', 'add_xdec83': True, 'add_hawkes_neg': True, 'models': m2_models, 'gamma': g},
        )

    def _build_X_m3(
        d: dict[str, np.ndarray], f6z: np.ndarray, code: np.ndarray, cat: np.ndarray, nf_loc: int
    ) -> tuple[np.ndarray, list[str]]:
        x83 = zfeed(code, d['xdec_v2_s83'])
        gb = zfeed(code, d['gbdt_300k_s82'])
        h_neg = np.clip(np.minimum(d['f5_hawkes_v3'], 0.0), -5.0, 0.0)
        h_raw = np.clip(d['f5_hawkes_v3'], -5.0, 5.0)
        gap_f6 = _gap_to_max(code, f6z, nf_loc)
        wcat_f6 = _within_cat_z(code, cat, f6z)
        wcat_x83 = _within_cat_z(code, cat, x83)
        cols = [
            x83 - f6z,
            gb - f6z,
            h_neg,
            h_raw,
            gap_f6,
            wcat_f6,
            wcat_x83 - wcat_f6,
            (x83 - f6z) * (gap_f6 > -1.5).astype(np.float64),
        ]
        names = ['x83_m_f6', 'gb_m_f6', 'h_neg', 'h_raw', 'gap_f6', 'wcat_f6', 'wcat_x83_m_f6', 'x83_top_band']
        return np.nan_to_num(np.column_stack(cols).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), names

    X_m3 = {r: _build_X_m3(V[r], real_f6_z[r], va_code, va_cat, nf)[0] for r in reg_map}
    m3_d, m3_models = _fit_oof_from_X(X_m3, real_f6_z, wd=1.5, use_seg=False, seeds=(82, 182, 282, 382, 482))
    print(
        '\n=== M3: Direct Trust-Region Residual Anchored on REAL final6 (x83 + hawkes + gbdt + listwise) ===',
        flush=True,
    )
    for g in (0.15, 0.25, 0.35, 0.50):
        _eval_cand(
            f'M3_anchor_f6_g{g:.2f}',
            {r: real_f6_z[r] + g * non_cold_va * m3_d[r] for r in reg_map},
            {'kind': 'anchor_f6', 'models': m3_models, 'gamma': g},
        )

    print('\n=== M4: Ultra-Clean Zero-Overfit Linear Additions over REAL final6 ===', flush=True)
    for wx, wh in ((0.05, 0.0), (0.08, 0.0), (0.12, 0.0), (0.06, 0.04), (0.08, 0.06), (0.0, 0.05)):
        cands_m4 = {
            r: real_f6_z[r]
            + non_cold_va
            * (
                wx * (zfeed(va_code, V[r]['xdec_v2_s83']) - real_f6_z[r])
                + wh * np.clip(np.minimum(V[r]['f5_hawkes_v3'], 0.0), -5.0, 0.0)
            )
            for r in reg_map
        }
        _eval_cand(f'M4_clean_wx{wx:.2f}_wh{wh:.2f}', cands_m4, {'kind': 'linear_f6', 'wx': wx, 'wh': wh})

    if best is None:
        print(
            '\n[VERDICT] NO candidate from currently ready models cleared the strict gate over REAL final6 (0.39924). Keep final6_v2_record_verified.parquet as active record!',
            flush=True,
        )
        return

    _, win_name, rep4, rep6, payload = best
    print(
        f'\n=== STRICT WINNER OVER REAL FINAL6: {win_name} (J_vs_f4={rep4["J_delta"]:+.6f}, J_vs_f6={rep6["J_delta"]:+.6f}, min_hw_vs_f6={rep6["min_hw"]}/6) ===',
        flush=True,
    )

    with np.load(STORE / 'test/feeds.npz') as f:
        te_fid, te_uid, te_coff, te_hoff = f['feed_id'], f['user_id'], f['c_off'], f['h_off']
    with np.load(STORE / 'test/cand.npz') as c:
        te_item, te_cat = c['item'], c['cat']
    te_M = np.diff(te_coff).astype(np.int64)
    te_H = np.diff(te_hoff).astype(np.int64)
    te_code = np.repeat(np.arange(len(te_fid), dtype=np.int64), te_M)
    te_M_row = np.repeat(te_M, te_M)
    te_H_row = np.repeat(te_H, te_M)
    te_u0_row = np.repeat((te_uid == 0).astype(np.float32), te_M)
    te_seg_f = _make_segments(te_M, te_H, te_uid)
    te_seg_row = np.repeat(te_seg_f, te_M)
    te_key = pl.DataFrame({'feed_id': np.repeat(te_fid, te_M), 'item_id': te_item}).with_row_index('_r')

    td = _load_split_v7(te_key, te_code, te_M_row, te_seg_row, 'test')
    bz_te = zfeed(te_code, td['final4'])
    non_cold_te = (te_seg_row != 3).astype(np.float64)
    seg_te_t = torch.from_numpy(te_seg_row.astype(np.int64))

    f6_sub = pl.read_parquet(SUB_DIR / 'final6_v2_record_verified.parquet')
    f6_te_raw = (
        te_key.join(
            f6_sub.select(
                pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col('score').cast(pl.Float64)
            ),
            on=['feed_id', 'item_id'],
            how='left',
        )
        .sort('_r')['score']
        .to_numpy()
    )
    f6_te_z = zfeed(te_code, f6_te_raw)

    if payload['kind'] == 'direct':
        X_te, _ = _build_X_exact_f6_plus(
            td,
            te_code,
            te_M_row,
            te_H_row,
            te_u0_row,
            add_xdec83=payload['add_xdec83'],
            add_hawkes_neg=payload['add_hawkes_neg'],
        )
        xr_te = torch.from_numpy(X_te)
        with torch.no_grad():
            delta_te = np.mean([m.delta(xr_te, seg_te_t).numpy().astype(np.float64) for m in payload['models']], axis=0)
        final_te = bz_te + payload['gamma'] * non_cold_te * delta_te
    elif payload['kind'] == 'anchor_f6':
        X_te, _ = _build_X_m3(td, f6_te_z, te_code, te_cat, len(te_fid))
        xr_te = torch.from_numpy(X_te)
        with torch.no_grad():
            delta_te = np.mean([m.delta(xr_te, seg_te_t).numpy().astype(np.float64) for m in payload['models']], axis=0)
        final_te = f6_te_z + payload['gamma'] * non_cold_te * delta_te
    else:
        final_te = f6_te_z + non_cold_te * (
            payload['wx'] * (zfeed(te_code, td['xdec_v2_s83']) - f6_te_z)
            + payload['wh'] * np.clip(np.minimum(td['f5_hawkes_v3'], 0.0), -5.0, 0.0)
        )

    te_flip4 = _top1_flip(td['final4'], final_te, np.ones(len(te_fid), dtype=bool), te_coff)
    te_flip6 = _top1_flip(f6_te_raw, final_te, np.ones(len(te_fid), dtype=bool), te_coff)
    te_flip_cold = _top1_flip(td['final4'], final_te, te_seg_f == 3, te_coff)
    print(
        f'[TEST] flip_vs_final4={te_flip4:.4f}, flip_vs_final6={te_flip6:.4f}, flip_cold={te_flip_cold:.4f}', flush=True
    )

    sample = pl.read_parquet(R6 / 'sample_submission.parquet').select('feed_id', 'item_id')
    fids_te = np.repeat(te_fid, te_M)
    clean_te = break_ties_fp32(fids_te, te_item, final_te)
    sub = sample.join(
        pl.DataFrame({'feed_id': fids_te, 'item_id': te_item, 'score': clean_te}), on=['feed_id', 'item_id'], how='left'
    )
    assert sub['score'].null_count() == 0

    out_path = SUB_DIR / 'final7_over_final6_verified.parquet'
    sub.write_parquet(out_path)
    ver = verify_submission_frame(sub, sample)
    audit = {
        'winner': win_name,
        'test_top1_flip_vs_final4': round(te_flip4, 4),
        'test_top1_flip_vs_final6': round(te_flip6, 4),
        'test_top1_flip_cold': round(te_flip_cold, 4),
        'gate_audit_vs_final4': rep4,
        'gate_audit_vs_final6': rep6,
        'verify_submission_frame': ver,
        'elapsed_sec': round(time.time() - t0, 1),
        'path': str(out_path),
    }
    (SUB_DIR / 'final7_over_final6_verified_audit.json').write_text(json.dumps(audit, indent=2))
    print(f'[SAVED] {out_path} | verify={ver}', flush=True)


if __name__ == '__main__':
    main()
