from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import break_ties_fp32, ndcg_pessimistic_per_feed, verify_submission_frame, zfeed
from recipes_0400.v2_0406.build_final6_trust_region import (
    R6,
    STORE,
    SUB_DIR,
    ResidualGateNet,
    _audit_6h,
    _load_col,
    _load_split,
    _make_segments,
    _top1_flip,
)


def _load_split_v7(
    key_df: pl.DataFrame, code: np.ndarray, M_row: np.ndarray, seg_row: np.ndarray, suf: str
) -> dict[str, np.ndarray]:
    out = _load_split(key_df, code, M_row, seg_row, suf)
    alt_suf = 'val_k7' if suf == 'val_k7_x2off' else suf

    p_x83 = R6 / f'run_xdec_v2_s83/out/xdec_v2_s83_{suf}.parquet'
    out['xdec_v2_s83'] = zfeed(code, _load_col(p_x83, key_df))

    p_gbdt = R6 / f'run_gbdt_300k_s82/out/gbdt_300k_s82_{alt_suf}.parquet'
    out['gbdt_300k_s82'] = zfeed(code, _load_col(p_gbdt, key_df))

    if suf == 'val_k7_x2off':
        out['f5_hawkes_v3'] = np.zeros(len(code), dtype=np.float64)
    else:
        p_hw = R6 / f'run_f5_hawkes_v3/out/f5_hawkes_v3_{alt_suf}.parquet'
        out['f5_hawkes_v3'] = _load_col(p_hw, key_df)
    return out


def _build_X_v7(
    d: dict[str, np.ndarray],
    code: np.ndarray,
    M_row: np.ndarray,
    H_row: np.ndarray,
    u0_row: np.ndarray,
    *,
    add_xdec83: bool = True,
    add_gbdt: bool = False,
    add_hawkes: bool = False,
    include_e5_ns: bool = True,
) -> tuple[np.ndarray, list[str]]:
    feat_keys = [
        'b96_zform',
        'b96_zm5',
        'b96_zm6',
        'b96_fm',
        'f5t2',
        'e10j',
        'e11j',
        'ln_all6',
        'r1_joint_s82',
        'joint_v2_s82',
        'joint_v2_s83',
        'r1_xdec_s82',
        'r3_debiased_s82',
        'xdec_v2_s82',
        'hstu_rf_s82',
        'hstu_rf_s83',
        'r2_cf_full_s82',
    ]
    if include_e5_ns:
        feat_keys.insert(8, 'e5_ns_T1')
    if add_xdec83:
        feat_keys.append('xdec_v2_s83')
    if add_gbdt:
        feat_keys.append('gbdt_300k_s82')
    if add_hawkes:
        feat_keys.append('f5_hawkes_v3')

    cols, names = [], []
    for k in feat_keys:
        if k == 'b96_fm':
            cols.append(np.clip(d[k], -5.0, 5.0))
            names.append('b96_fm')
        elif k in ('f5t2', 'f5_hawkes_v3'):
            cols.append(np.clip(d[k], -5.0, 5.0))
            names.append(f'{k}_raw')
            cols.append(np.clip(np.maximum(d[k], 0.0), 0.0, 5.0))
            names.append(f'{k}_pos')
            cols.append(np.clip(np.minimum(d[k], 0.0), -5.0, 0.0))
            names.append(f'{k}_neg')
        else:
            cols.append(zfeed(code, d[k]))
            names.append(k)

    zf4 = zfeed(code, d['final4'])
    v_stack = [
        d['joint_v2_s82'],
        d['joint_v2_s83'],
        d['ln_all6'],
        d['xdec_v2_s82'],
        d['r1_joint_s82'],
        0.5 * (d['hstu_rf_s82'] + d['hstu_rf_s83']),
    ]
    if include_e5_ns:
        v_stack.append(d['e5_ns_T1'])
    if add_xdec83:
        v_stack.append(d['xdec_v2_s83'])
    V = np.column_stack(v_stack)
    cols.extend(
        [
            zf4,
            V.mean(axis=1) - zf4,
            V.std(axis=1),
            (M_row <= 40).astype(np.float64),
            ((M_row > 40) & (M_row <= 120)).astype(np.float64),
            (M_row > 120).astype(np.float64),
            ((u0_row > 0.5) | (H_row == 0)).astype(np.float64),
        ]
    )
    names.extend(['z_final4', 'v_mean_minus_f4', 'v_std', 'seg_short', 'seg_mid', 'seg_long', 'seg_cold'])
    if add_xdec83:
        cols.append(d['xdec_v2_s83'] - zf4)
        names.append('xdec83_minus_f4')
    if add_gbdt:
        cols.append(d['gbdt_300k_s82'] - zf4)
        names.append('gbdt_minus_f4')
    X = np.nan_to_num(np.column_stack(cols).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return X, names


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

    def _fit_oof(
        add_xdec83: bool,
        add_gbdt: bool,
        add_hawkes: bool,
        wd: float,
        use_seg: bool,
        train_regs: tuple[str, ...],
        seeds: tuple[int, ...] = (82, 182, 282),
    ):
        X_val, feat_names = {}, []
        for r in reg_map:
            X_val[r], feat_names = _build_X_v7(
                V[r],
                va_code,
                va_M_row,
                va_H_row,
                va_u0_row,
                add_xdec83=add_xdec83,
                add_gbdt=add_gbdt,
                add_hawkes=add_hawkes,
                include_e5_ns=True,
            )
        d_in = len(feat_names)

        def _pack(reg: str):
            bz = bases_z[reg]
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

        packs = [_pack(r) for r in train_regs]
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
                for ep in range(25):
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
        return oof_delta, models, feat_names

    f6_d, _, _ = _fit_oof(False, False, False, 0.5, True, ('pub_k4', 'priv_k7'), seeds=(82,))
    f6_cands = {r: bases_z[r] + 0.35 * non_cold_va * f6_d[r] for r in reg_map}
    f6_rep = _audit_6h('final6_ref', f6_cands, bases, va_code, va_tgt, va_sc, va_uid, va_fid, va_ts, va_seg_f, va_coff)
    print(
        f'=== REFERENCE final6 (0.39924 LB): J_d={f6_rep["J_delta"]:+.6f} '
        f'fresh={f6_rep["regimes"]["fresh"]["delta"]:+.6f} k4={f6_rep["regimes"]["pub_k4"]["delta"]:+.6f} '
        f'k7={f6_rep["regimes"]["priv_k7"]["delta"]:+.6f} x2off={f6_rep["regimes"]["x2off_k7"]["delta"]:+.6f} ===',
        flush=True,
    )

    configs = [
        ('A_xdec83_lin_wd1.0_2reg', True, False, False, 1.0, False, ('pub_k4', 'priv_k7')),
        ('A_xdec83_lin_wd1.5_2reg', True, False, False, 1.5, False, ('pub_k4', 'priv_k7')),
        ('A_xdec83_seg_wd1.2_2reg', True, False, False, 1.2, True, ('pub_k4', 'priv_k7')),
        ('B_xdec83_gbdt_lin_wd1.2_2reg', True, True, False, 1.2, False, ('pub_k4', 'priv_k7')),
        ('B_xdec83_gbdt_seg_wd1.5_2reg', True, True, False, 1.5, True, ('pub_k4', 'priv_k7')),
        ('C_full21_lin_wd1.5_2reg', True, True, True, 1.5, False, ('pub_k4', 'priv_k7')),
        ('D_xdec83_lin_wd1.2_3reg', True, False, False, 1.2, False, ('pub_k4', 'priv_k7', 'x2off_k7')),
        ('E_xdec83_gbdt_lin_wd1.2_3reg', True, True, False, 1.2, False, ('pub_k4', 'priv_k7', 'x2off_k7')),
        ('F_full21_lin_wd1.5_3reg', True, True, True, 1.5, False, ('pub_k4', 'priv_k7', 'x2off_k7')),
    ]

    best = None
    for sname, ax, ag, ah, wd, use_seg, tregs in configs:
        print(f'\n=== 5-fold User-OOF (3-seed bag): {sname} ===', flush=True)
        oof_d, models, feat_names = _fit_oof(ax, ag, ah, wd, use_seg, tregs, seeds=(82, 182, 282))
        for gamma in (0.40, 0.50, 0.60, 0.70):
            cands = {r: bases_z[r] + gamma * non_cold_va * oof_d[r] for r in reg_map}
            rep = _audit_6h(
                f'{sname}_g{gamma:.2f}', cands, bases, va_code, va_tgt, va_sc, va_uid, va_fid, va_ts, va_seg_f, va_coff
            )
            rep_vs_f6 = _audit_6h(
                f'{sname}_g{gamma:.2f}_vs_f6',
                cands,
                f6_cands,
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
                f'  [g={gamma:.2f}] 6/6={str(rep["pass_6_6"]):5s} '
                f'fresh={rg["fresh"]["delta"]:+.6f}({rg["fresh"]["halves_won"]}/6) '
                f'k4={rg["pub_k4"]["delta"]:+.6f}({rg["pub_k4"]["halves_won"]}/6) '
                f'k7={rg["priv_k7"]["delta"]:+.6f}({rg["priv_k7"]["halves_won"]}/6,t={rg["priv_k7"]["t_stat"]:.2f}) '
                f'x2off={rg["x2off_k7"]["delta"]:+.6f}({rg["x2off_k7"]["halves_won"]}/6) '
                f'flip={rg["priv_k7"]["top1_flip_rate"]:.3f} J_d={rep["J_delta"]:+.6f} '
                f'| vs_f6: J={rep_vs_f6["J_delta"]:+.6f}(k4={rep_vs_f6["regimes"]["pub_k4"]["delta"]:+.6f},k7={rep_vs_f6["regimes"]["priv_k7"]["delta"]:+.6f},hw={rep_vs_f6["min_hw"]}/6)',
                flush=True,
            )
            key = (
                rep['pass_6_6'],
                rep['min_hw'],
                rep['min_dw'],
                rg['priv_k7']['top1_flip_rate'] <= 0.12,
                rep['J_delta'],
            )
            if rep['pass_6_6'] and rep_vs_f6['pass_6_6'] and (best is None or key > best[0]):
                best = (
                    key,
                    rep,
                    rep_vs_f6,
                    models,
                    feat_names,
                    oof_d,
                    {
                        'sname': sname,
                        'add_xdec83': ax,
                        'add_gbdt': ag,
                        'add_hawkes': ah,
                        'wd': wd,
                        'use_seg': use_seg,
                        'train_regs': list(tregs),
                        'gamma': gamma,
                        'seeds': [82, 182, 282],
                        'cold_protected': True,
                    },
                )

    assert best is not None, 'No candidate passed!'
    _, rep, rep_vs_f6, models, feat_names, best_oof_d, meta = best

    cold_va = (va_seg_row == 3).astype(np.float64)
    best_alpha_cold = 0.0
    for alpha_c in (0.08, 0.15, 0.22):
        cands_c = {
            r: bases_z[r]
            + meta['gamma'] * non_cold_va * best_oof_d[r]
            + alpha_c * cold_va * (V[r]['xdec_v2_s83'] - bases_z[r])
            for r in reg_map
        }
        rep_c = _audit_6h(
            f'cold_{alpha_c}', cands_c, bases, va_code, va_tgt, va_sc, va_uid, va_fid, va_ts, va_seg_f, va_coff
        )
        cold_gains = [rep_c['regimes'][r]['segs']['anon_or_H0'] for r in reg_map]
        print(
            f'  [cold alpha={alpha_c:.2f}] cold_segs={cold_gains} J_d={rep_c["J_delta"]:+.6f} 6/6={rep_c["pass_6_6"]}',
            flush=True,
        )
        if all(g > 0.0001 for g in cold_gains) and rep_c['pass_6_6'] and rep_c['J_delta'] > rep['J_delta'] + 1e-5:
            best_alpha_cold = alpha_c
            rep = rep_c
            rep_vs_f6 = _audit_6h(
                f'cold_{alpha_c}_vs_f6',
                cands_c,
                f6_cands,
                va_code,
                va_tgt,
                va_sc,
                va_uid,
                va_fid,
                va_ts,
                va_seg_f,
                va_coff,
            )
    meta['alpha_cold_xdec83'] = best_alpha_cold

    if not rep_vs_f6['pass_6_6']:
        raise SystemExit('Cold adjustment failed paired comparison against final6')
    print(
        f'\n=== FINAL7 WINNER: {rep["name"]} (6/6={rep["pass_6_6"]}, J_delta={rep["J_delta"]:+.6f}, vs_final6={rep_vs_f6["J_delta"]:+.6f}, alpha_cold={best_alpha_cold}) ===',
        flush=True,
    )
    print(json.dumps(rep, indent=2), flush=True)
    print('\n=== DIRECT AUDIT VS FINAL6 (0.39924 LB) ===', flush=True)
    print(json.dumps(rep_vs_f6, indent=2), flush=True)

    w_mean = np.mean([m.w_glob.weight.detach().numpy()[0] for m in models], axis=0)
    w_std = np.std([m.w_glob.weight.detach().numpy()[0] for m in models], axis=0)
    order = np.argsort(-np.abs(w_mean))
    print('\nTop 15 global residual weights (mean ± std across 15 models):', flush=True)
    for idx in order[:15]:
        print(f'  {feat_names[idx]:22s}: {w_mean[idx]:+.4f} ± {w_std[idx]:.4f}', flush=True)

    with np.load(STORE / 'test/feeds.npz') as f:
        te_fid, te_uid, te_coff, te_hoff = f['feed_id'], f['user_id'], f['c_off'], f['h_off']
    with np.load(STORE / 'test/cand.npz') as c:
        te_item = c['item']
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
    X_te, _ = _build_X_v7(
        td,
        te_code,
        te_M_row,
        te_H_row,
        te_u0_row,
        add_xdec83=meta['add_xdec83'],
        add_gbdt=meta['add_gbdt'],
        add_hawkes=meta['add_hawkes'],
        include_e5_ns=True,
    )
    bz_te = zfeed(te_code, td['final4'])
    seg_te_t = torch.from_numpy(te_seg_row.astype(np.int64))
    xr_te = torch.from_numpy(X_te)
    non_cold_te = (te_seg_row != 3).astype(np.float64)
    cold_te = (te_seg_row == 3).astype(np.float64)

    with torch.no_grad():
        delta_te = np.mean([m.delta(xr_te, seg_te_t).numpy().astype(np.float64) for m in models], axis=0)
    final_te = bz_te + meta['gamma'] * non_cold_te * delta_te + best_alpha_cold * cold_te * (td['xdec_v2_s83'] - bz_te)

    te_flip = _top1_flip(td['final4'], final_te, np.ones(len(te_fid), dtype=bool), te_coff)
    te_flip_cold = _top1_flip(td['final4'], final_te, te_seg_f == 3, te_coff)
    f6_sub = pl.read_parquet(SUB_DIR / 'final6_v2_record_verified.parquet')
    f6_te_aligned = (
        te_key.join(
            f6_sub.select(
                pl.col('feed_id').cast(te_key.schema['feed_id']),
                pl.col('item_id').cast(te_key.schema['item_id']),
                pl.col('score').cast(pl.Float64),
            ),
            on=['feed_id', 'item_id'],
            how='left',
        )
        .sort('_r')['score']
        .to_numpy()
    )
    te_flip_vs_f6 = _top1_flip(f6_te_aligned, final_te, np.ones(len(te_fid), dtype=bool), te_coff)
    print(
        f'\n[TEST] flip_vs_final4={te_flip:.4f}, flip_cold={te_flip_cold:.4f}, flip_vs_final6={te_flip_vs_f6:.4f}',
        flush=True,
    )

    sample = pl.read_parquet(R6 / 'sample_submission.parquet').select('feed_id', 'item_id')
    fids_te = np.repeat(te_fid, te_M)
    clean_te = break_ties_fp32(fids_te, te_item, final_te)
    sub = sample.join(
        pl.DataFrame({'feed_id': fids_te, 'item_id': te_item, 'score': clean_te}), on=['feed_id', 'item_id'], how='left'
    )
    assert sub['score'].null_count() == 0

    out_path = SUB_DIR / 'final7_v3_search.parquet'
    sub.write_parquet(out_path)
    ver = verify_submission_frame(sub, sample)
    audit = {
        'winner': rep['name'],
        'meta': meta,
        'test_top1_flip_vs_final4': round(te_flip, 4),
        'test_top1_flip_vs_final6': round(te_flip_vs_f6, 4),
        'test_top1_flip_cold': round(te_flip_cold, 4),
        'gate_audit_vs_final4': rep,
        'gate_audit_vs_final6': rep_vs_f6,
        'top_weights': {
            feat_names[i]: {'mean': round(float(w_mean[i]), 5), 'std': round(float(w_std[i]), 5)} for i in order[:15]
        },
        'verify_submission_frame': ver,
        'elapsed_sec': round(time.time() - t0, 1),
        'path': str(out_path),
    }
    (SUB_DIR / 'final7_v3_search_audit.json').write_text(json.dumps(audit, indent=2))
    print(f'[SAVED] {out_path} | verify={ver}', flush=True)


if __name__ == '__main__':
    main()
