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
from recipes_0400.v2_0406.build_final6_trust_region import (
    R6,
    STORE,
    SUB_DIR,
    ResidualGateNet,
    _audit_6h,
    _build_clean_X,
    _load_split,
    _make_segments,
    _top1_flip,
)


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
    V = {r: _load_split(va_key, va_code, va_M_row, va_seg_row, suf) for r, suf in reg_map.items()}
    bases = {r: V[r]['final4'] for r in reg_map}
    bases_z = {r: zfeed(va_code, bases[r]) for r in reg_map}

    u_hash = (np.abs(va_uid.astype(np.int64)) * np.int64(2654435761) + va_fid.astype(np.int64) * (va_uid == 0)) % 5
    has_clk = np.add.reduceat((va_tgt > 0.5).astype(np.int32), va_coff[:-1]) > 0
    seg_t = torch.from_numpy(va_seg_f.astype(np.int64))
    nf = len(va_fid)
    K_PAD = 64

    def _fit_oof(include_e5_ns: bool, wd: float, use_seg: bool):
        X_val, feat_names = {}, []
        for r in reg_map:
            X_val[r], feat_names = _build_clean_X(
                V[r], va_code, va_M_row, va_H_row, va_u0_row, include_e5_ns=include_e5_ns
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

        packs = [_pack('pub_k4'), _pack('priv_k7')]
        oof_delta = {r: np.zeros(len(va_code), dtype=np.float64) for r in reg_map}
        models = []
        for fk in range(5):
            torch.manual_seed(82 + fk)

            tr_idx = np.flatnonzero((u_hash != fk) & has_clk & (va_seg_f != 3))
            va_mask_r = (u_hash == fk)[va_code]
            model = ResidualGateNet(d_in, use_seg=use_seg)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=wd)
            for ep in range(25):
                perm = np.random.default_rng(82 + fk * 100 + ep).permutation(tr_idx)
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
                        loss_tot = loss_tot + (-(yb / ys * logp).sum(dim=-1) * valid).sum() / valid.sum().clamp(min=1.0)
                    opt.zero_grad()
                    loss_tot.backward()
                    opt.step()
            model.eval()
            models.append(model)
            with torch.no_grad():
                sr = torch.from_numpy(va_seg_row[va_mask_r].astype(np.int64))
                for r in reg_map:
                    xr = torch.from_numpy(X_val[r][va_mask_r])
                    oof_delta[r][va_mask_r] = model.delta(xr, sr).numpy().astype(np.float64)
        return oof_delta, models, feat_names

    non_cold_va = (va_seg_row != 3).astype(np.float64)
    best = None
    for sname, inc_e5, wd, use_seg in (
        ('clean17_no_e5ns_seg_wd1.0', False, 1.0, True),
        ('clean17_no_e5ns_lin_wd1.0', False, 1.0, False),
        ('full18_seg_wd0.5', True, 0.5, True),
        ('full18_seg_wd1.0', True, 1.0, True),
        ('full18_lin_wd1.0', True, 1.0, False),
    ):
        print(f'\n=== 5-fold User-OOF (cold-protected): {sname} ===', flush=True)
        oof_d, models, feat_names = _fit_oof(inc_e5, wd, use_seg)
        for gamma in (0.25, 0.35, 0.45, 0.55):
            cands = {r: bases_z[r] + gamma * non_cold_va * oof_d[r] for r in reg_map}
            rep = _audit_6h(
                f'{sname}_g{gamma:.2f}', cands, bases, va_code, va_tgt, va_sc, va_uid, va_fid, va_ts, va_seg_f, va_coff
            )
            rg = rep['regimes']
            print(
                f'  [g={gamma:.2f}] 6/6={str(rep["pass_6_6"]):5s} '
                f'fresh={rg["fresh"]["delta"]:+.6f}({rg["fresh"]["halves_won"]}/6,t={rg["fresh"]["t_stat"]:.2f}) '
                f'k4={rg["pub_k4"]["delta"]:+.6f}({rg["pub_k4"]["halves_won"]}/6,t={rg["pub_k4"]["t_stat"]:.2f}) '
                f'k7={rg["priv_k7"]["delta"]:+.6f}({rg["priv_k7"]["halves_won"]}/6,t={rg["priv_k7"]["t_stat"]:.2f}) '
                f'x2off={rg["x2off_k7"]["delta"]:+.6f}({rg["x2off_k7"]["halves_won"]}/6,t={rg["x2off_k7"]["t_stat"]:.2f}) '
                f'flip={rg["priv_k7"]["top1_flip_rate"]:.3f} dw={rep["min_dw"]}/3 J_d={rep["J_delta"]:+.6f}',
                flush=True,
            )
            key = (
                rep['pass_6_6'],
                rep['min_hw'],
                rep['min_dw'],
                rg['priv_k7']['top1_flip_rate'] <= 0.11,
                rep['J_delta'],
            )
            if rep['pass_5_6'] and (best is None or key > best[0]):
                best = (
                    key,
                    rep,
                    models,
                    feat_names,
                    {
                        'sname': sname,
                        'include_e5_ns': inc_e5,
                        'wd': wd,
                        'use_seg': use_seg,
                        'gamma': gamma,
                        'cold_protected': True,
                    },
                )

    assert best is not None, 'No candidate passed!'
    _, rep, models, feat_names, meta = best
    print(
        f'\n=== FINAL STRICT 6/6 WINNER: {rep["name"]} (6/6={rep["pass_6_6"]}, J_delta={rep["J_delta"]:+.6f}) ===',
        flush=True,
    )
    print(json.dumps(rep, indent=2), flush=True)

    w_mean = np.mean([m.w_glob.weight.detach().numpy()[0] for m in models], axis=0)
    w_std = np.std([m.w_glob.weight.detach().numpy()[0] for m in models], axis=0)
    order = np.argsort(-np.abs(w_mean))
    print('\nTop 12 global residual weights (mean ± std across 5 user folds):', flush=True)
    for idx in order[:12]:
        print(f'  {feat_names[idx]:20s}: {w_mean[idx]:+.4f} ± {w_std[idx]:.4f}', flush=True)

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

    td = _load_split(te_key, te_code, te_M_row, te_seg_row, 'test')
    X_te, _ = _build_clean_X(td, te_code, te_M_row, te_H_row, te_u0_row, include_e5_ns=meta['include_e5_ns'])
    bz_te = zfeed(te_code, td['final4'])
    seg_te_t = torch.from_numpy(te_seg_row.astype(np.int64))
    xr_te = torch.from_numpy(X_te)
    non_cold_te = (te_seg_row != 3).astype(np.float64)

    with torch.no_grad():
        delta_te = np.mean([m.delta(xr_te, seg_te_t).numpy().astype(np.float64) for m in models], axis=0)
    final_te = bz_te + meta['gamma'] * non_cold_te * delta_te

    te_flip = _top1_flip(td['final4'], final_te, np.ones(len(te_fid), dtype=bool), te_coff)
    te_flip_cold = _top1_flip(td['final4'], final_te, te_seg_f == 3, te_coff)
    print(f'\n[TEST] top1_flip_rate_all={te_flip:.4f}, top1_flip_rate_cold={te_flip_cold:.4f}', flush=True)

    sample = pl.read_parquet(R6 / 'sample_submission.parquet').select('feed_id', 'item_id')
    fids_te = np.repeat(te_fid, te_M)
    clean_te = break_ties_fp32(fids_te, te_item, final_te)
    sub = sample.join(
        pl.DataFrame({'feed_id': fids_te, 'item_id': te_item, 'score': clean_te}), on=['feed_id', 'item_id'], how='left'
    )
    assert sub['score'].null_count() == 0

    out_path = SUB_DIR / 'final6_v2_record_verified.parquet'
    sub.write_parquet(out_path)
    ver = verify_submission_frame(sub, sample)
    audit = {
        'winner': rep['name'],
        'meta': meta,
        'test_top1_flip_vs_final4': round(te_flip, 4),
        'test_top1_flip_cold': round(te_flip_cold, 4),
        'gate_audit': rep,
        'top_weights': {
            feat_names[i]: {'mean': round(float(w_mean[i]), 5), 'std': round(float(w_std[i]), 5)} for i in order[:12]
        },
        'verify_submission_frame': ver,
        'elapsed_sec': round(time.time() - t0, 1),
        'path': str(out_path),
    }
    (SUB_DIR / 'final6_v2_record_verified_audit.json').write_text(json.dumps(audit, indent=2))
    print(f'[SAVED] {out_path} | verify={ver}', flush=True)


if __name__ == '__main__':
    main()
