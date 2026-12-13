from __future__ import annotations

import os
import argparse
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
from recipes_0400.common.metrics import break_ties_fp32, ndcg_pessimistic_per_feed, verify_submission_frame, zfeed
from recipes_0400.v2_0406.build_final6_trust_region import (
    R6,
    STORE,
    SUB_DIR,
    ResidualGateNet,
    _audit_6h,
    _build_clean_X,
    _load_col,
    _load_split,
    _make_segments,
    _top1_flip,
)
from recipes_0400.v3_0410.forensic_041_deep_audit import _reproduce_real_final6

CANDIDATE_NEW_RUNS = [
    'xdec_v2_s83',
    'gbdt_300k_s82',
    'gbdt_v3_base_300k_lgbm',
    'edge_dr_v3_s82',
    'joint_v2_s84',
    'hstu_rf_s84',
    'xdec_v3_pal_s85',
    'joint_v3_pal_s85',
    'tdft_xdec_v2_s83',
    'tdft_joint_v2_s84',
    'tdft_xdec_v3_pal_s85',
    'tdft_joint_v3_pal_s85',
    'rand_ft_joint_v2_s84',
    'long_m100_joint_v2_s84',
    'rand_ft_xdec_v2_s83',
    'long_m100_xdec_v2_s83',
    'apex_v4_d512_s91',
    'apex_v4_ncl_s92',
    'tdft_apex_v4_d512_s91',
    'top40_300k_s88',
    'gbdt_v3_stack_300k_blend',
    'gbdt_v3_stack_300k_lgbm',
    'gbdt_v3_stack_300k_catboost',
    'gbdt_v3_stack_300k_xgb',
]


def discover_ready_runs() -> list[tuple[str, Path]]:
    """Return list of (model_tag, out_dir) that have complete val, val_k4, val_k7, and test parquets."""
    found = []
    for tag in CANDIDATE_NEW_RUNS:
        if tag.startswith('gbdt_v3_base_300k_'):
            od = R6 / 'run_gbdt_v3_base_300k/out'
        elif tag.startswith('gbdt_v3_stack_300k_'):
            od = R6 / 'run_gbdt_v3_stack_300k/out'
        else:
            od = R6 / f'run_{tag}/out'
        if all((od / f'{tag}_{suf}.parquet').exists() for suf in ('val', 'val_k4', 'val_k7', 'test')):
            found.append((tag, od))
    return found


def load_with_new_runs(
    key_df: pl.DataFrame,
    code: np.ndarray,
    M_row: np.ndarray,
    seg_row: np.ndarray,
    suf: str,
    ready: list[tuple[str, Path]],
) -> dict[str, np.ndarray]:
    out = _load_split(key_df, code, M_row, seg_row, suf)
    for tag, od in ready:
        p = od / f'{tag}_{suf}.parquet'
        if not p.exists() and suf == 'val_k7_x2off':
            p = od / f'{tag}_val_k7.parquet'
        out[tag] = zfeed(code, _load_col(p, key_df))
    return out


def build_X_v4_meta(
    d: dict[str, np.ndarray],
    code: np.ndarray,
    M_row: np.ndarray,
    H_row: np.ndarray,
    u0_row: np.ndarray,
    extra_tags: list[str],
) -> tuple[np.ndarray, list[str]]:
    X0, names0 = _build_clean_X(d, code, M_row, H_row, u0_row, include_e5_ns=True)
    if not extra_tags:
        return X0, names0
    zf4 = zfeed(code, d['final4'])
    cols = [X0]
    names = list(names0)
    new_stack = []
    for tag in extra_tags:
        s = zfeed(code, d[tag])
        cols.append(s)
        names.append(tag)
        cols.append(s - zf4)
        names.append(f'{tag}_m_f4')
        new_stack.append(s)
    if len(new_stack) >= 2:
        M_new = np.column_stack(new_stack)
        cols.append(M_new.mean(axis=1) - zf4)
        names.append('v4_mean_m_f4')
        cols.append(M_new.std(axis=1))
        names.append('v4_std')
    X = np.nan_to_num(np.column_stack(cols).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return X, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-name', default='final8_v4_record_verified.parquet')
    ap.add_argument('--max-flip', type=float, default=0.14)
    ap.add_argument(
        '--min-ndcg-include', type=float, default=0.388, help='Only auto-include new runs with val_k7 >= threshold'
    )
    ap.add_argument('--ease-dir', default='', help='Optional dir containing ease_v2_delta_{val,test}.parquet')
    args = ap.parse_args()

    t0 = time.time()
    ready_all = discover_ready_runs()
    print(f'[v4-meta] Discovered {len(ready_all)} completed new runs: {[t for t, _ in ready_all]}', flush=True)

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
    V = {r: load_with_new_runs(va_key, va_code, va_M_row, va_seg_row, suf, ready_all) for r, suf in reg_map.items()}
    bases = {r: V[r]['final4'] for r in reg_map}
    bases_z = {r: zfeed(va_code, bases[r]) for r in reg_map}

    active_tags = []
    for tag, _ in ready_all:
        nd7 = float(ndcg_pessimistic_per_feed(va_code, va_tgt, V['priv_k7'][tag])[va_sc].mean())
        nd4 = float(ndcg_pessimistic_per_feed(va_code, va_tgt, V['pub_k4'][tag])[va_sc].mean())
        keep = nd7 >= args.min_ndcg_include
        print(f'  [run] {tag:28s}: pub_k4={nd4:.6f} priv_k7={nd7:.6f} -> {"INCLUDE" if keep else "SKIP"}', flush=True)
        if keep:
            active_tags.append(tag)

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
    rep_f6 = _audit_6h('REAL_final6', real_f6, bases, va_code, va_tgt, va_sc, va_uid, va_fid, va_ts, va_seg_f, va_coff)
    print(f'=== REAL final6 (0.39924 LB): J_d={rep_f6["J_delta"]:+.6f} ===', flush=True)

    u_hash = (np.abs(va_uid.astype(np.int64)) * np.int64(2654435761) + va_fid.astype(np.int64) * (va_uid == 0)) % 5
    has_clk = np.add.reduceat((va_tgt > 0.5).astype(np.int32), va_coff[:-1]) > 0
    seg_t = torch.from_numpy(va_seg_f.astype(np.int64))
    nf = len(va_fid)
    K_PAD = 64
    non_cold_va = (va_seg_row != 3).astype(np.float64)

    X_val = {}
    feat_names = []
    for r in reg_map:
        X_val[r], feat_names = build_X_v4_meta(V[r], va_code, va_M_row, va_H_row, va_u0_row, active_tags)
    d_in = len(feat_names)

    def _pack(reg: str):
        bz, X = bases_z[reg], X_val[reg]
        Xp = np.zeros((nf, K_PAD, d_in), dtype=np.float32)
        bp = np.full((nf, K_PAD), -1e4, dtype=np.float32)
        yp = np.zeros((nf, K_PAD), dtype=np.float32)
        mp = np.zeros((nf, K_PAD), dtype=np.float32)
        for i in range(nf):
            a, b = int(va_coff[i]), int(va_coff[i + 1])
            idx = np.arange(a, b) if (b - a) <= K_PAD else (a + np.argpartition(bz[a:b], -K_PAD)[-K_PAD:])
            L = len(idx)
            Xp[i, :L], bp[i, :L], yp[i, :L], mp[i, :L] = X[idx], bz[idx], (va_tgt[idx] > 0.5).astype(np.float32), 1.0
        return torch.from_numpy(Xp), torch.from_numpy(bp), torch.from_numpy(yp), torch.from_numpy(mp)

    packs = [_pack('pub_k4'), _pack('priv_k7')]
    best = None
    seeds = (82, 182, 282)
    for wd, use_seg in ((0.5, True), (1.0, True), (1.5, True), (1.0, False)):
        oof_d = {r: np.zeros(len(va_code), dtype=np.float64) for r in reg_map}
        models = []
        for fk in range(5):
            tr_idx = np.flatnonzero((u_hash != fk) & has_clk & (va_seg_f != 3))
            va_m = (u_hash == fk)[va_code]
            sr = torch.from_numpy(va_seg_row[va_m].astype(np.int64))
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
                            logp = F.log_softmax(scores.masked_fill(mb < 0.5, -1e9), dim=-1)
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
                        oof_d[r][va_m] += model.delta(torch.from_numpy(X_val[r][va_m]), sr).numpy() / float(len(seeds))

        for g in (0.30, 0.35, 0.45, 0.55):
            cands = {r: bases_z[r] + g * non_cold_va * oof_d[r] for r in reg_map}
            rep4 = _audit_6h(
                f'v4_seg{int(use_seg)}_wd{wd}_g{g:.2f}',
                cands,
                bases,
                va_code,
                va_tgt,
                va_sc,
                va_uid,
                va_fid,
                va_ts,
                va_seg_f,
                va_coff,
            )
            rep6 = _audit_6h(
                f'v4_seg{int(use_seg)}_wd{wd}_g{g:.2f}_vs_f6',
                cands,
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
            rg4, rg6 = rep4['regimes'], rep6['regimes']
            ok = (
                rep4['pass_6_6']
                and rg4['priv_k7']['top1_flip_rate'] <= args.max_flip
                and rg6['pub_k4']['delta'] > 0.0001
                and rg6['priv_k7']['delta'] > 0.0001
                and rep6['min_hw'] >= 5
            )
            print(
                f'  [seg={int(use_seg)} wd={wd} g={g:.2f}] 6/6={str(rep4["pass_6_6"]):5s} OK={str(ok):5s} '
                f'J4={rep4["J_delta"]:+.6f} flip={rg4["priv_k7"]["top1_flip_rate"]:.3f} | '
                f'vs_f6: k4={rg6["pub_k4"]["delta"]:+.6f}({rg6["pub_k4"]["halves_won"]}/6) '
                f'k7={rg6["priv_k7"]["delta"]:+.6f}({rg6["priv_k7"]["halves_won"]}/6,t={rg6["priv_k7"]["t_stat"]:.2f}) '
                f'x2off={rg6["x2off_k7"]["delta"]:+.6f} J6={rep6["J_delta"]:+.6f}',
                flush=True,
            )
            if ok:
                key = (rep6['pass_6_6'], rep6['min_hw'], rep6['J_delta'])
                if best is None or key > best[0]:
                    best = (
                        key,
                        rep4,
                        rep6,
                        models,
                        cands,
                        {'wd': wd, 'use_seg': use_seg, 'gamma': g, 'active_tags': active_tags, 'ease_w': 0.0},
                    )

    if best is None:
        print('[v4-meta] No candidate cleared the strict gate over REAL final6. No file exported.', flush=True)
        return

    _, rep4, rep6, models, best_cands, meta = best

    ease_te = None
    if args.ease_dir and (Path(args.ease_dir) / 'ease_v2_delta_val.parquet').exists():
        ev_df = pl.read_parquet(Path(args.ease_dir) / 'ease_v2_delta_val.parquet').with_columns(
            [
                pl.col('feed_id').cast(va_key.schema['feed_id']),
                pl.col('item_id').cast(va_key.schema['item_id']),
            ]
        )
        ease_va = np.nan_to_num(
            va_key.join(ev_df, on=['feed_id', 'item_id'], how='left')['ease_v2_delta'].to_numpy().astype(np.float64),
            nan=0.0,
        )
        best_e_j6 = rep6['J_delta']
        best_e_w = 0.0
        for ew in (0.20, 0.35, 0.50, 0.70, 1.00):
            cands_e = {r: zfeed(va_code, best_cands[r]) + (ew / 1.5) * ease_va for r in reg_map}
            r4_e = _audit_6h(
                f'v4_ease_w{ew:.2f}', cands_e, bases, va_code, va_tgt, va_sc, va_uid, va_fid, va_ts, va_seg_f, va_coff
            )
            r6_e = _audit_6h(
                f'v4_ease_w{ew:.2f}_vs_f6',
                cands_e,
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
            rg6e = r6_e['regimes']
            print(
                f'  [EASE^R v2 w={ew:.2f}] vs_f6: k4={rg6e["pub_k4"]["delta"]:+.6f}({rg6e["pub_k4"]["halves_won"]}/6) '
                f'k7={rg6e["priv_k7"]["delta"]:+.6f}({rg6e["priv_k7"]["halves_won"]}/6) '
                f'x2off={rg6e["x2off_k7"]["delta"]:+.6f} J6={r6_e["J_delta"]:+.6f}',
                flush=True,
            )
            if (
                r6_e['J_delta'] > best_e_j6 + 1e-5
                and rg6e['pub_k4']['delta'] >= rep6['regimes']['pub_k4']['delta']
                and rg6e['priv_k7']['delta'] >= rep6['regimes']['priv_k7']['delta']
                and r6_e['min_hw'] >= 5
            ):
                best_e_j6 = r6_e['J_delta']
                best_e_w = ew
                rep4, rep6 = r4_e, r6_e
        meta['ease_w'] = best_e_w
        if best_e_w > 0:
            print(
                f'[v4-meta] SELECTED EASE^R v2 surgical boost w={best_e_w:.2f} -> J_vs_f6={rep6["J_delta"]:+.6f}',
                flush=True,
            )

    with np.load(STORE / 'test/feeds.npz') as f:
        te_fid, te_uid, te_coff, te_hoff = f['feed_id'], f['user_id'], f['c_off'], f['h_off']
    with np.load(STORE / 'test/cand.npz') as c:
        te_item = c['item']
    te_M, te_H = np.diff(te_coff).astype(np.int64), np.diff(te_hoff).astype(np.int64)
    te_code = np.repeat(np.arange(len(te_fid), dtype=np.int64), te_M)
    te_M_row, te_H_row = np.repeat(te_M, te_M), np.repeat(te_H, te_M)
    te_u0_row = np.repeat((te_uid == 0).astype(np.float32), te_M)
    te_seg_f = _make_segments(te_M, te_H, te_uid)
    te_seg_row = np.repeat(te_seg_f, te_M)
    te_fids = np.repeat(te_fid, te_M)
    te_key = pl.DataFrame({'feed_id': te_fids, 'item_id': te_item}).with_row_index('_r')

    td = load_with_new_runs(te_key, te_code, te_M_row, te_seg_row, 'test', ready_all)
    X_te, _ = build_X_v4_meta(td, te_code, te_M_row, te_H_row, te_u0_row, active_tags)
    bz_te = zfeed(te_code, td['final4'])
    non_cold_te = (te_seg_row != 3).astype(np.float64)
    with torch.no_grad():
        delta_te = np.mean(
            [m.delta(torch.from_numpy(X_te), torch.from_numpy(te_seg_row.astype(np.int64))).numpy() for m in models],
            axis=0,
        )
    final_te = bz_te + meta['gamma'] * non_cold_te * delta_te
    if meta['ease_w'] > 0:
        et_df = pl.read_parquet(Path(args.ease_dir) / 'ease_v2_delta_test.parquet').with_columns(
            [
                pl.col('feed_id').cast(te_key.schema['feed_id']),
                pl.col('item_id').cast(te_key.schema['item_id']),
            ]
        )
        ease_te = np.nan_to_num(
            te_key.join(et_df, on=['feed_id', 'item_id'], how='left')['ease_v2_delta'].to_numpy().astype(np.float64),
            nan=0.0,
        )
        final_te = zfeed(te_code, final_te) + (meta['ease_w'] / 1.5) * ease_te

    sample = pl.read_parquet(R6 / 'sample_submission.parquet').select('feed_id', 'item_id')
    clean_te = break_ties_fp32(te_fids, te_item, final_te)
    sub = sample.join(
        pl.DataFrame({'feed_id': te_fids, 'item_id': te_item, 'score': clean_te}), on=['feed_id', 'item_id'], how='left'
    )
    out_p = SUB_DIR / args.out_name
    sub.write_parquet(out_p)
    ver = verify_submission_frame(sub, sample)
    (SUB_DIR / f'{out_p.stem}_audit.json').write_text(
        json.dumps(
            {
                'meta': meta,
                'gate_vs_final4': rep4,
                'gate_vs_final6': rep6,
                'verify': ver,
                'elapsed_sec': round(time.time() - t0, 1),
            },
            indent=2,
        )
    )
    print(f'[SAVED] {out_p} | J_vs_f6={rep6["J_delta"]:+.6f} | verify={ver}', flush=True)


if __name__ == '__main__':
    main()
