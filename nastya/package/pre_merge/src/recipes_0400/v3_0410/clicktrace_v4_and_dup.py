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
from recipes_0400.common.metrics import break_ties_fp32, verify_submission_frame, zfeed
from recipes_0400.v2_0406.build_final6_trust_region import (
    R6,
    STORE,
    SUB_DIR,
    _audit_6h,
    _make_segments,
    _top1_flip,
)
from recipes_0400.v3_0410.build_final7_record import _load_split_v7
from recipes_0400.v3_0410.forensic_041_deep_audit import _reproduce_real_final6


def compute_clicktrace_v4_features(
    fid: np.ndarray,
    uid: np.ndarray,
    ts: np.ndarray,
    coff: np.ndarray,
    item: np.ndarray,
    cat: np.ndarray,
    f_mat: np.ndarray,
    anchor_score: np.ndarray,
    horizon_mode: str,
) -> tuple[np.ndarray, list[str]]:
    """Compute 8 strictly leak-free residual signals respecting exact horizon (fresh | pub_k4 | priv_k7 | x2off_k7 | test)."""
    M = np.diff(coff).astype(np.int64)
    n = len(item)
    ts_r = np.repeat(ts.astype(np.int64), M)
    uid_r = np.repeat(uid.astype(np.int64), M)
    fid_r = np.repeat(fid.astype(np.int64), M)
    f1 = f_mat[:, 0].astype(np.float64)
    f2 = f_mat[:, 1].astype(np.float64)
    f4 = f_mat[:, 3].astype(np.float64)
    f5 = f_mat[:, 4].astype(np.float64)

    t_end = int(ts.max())
    if horizon_mode == 'pub_k4':
        rng = np.random.default_rng(42)
        h_sec_f = rng.uniform(0.0, 36.0 * 3600.0, size=len(fid)).astype(np.int64)

        h_sec_f = ((np.abs(fid.astype(np.int64)) * np.int64(2654435761)) % np.int64(36 * 3600)) + np.int64(12 * 3600)
        max_hz_r = np.repeat(h_sec_f, M)
    elif horizon_mode == 'priv_k7':
        h_sec_f = ((np.abs(fid.astype(np.int64)) * np.int64(2654435761)) % np.int64(24 * 3600)) + np.int64(2 * 3600)
        max_hz_r = np.repeat(h_sec_f, M)
    elif horizon_mode == 'x2off_k7':
        max_hz_r = np.zeros(n, dtype=np.int64)
    else:
        max_hz_r = np.full(n, np.int64(96 * 3600), dtype=np.int64)

    df4_zero_f5 = np.zeros(n, dtype=np.float32)
    df5_over_df4_pos = np.zeros(n, dtype=np.float32)
    seen_same_uid_earlier = np.zeros(n, dtype=np.float32)
    f1_pers_loo = np.zeros(n, dtype=np.float32)
    f2_pers_loo = np.zeros(n, dtype=np.float32)

    ord_it = np.lexsort((fid_r, ts_r, item))
    it_s = item[ord_it]
    ts_s = ts_r[ord_it]
    ui_s = uid_r[ord_it]
    fi_s = fid_r[ord_it]
    f1_s = f1[ord_it]
    f2_s = f2[ord_it]
    f4_s = f4[ord_it]
    f5_s = f5[ord_it]
    hz_s = max_hz_r[ord_it]

    chg = np.r_[True, it_s[1:] != it_s[:-1]]
    starts = np.flatnonzero(chg)
    ends = np.r_[starts[1:], n]

    out_df4_z5 = np.zeros(n, dtype=np.float32)
    out_ratio_pos = np.zeros(n, dtype=np.float32)
    out_same_u = np.zeros(n, dtype=np.float32)
    out_f1_loo = np.zeros(n, dtype=np.float32)
    out_f2_loo = np.zeros(n, dtype=np.float32)

    allow_future = horizon_mode != 'x2off_k7'
    for a, b in zip(starts, ends):
        L = int(b - a)
        if L <= 1:
            continue
        t_b = ts_s[a:b]
        u_b = ui_s[a:b]
        fi_b = fi_s[a:b]
        f1_b = f1_s[a:b]
        f2_b = f2_s[a:b]
        f4_b = f4_s[a:b]
        f5_b = f5_s[a:b]

        tot_f1 = 0.0
        tot_f2 = 0.0
        cnt_all = 0

        p_sum1: dict[int, float] = {}
        p_sum2: dict[int, float] = {}
        p_cnt: dict[int, int] = {}
        for loc in range(L):
            u0 = int(u_b[loc])
            fi0 = int(fi_b[loc])
            pk = u0 if u0 != 0 else -fi0

            if u0 != 0 and p_cnt.get(pk, 0) > 0:
                if any(u_b[k] == u0 and fi_b[k] != fi0 and t_b[k] < t_b[loc] for k in range(loc)):
                    out_same_u[a + loc] = 1.0

            c_oth = cnt_all - p_cnt.get(pk, 0)
            if c_oth > 0:
                m1 = (tot_f1 - p_sum1.get(pk, 0.0)) / c_oth
                m2 = (tot_f2 - p_sum2.get(pk, 0.0)) / c_oth
                out_f1_loo[a + loc] = float(np.clip(f1_b[loc] - m1, -2.0, 2.0))
                out_f2_loo[a + loc] = float(np.clip(f2_b[loc] - m2, -2.0, 2.0))
            tot_f1 += f1_b[loc]
            tot_f2 += f2_b[loc]
            cnt_all += 1
            p_sum1[pk] = p_sum1.get(pk, 0.0) + f1_b[loc]
            p_sum2[pk] = p_sum2.get(pk, 0.0) + f2_b[loc]
            p_cnt[pk] = p_cnt.get(pk, 0) + 1

            if not allow_future:
                continue
            t0 = int(t_b[loc])
            t_max = t0 + int(hz_s[a + loc])
            p_lo = int(np.searchsorted(t_b, t0 + 600, side='left'))
            p_hi = int(np.searchsorted(t_b, t_max, side='right'))
            if p_lo >= p_hi:
                continue

            max_df4_z5 = 0.0
            got_first = False
            for k in range(p_lo, p_hi):
                if fi_b[k] == fi0 or (u0 != 0 and u_b[k] == u0):
                    continue
                df5 = f5_b[k] - f5_b[loc]
                df4 = max(0.0, f4_b[k] - f4_b[loc])
                if not got_first:
                    got_first = True
                    if df5 > 1e-6:
                        out_ratio_pos[a + loc] = float(np.log1p(min(df5 / max(df4, 5e-4), 50.0)))
                if abs(df5) <= 1e-6:
                    if df4 > max_df4_z5:
                        max_df4_z5 = df4
                else:
                    break
            if max_df4_z5 > 0.0:
                out_df4_z5[a + loc] = float(np.log1p(max_df4_z5 * 500.0))

    df4_zero_f5[ord_it] = out_df4_z5
    df5_over_df4_pos[ord_it] = out_ratio_pos
    seen_same_uid_earlier[ord_it] = out_same_u
    f1_pers_loo[ord_it] = out_f1_loo
    f2_pers_loo[ord_it] = out_f2_loo

    sp_dup_top10 = np.zeros(n, dtype=np.float32)
    sp_dup_top25 = np.zeros(n, dtype=np.float32)
    sp_dup_decay = np.zeros(n, dtype=np.float32)
    for fi in range(len(fid)):
        a, b = int(coff[fi]), int(coff[fi + 1])
        L = b - a
        K = min(25, L)
        order = np.argsort(-anchor_score[a:b], kind='mergesort')[:K]
        seen = []
        for rk, loc in enumerate(order):
            g = a + int(loc)
            ci = int(cat[g])
            f4i = float(f4[g])
            if any(cc == ci and abs(ff4 - f4i) <= 0.003 for cc, ff4 in seen):
                sp_dup_top25[g] = 1.0
                if rk < 10:
                    sp_dup_top10[g] = 1.0
                sp_dup_decay[g] = float(1.0 / np.log2(rk + 2.0))
            seen.append((ci, f4i))

    cols = [
        df4_zero_f5,
        df5_over_df4_pos,
        sp_dup_top10,
        sp_dup_top25,
        sp_dup_decay,
        seen_same_uid_earlier,
        f1_pers_loo,
        f2_pers_loo,
    ]
    names = [
        'df4_zero_f5',
        'df5_over_df4_pos',
        'sp_dup_top10',
        'sp_dup_top25',
        'sp_dup_decay',
        'seen_same_uid_earlier',
        'f1_pers_loo',
        'f2_pers_loo',
    ]
    X = np.nan_to_num(np.column_stack(cols).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return X, names


def main():
    t0 = time.time()
    with np.load(STORE / 'val/feeds.npz') as f:
        va_fid, va_uid, va_ts, va_coff, va_hoff = f['feed_id'], f['user_id'], f['ts'], f['c_off'], f['h_off']
    with np.load(STORE / 'val/cand.npz') as c:
        va_item, va_cat, va_f, va_tgt = c['item'], c['cat'], c['f'], c['tgt'].astype(np.float64)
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

    X_v4 = {}
    names = []
    for r in reg_map:
        X_v4[r], names = compute_clicktrace_v4_features(
            va_fid, va_uid, va_ts, va_coff, va_item, va_cat, va_f, f6_z[r], r
        )
    print(f'Computed 8D ClickTrace_v4 + Near-Dup Group features in {time.time() - t0:.1f}s', flush=True)

    print('\n=== PART 1: ZERO-FIT SINGLE-FEATURE ABLATIONS OVER REAL FINAL6 ===', flush=True)
    for feat_nm, idx, weights in (
        ('df4_zero_f5', 0, (-0.05, -0.10, -0.15, -0.25)),
        ('df5_over_df4_pos', 1, (0.04, 0.08, 0.12)),
        ('sp_dup_decay', 4, (-0.10, -0.20, -0.35, -0.50)),
        ('seen_same_uid_earlier', 5, (-0.50, -1.00)),
        ('f1_pers_loo', 6, (0.05, 0.10)),
        ('f2_pers_loo', 7, (0.05, 0.10)),
    ):
        for w in weights:
            cands = {r: f6_z[r] + w * X_v4[r][:, idx] for r in reg_map}
            rep6 = _audit_6h(
                f'{feat_nm}_w{w:+.2f}', cands, real_f6, va_code, va_tgt, va_sc, va_uid, va_fid, va_ts, va_seg_f, va_coff
            )
            rg6 = rep6['regimes']
            print(
                f'  [{feat_nm:22s} w={w:+.2f}] '
                f'fresh={rg6["fresh"]["delta"]:+.6f}({rg6["fresh"]["halves_won"]}/6) '
                f'k4={rg6["pub_k4"]["delta"]:+.6f}({rg6["pub_k4"]["halves_won"]}/6) '
                f'k7={rg6["priv_k7"]["delta"]:+.6f}({rg6["priv_k7"]["halves_won"]}/6,t={rg6["priv_k7"]["t_stat"]:.2f}) '
                f'x2off={rg6["x2off_k7"]["delta"]:+.6f}({rg6["x2off_k7"]["halves_won"]}/6) '
                f'flip6={rg6["priv_k7"]["top1_flip_rate"]:.4f} J6={rep6["J_delta"]:+.6f}',
                flush=True,
            )

    print('\n=== PART 2: 5-FOLD USER-OOF TINY LISTNET OVER REAL FINAL6 ===', flush=True)
    u_hash = (np.abs(va_uid.astype(np.int64)) * np.int64(2654435761) + va_fid.astype(np.int64) * (va_uid == 0)) % 5
    has_clk = np.add.reduceat((va_tgt > 0.5).astype(np.int32), va_coff[:-1]) > 0
    nf = len(va_fid)
    K_PAD = 40

    for sub_nm, col_idx in (
        ('ct4_only(df4z5+ratio)', [0, 1]),
        ('dup_only(sp_dup+same_u)', [2, 3, 4, 5]),
        ('ct4+dup(no_loo)', [0, 1, 2, 3, 4, 5]),
        ('all8_v4', [0, 1, 2, 3, 4, 5, 6, 7]),
    ):
        d_in = len(col_idx)

        def _pack(reg):
            bz = f6_z[reg]
            X = X_v4[reg][:, col_idx]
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
        oof_d = {r: np.zeros(len(va_code), dtype=np.float64) for r in reg_map}
        ws = []
        for fk in range(5):
            torch.manual_seed(82 + fk)
            tr_idx = np.flatnonzero((u_hash != fk) & has_clk)
            va_m = (u_hash == fk)[va_code]
            lin = nn.Linear(d_in, 1, bias=False)
            nn.init.zeros_(lin.weight)
            opt = torch.optim.AdamW(lin.parameters(), lr=1e-2, weight_decay=0.5)
            for ep in range(20):
                perm = np.random.default_rng(82 + fk * 100 + ep).permutation(tr_idx)
                for bi in range(0, len(perm), 256):
                    fi = perm[bi : bi + 256]
                    loss_tot = 0.0
                    for Xp, bp, yp, mp in packs:
                        xb, bb, yb, mb = Xp[fi], bp[fi], yp[fi], mp[fi]
                        sc = bb + lin(xb).squeeze(-1)
                        logp = F.log_softmax(sc.masked_fill(mb < 0.5, -1e9), dim=-1)
                        ys = yb.sum(dim=-1, keepdim=True).clamp(min=1.0)
                        valid = (yb.sum(dim=-1) > 0).float()
                        loss_tot = loss_tot + (-(yb / ys * logp).sum(dim=-1) * valid).sum() / valid.sum().clamp(min=1.0)
                    opt.zero_grad()
                    loss_tot.backward()
                    opt.step()
            ws.append(lin.weight.detach().numpy()[0].copy())
            with torch.no_grad():
                for r in reg_map:
                    oof_d[r][va_m] = lin(torch.from_numpy(X_v4[r][va_m][:, col_idx])).squeeze(-1).numpy()
        wm = np.mean(ws, axis=0)
        wstr = ', '.join(f'{names[ci]}={wm[j]:+.3f}' for j, ci in enumerate(col_idx))
        for g in (0.5, 1.0):
            cands = {r: f6_z[r] + g * oof_d[r] for r in reg_map}
            rep6 = _audit_6h(
                f'{sub_nm}_g{g:.1f}', cands, real_f6, va_code, va_tgt, va_sc, va_uid, va_fid, va_ts, va_seg_f, va_coff
            )
            rg6 = rep6['regimes']
            print(
                f'  [{sub_nm:24s} g={g:.1f}] '
                f'fresh={rg6["fresh"]["delta"]:+.6f}({rg6["fresh"]["halves_won"]}/6) '
                f'k4={rg6["pub_k4"]["delta"]:+.6f}({rg6["pub_k4"]["halves_won"]}/6) '
                f'k7={rg6["priv_k7"]["delta"]:+.6f}({rg6["priv_k7"]["halves_won"]}/6,t={rg6["priv_k7"]["t_stat"]:.2f}) '
                f'x2off={rg6["x2off_k7"]["delta"]:+.6f}({rg6["x2off_k7"]["halves_won"]}/6) '
                f'flip6={rg6["priv_k7"]["top1_flip_rate"]:.4f} J6={rep6["J_delta"]:+.6f}',
                flush=True,
            )
        print(f'    weights: {wstr}', flush=True)


if __name__ == '__main__':
    main()
