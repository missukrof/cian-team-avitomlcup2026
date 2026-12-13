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
from recipes_0400.common.metrics import ndcg_pessimistic_per_feed, zfeed
from recipes_0400.v2_0406.build_final6_trust_region import (
    R6,
    STORE,
    SUB_DIR,
    ResidualGateNet,
    _build_clean_X,
    _load_split,
    _make_segments,
)
from recipes_0400.v3_0410.build_final7_record import _load_split_v7


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    y = (y > 0.5).astype(np.int64)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    order = np.argsort(s, kind='mergesort')
    ys = y[order]
    ranks = np.arange(1, len(y) + 1, dtype=np.float64)

    ss = s[order]
    diff = np.r_[True, ss[1:] != ss[:-1], True]
    idx = np.flatnonzero(diff)
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a > 1:
            ranks[a:b] = 0.5 * (a + 1 + b)
    return float((ranks[ys == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _reproduce_real_final6(
    V, va_fid, va_uid, va_ts, va_coff, va_M, va_H, va_code, va_M_row, va_H_row, va_u0_row, va_seg_f, va_seg_row, va_tgt
):
    reg_map = {'fresh': 'val', 'pub_k4': 'val_k4', 'priv_k7': 'val_k7', 'x2off_k7': 'val_k7_x2off'}
    bases_z = {r: zfeed(va_code, V[r]['final4']) for r in reg_map}
    X_f6 = {}
    for r in reg_map:
        X_f6[r], _ = _build_clean_X(V[r], va_code, va_M_row, va_H_row, va_u0_row, include_e5_ns=True)
    d_in = X_f6['pub_k4'].shape[1]
    nf = len(va_fid)
    K_PAD = 64
    u_hash = (np.abs(va_uid.astype(np.int64)) * np.int64(2654435761) + va_fid.astype(np.int64) * (va_uid == 0)) % 5
    has_clk = np.add.reduceat((va_tgt > 0.5).astype(np.int32), va_coff[:-1]) > 0
    seg_t = torch.from_numpy(va_seg_f.astype(np.int64))
    non_cold_va = (va_seg_row != 3).astype(np.float64)

    def _pack(reg):
        bz, X = bases_z[reg], X_f6[reg]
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
    oof_d = {r: np.zeros(len(va_code), dtype=np.float64) for r in reg_map}
    for fk in range(5):
        torch.manual_seed(82 + fk)
        tr_idx = np.flatnonzero((u_hash != fk) & has_clk & (va_seg_f != 3))
        va_mask_r = (u_hash == fk)[va_code]
        model = ResidualGateNet(d_in, use_seg=True)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.5)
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
        with torch.no_grad():
            sr = torch.from_numpy(va_seg_row[va_mask_r].astype(np.int64))
            for r in reg_map:
                xr = torch.from_numpy(X_f6[r][va_mask_r])
                oof_d[r][va_mask_r] = model.delta(xr, sr).numpy().astype(np.float64)
    return {r: bases_z[r] + 0.35 * non_cold_va * oof_d[r] for r in reg_map}


def main():
    t0 = time.time()
    with np.load(STORE / 'val/feeds.npz') as f:
        va_fid, va_uid, va_ts, va_uemb, va_coff, va_hoff = (
            f['feed_id'],
            f['user_id'],
            f['ts'],
            f['uemb'],
            f['c_off'],
            f['h_off'],
        )
    with np.load(STORE / 'val/cand.npz') as c:
        va_item, va_eidx, va_cat, va_f, va_tgt, va_pos = (
            c['item'],
            c['eidx'],
            c['cat'],
            c['f'],
            c['tgt'].astype(np.float64),
            c['pos'],
        )
    with np.load(STORE / 'test/feeds.npz') as f:
        te_fid, te_uid, te_ts, te_uemb, te_coff, te_hoff = (
            f['feed_id'],
            f['user_id'],
            f['ts'],
            f['uemb'],
            f['c_off'],
            f['h_off'],
        )
    with np.load(STORE / 'test/cand.npz') as c:
        te_item, te_eidx, te_cat, te_f = c['item'], c['eidx'], c['cat'], c['f']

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

    te_M = np.diff(te_coff).astype(np.int64)
    te_H = np.diff(te_hoff).astype(np.int64)
    te_code = np.repeat(np.arange(len(te_fid), dtype=np.int64), te_M)
    te_M_row = np.repeat(te_M, te_M)
    te_seg_f = _make_segments(te_M, te_H, te_uid)
    te_seg_row = np.repeat(te_seg_f, te_M)
    te_key = pl.DataFrame({'feed_id': np.repeat(te_fid, te_M), 'item_id': te_item}).with_row_index('_r')

    reg_map = {'fresh': 'val', 'pub_k4': 'val_k4', 'priv_k7': 'val_k7', 'x2off_k7': 'val_k7_x2off'}
    V = {r: _load_split_v7(va_key, va_code, va_M_row, va_seg_row, suf) for r, suf in reg_map.items()}
    T = _load_split_v7(te_key, te_code, te_M_row, te_seg_row, 'test')

    f6 = _reproduce_real_final6(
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
    sc_k4 = f6['pub_k4']
    sc_k7 = f6['priv_k7']
    nd_k4 = ndcg_pessimistic_per_feed(va_code, va_tgt, sc_k4)
    nd_k7 = ndcg_pessimistic_per_feed(va_code, va_tgt, sc_k7)
    n_clk_f = np.add.reduceat((va_tgt > 0.5).astype(np.int64), va_coff[:-1])

    print('=================================================================')
    print('PROBE 1: ERROR & ORACLE DECOMPOSITION OF REAL FINAL6 (0.39924 LB)')
    print('=================================================================')
    print(
        f'Scored val feeds: {int(va_sc.sum())} / {len(va_fid)} | pub_k4={nd_k4[va_sc].mean():.6f} priv_k7={nd_k7[va_sc].mean():.6f}'
    )

    print('\n--- Breakdown by Feed Length M (priv_k7) ---')
    for lo, hi, nm in (
        (0, 20, 'M<=20'),
        (20, 40, '20<M<=40'),
        (40, 80, '40<M<=80'),
        (80, 120, '80<M<=120'),
        (120, 200, '120<M<=200'),
        (200, 99999, 'M>200'),
    ):
        m = va_sc & (va_M > lo) & (va_M <= hi)
        if m.any():
            print(
                f'  {nm:12s}: n={int(m.sum()):5d} ({m.sum() / va_sc.sum() * 100:5.1f}%) | k4={nd_k4[m].mean():.5f} k7={nd_k7[m].mean():.5f} | avg_clk={n_clk_f[m].mean():.2f}'
            )

    print('\n--- Breakdown by History H & Anon (priv_k7) ---')
    for mask, nm in (
        (va_sc & (va_uid == 0), 'uid==0 (anon)'),
        (va_sc & (va_uid != 0) & (va_H == 0), 'named H==0'),
        (va_sc & (va_uid != 0) & (va_H >= 1) & (va_H <= 5), 'named H=1..5'),
        (va_sc & (va_uid != 0) & (va_H >= 6) & (va_H <= 20), 'named H=6..20'),
        (va_sc & (va_uid != 0) & (va_H >= 21) & (va_H <= 60), 'named H=21..60'),
        (va_sc & (va_uid != 0) & (va_H > 60), 'named H>60'),
    ):
        if mask.any():
            print(
                f'  {nm:16s}: n={int(mask.sum()):5d} ({mask.sum() / va_sc.sum() * 100:5.1f}%) | k4={nd_k4[mask].mean():.5f} k7={nd_k7[mask].mean():.5f}'
            )

    print('\n--- Breakdown by Click Count ---')
    for mask, nm in (
        (va_sc & (n_clk_f == 1), '1 click'),
        (va_sc & (n_clk_f == 2), '2 clicks'),
        (va_sc & (n_clk_f >= 3), '3+ clicks'),
    ):
        print(
            f'  {nm:12s}: n={int(mask.sum()):5d} ({mask.sum() / va_sc.sum() * 100:5.1f}%) | k4={nd_k4[mask].mean():.5f} k7={nd_k7[mask].mean():.5f}'
        )

    clk_ranks = []
    oracle_ceil = {k: [] for k in (5, 10, 20, 40, 64, 100)}
    for fi in np.flatnonzero(va_sc):
        a, b = int(va_coff[fi]), int(va_coff[fi + 1])
        s = sc_k7[a:b]
        y = va_tgt[a:b]
        order = np.argsort(-s, kind='mergesort')
        ys = y[order]
        pos_c = np.flatnonzero(ys > 0.5) + 1
        clk_ranks.extend(pos_c.tolist())

        n_pos = int((y > 0.5).sum())
        idcg = np.sum(1.0 / np.log2(np.arange(2, n_pos + 2)))
        for K in oracle_ceil:
            kk = min(K, len(ys))
            yk = np.r_[np.sort(ys[:kk])[::-1], ys[kk:]]
            dcg = np.sum(yk / np.log2(np.arange(2, len(yk) + 2)))
            oracle_ceil[K].append(dcg / idcg)
    clk_ranks = np.array(clk_ranks)
    print('\n--- Clicked-Item Rank Distribution in final6 (priv_k7) ---')
    for lo, hi, nm in (
        (1, 1, 'Rank 1'),
        (2, 5, 'Rank 2..5'),
        (6, 10, 'Rank 6..10'),
        (11, 20, 'Rank 11..20'),
        (21, 40, 'Rank 21..40'),
        (41, 64, 'Rank 41..64'),
        (65, 99999, 'Rank >64'),
    ):
        frac = ((clk_ranks >= lo) & (clk_ranks <= hi)).mean() * 100
        print(f'  {nm:12s}: {frac:5.2f}% of all clicks')
    print('--- Oracle NDCG Ceiling if ONLY Top-K of final6 is Reranked Perfectly ---')
    for K, arr in oracle_ceil.items():
        print(
            f'  Top-{K:3d} Oracle Ceiling: {np.mean(arr):.5f}  (max gain over final6: +{np.mean(arr) - nd_k7[va_sc].mean():.5f})'
        )

    m_keys = [
        'b96',
        'ln_all6',
        'e5_ns_T1',
        'r1_joint_s82',
        'r1_xdec_s82',
        'r3_debiased_s82',
        'joint_v2_s82',
        'joint_v2_s83',
        'xdec_v2_s82',
        'xdec_v2_s83',
        'hstu_rf_s82',
        'hstu_rf_s83',
        'r2_cf_full_s82',
        'gbdt_300k_s82',
    ]
    nd_mat = np.column_stack([ndcg_pessimistic_per_feed(va_code, va_tgt, V['priv_k7'][k])[va_sc] for k in m_keys])
    best_per_feed = np.maximum(nd_mat.max(axis=1), nd_k7[va_sc])
    print(f'\n--- Model-Diversity Per-Feed Oracle across 14 families (priv_k7) ---')
    print(
        f'  final6={nd_k7[va_sc].mean():.5f} | best-of-14 oracle={best_per_feed.mean():.5f} (headroom +{best_per_feed.mean() - nd_k7[va_sc].mean():.5f})'
    )
    print('  Single-model priv_k7 NDCG & corr with final6:')
    for i, k in enumerate(m_keys):
        c = np.corrcoef(V['priv_k7'][k], sc_k7)[0, 1]
        win_f = (nd_mat[:, i] > nd_k7[va_sc] + 0.05).mean() * 100
        print(
            f'    {k:18s}: ndcg={nd_mat[:, i].mean():.5f} | corr_f6={c:.4f} | beats f6 by >0.05 on {win_f:4.1f}% feeds'
        )

    print('\n=================================================================')
    print('PROBE 2: u_emb IDENTITY RESOLUTION (uid==0 & CROSS-UID TWINS)')
    print('=================================================================')
    for sp_name, uid, uemb, fid, ts in (
        ('VAL', va_uid, va_uemb, va_fid, va_ts),
        ('TEST', te_uid, te_uemb, te_fid, te_ts),
    ):
        u = uemb.astype(np.float32)
        norms = np.linalg.norm(u, axis=1, keepdims=True)
        zero_u = norms[:, 0] < 1e-6
        un = u / np.maximum(norms, 1e-6)

        named_idx = np.flatnonzero((uid != 0) & (~zero_u))

        ord_u = named_idx[np.argsort(uid[named_idx], kind='mergesort')]
        u_sorted = uid[ord_u]
        same_cos, same_dt = [], []
        for i in range(len(ord_u) - 1):
            if u_sorted[i] == u_sorted[i + 1]:
                a, b = ord_u[i], ord_u[i + 1]
                same_cos.append(float(np.dot(un[a], un[b])))
                same_dt.append(abs(int(ts[b]) - int(ts[a])) / 3600.0)
        same_cos = np.array(same_cos)

        anon_idx = np.flatnonzero((uid == 0) & (~zero_u))
        if len(anon_idx) > 0:
            sim_max = np.zeros(len(anon_idx), dtype=np.float32)
            sim_best_named = np.zeros(len(anon_idx), dtype=np.float32)
            named_mask = (uid != 0) & (~zero_u)
            for a0 in range(0, len(anon_idx), 512):
                sub = anon_idx[a0 : a0 + 512]
                S = un[sub] @ un.T
                for j, idx_self in enumerate(sub):
                    S[j, idx_self] = -1.0
                sim_max[a0 : a0 + 512] = S.max(axis=1)
                sim_best_named[a0 : a0 + 512] = S[:, named_mask].max(axis=1)
            print(
                f'[{sp_name}] feeds={len(uid)} | zero_uemb={int(zero_u.sum())} ({zero_u.mean() * 100:.2f}%) | uid==0 non-zero={len(anon_idx)}'
            )
            if len(same_cos):
                print(
                    f'  Same-UID pairs ({len(same_cos)}): cos p10={np.quantile(same_cos, 0.1):.4f} med={np.median(same_cos):.4f} p90={np.quantile(same_cos, 0.9):.4f} | >0.99: {(same_cos > 0.99).mean() * 100:.1f}% | >0.999: {(same_cos > 0.999).mean() * 100:.1f}%'
                )
            print(
                f'  uid==0 max cos to ANY other feed: >0.95: {(sim_max > 0.95).mean() * 100:.1f}% | >0.99: {(sim_max > 0.99).mean() * 100:.1f}% | >0.999: {(sim_max > 0.999).mean() * 100:.1f}% ({int((sim_max > 0.999).sum())} feeds)'
            )
            print(
                f'  uid==0 max cos to NAMED feed:     >0.95: {(sim_best_named > 0.95).mean() * 100:.1f}% | >0.99: {(sim_best_named > 0.99).mean() * 100:.1f}% | >0.999: {(sim_best_named > 0.999).mean() * 100:.1f}% ({int((sim_best_named > 0.999).sum())} feeds)'
            )

    print('\n=================================================================')
    print('PROBE 3: FULL f1..f5 JOINT TRAJECTORY & RESIDUAL ALPHA OVER FINAL6')
    print('=================================================================')

    va_ts_r = np.repeat(va_ts, va_M)
    va_uid_r = np.repeat(va_uid, va_M)
    va_fid_r = np.repeat(va_fid, va_M)
    va_sc_r = np.repeat(va_sc, va_M)

    p_f6 = np.zeros(len(va_tgt), dtype=np.float64)
    for fi in range(len(va_fid)):
        a, b = int(va_coff[fi]), int(va_coff[fi + 1])
        s = sc_k4[a:b]
        e = np.exp(s - s.max())
        p_f6[a:b] = e / e.sum() * max(1.0, va_tgt[a:b].sum())
    resid_f6 = va_tgt - p_f6

    ord_it = np.lexsort((va_fid_r, va_ts_r, va_item))
    it_s = va_item[ord_it]
    ts_s = va_ts_r[ord_it]
    ui_s = va_uid_r[ord_it]
    fi_s = va_fid_r[ord_it]
    f_s = va_f[ord_it].astype(np.float64)
    y_s = va_tgt[ord_it]
    res_s = resid_f6[ord_it]
    sc_s = va_sc_r[ord_it]
    f6_s = sc_k4[ord_it]

    chg = np.r_[True, it_s[1:] != it_s[:-1]]
    starts = np.flatnonzero(chg)
    ends = np.r_[starts[1:], len(it_s)]

    near_diffs = []
    fut_rows = []
    same_u_fut = []
    same_u_past = []

    for a, b in zip(starts, ends):
        if b - a <= 1:
            continue
        t_b = ts_s[a:b]
        u_b = ui_s[a:b]
        fi_b = fi_s[a:b]
        f_b = f_s[a:b]
        for loc in range(b - a):
            if not sc_s[a + loc]:
                continue
            t0_i, u0_i, fi0_i = t_b[loc], u_b[loc], fi_b[loc]

            if (
                loc + 1 < b - a
                and abs(t_b[loc + 1] - t0_i) < 300
                and fi_b[loc + 1] != fi0_i
                and (u0_i == 0 or u_b[loc + 1] != u0_i)
            ):
                near_diffs.append(np.abs(f_b[loc + 1] - f_b[loc]))

            if u0_i != 0:
                has_p = any(u_b[k] == u0_i and fi_b[k] != fi0_i and t_b[k] < t0_i for k in range(loc))
                has_f = any(u_b[k] == u0_i and fi_b[k] != fi0_i and t_b[k] > t0_i for k in range(loc + 1, b - a))
                if has_p:
                    same_u_past.append((y_s[a + loc], res_s[a + loc], f6_s[a + loc]))
                if has_f:
                    same_u_fut.append((y_s[a + loc], res_s[a + loc], f6_s[a + loc]))

            p_lo = int(np.searchsorted(t_b, t0_i + 600, side='left'))
            for k in range(p_lo, b - a):
                if fi_b[k] != fi0_i and (u0_i == 0 or u_b[k] != u0_i):
                    df = f_b[k] - f_b[loc]
                    fut_rows.append(
                        (
                            df[0],
                            df[1],
                            df[2],
                            df[3],
                            df[4],
                            float(t_b[k] - t0_i),
                            y_s[a + loc],
                            res_s[a + loc],
                            f6_s[a + loc],
                        )
                    )
                    break

    near_diffs = np.array(near_diffs)
    fut_arr = np.array(fut_rows)
    print(f'Near-simultaneous (|dt|<5m, diff user) same-item |Δf| ({len(near_diffs)} pairs):')
    for j in range(5):
        print(
            f'  |Δf{j + 1}|: mean={near_diffs[:, j].mean():.5f} med={np.median(near_diffs[:, j]):.5f} frac_exact0={(near_diffs[:, j] < 1e-7).mean() * 100:5.1f}%'
        )
    print(
        f'\nFuture (>=10m, diff user) Δf1..Δf5 predictive power ({len(fut_arr)} scored rows, base CTR={fut_arr[:, 6].mean():.5f}):'
    )
    for j in range(5):
        v = fut_arr[:, j]
        auc_v = _auc(fut_arr[:, 6], v)
        corr_res = np.corrcoef(v, fut_arr[:, 7])[0, 1]
        frac_neg = (v < -1e-6).mean() * 100
        frac_pos = (v > 1e-6).mean() * 100
        frac_zero = (np.abs(v) <= 1e-6).mean() * 100
        print(
            f'  Δf{j + 1}: AUC={auc_v:.5f} | corr(resid_f6)={corr_res:+.5f} | pos={frac_pos:5.1f}% zero={frac_zero:5.1f}% neg={frac_neg:5.1f}%'
        )

    z5 = np.abs(fut_arr[:, 4]) <= 1e-6
    print(f'  Conditioned on Δf5==0 ({int(z5.sum())} rows, CTR={fut_arr[z5, 6].mean():.5f}):')
    for j in (0, 1, 2, 3):
        v = fut_arr[z5, j]
        print(
            f'    Δf{j + 1} | Δf5==0: AUC={_auc(fut_arr[z5, 6], v):.5f} | corr(resid_f6)={np.corrcoef(v, fut_arr[z5, 7])[0, 1]:+.5f}'
        )

    if same_u_past:
        sup = np.array(same_u_past)
        print(
            f'\nSame-UID item seen in EARLIER val feed ({len(sup)} rows): CTR={sup[:, 0].mean():.5f} (vs overall {va_tgt[va_sc_r].mean():.5f}) | mean_resid_f6={sup[:, 1].mean():+.5f}'
        )
    if same_u_fut:
        suf = np.array(same_u_fut)
        print(
            f'Same-UID item seen in LATER val feed   ({len(suf)} rows): CTR={suf[:, 0].mean():.5f} (vs overall {va_tgt[va_sc_r].mean():.5f}) | mean_resid_f6={suf[:, 1].mean():+.5f}'
        )

    print('\n=================================================================')
    print('PROBE 4: TOP-10 CATEGORY & NEAR-DUP COMPETITION IN FINAL6')
    print('=================================================================')
    same_cat_stats = {k: [0, 0.0, 0.0] for k in (0, 1, 2, 3)}
    dup_group_stats = {0: [0, 0.0, 0.0], 1: [0, 0.0, 0.0]}
    for fi in np.flatnonzero(va_sc):
        a, b = int(va_coff[fi]), int(va_coff[fi + 1])
        order = np.argsort(-sc_k4[a:b], kind='mergesort')[:10]
        cats_seen = {}
        f4_seen = []
        for idx_loc in order:
            g = a + idx_loc
            c_i = int(va_cat[g])
            f4_i = float(va_f[g, 3])
            prev_c = min(cats_seen.get(c_i, 0), 3)
            same_cat_stats[prev_c][0] += 1
            same_cat_stats[prev_c][1] += va_tgt[g]
            same_cat_stats[prev_c][2] += resid_f6[g]
            in_dup = int(any(cc == c_i and abs(ff4 - f4_i) <= 0.003 for cc, ff4 in f4_seen))
            dup_group_stats[in_dup][0] += 1
            dup_group_stats[in_dup][1] += va_tgt[g]
            dup_group_stats[in_dup][2] += resid_f6[g]
            cats_seen[c_i] = cats_seen.get(c_i, 0) + 1
            f4_seen.append((c_i, f4_i))
    print('Inside final6 Top-10, by count of HIGHER-ranked items of SAME category:')
    for k, (cnt, ysum, rsum) in same_cat_stats.items():
        print(
            f'  prev_same_cat={k}: n={cnt:5d} | CTR={ysum / max(cnt, 1):.5f} | mean_resid_f6={rsum / max(cnt, 1):+.5f}'
        )
    print(
        'Inside final6 Top-10, by whether a HIGHER-ranked item is in the SAME near-duplicate group (same cat & |Δf4|<=0.003):'
    )
    for k, (cnt, ysum, rsum) in dup_group_stats.items():
        print(
            f'  is_dup_group={k}: n={cnt:5d} | CTR={ysum / max(cnt, 1):.5f} | mean_resid_f6={rsum / max(cnt, 1):+.5f}'
        )

    print('\n=================================================================')
    print('PROBE 5: EXACT VAL_SCORED vs TEST DISTRIBUTION SHIFT AUDIT')
    print('=================================================================')
    va_sc_f = va_sc
    va_sc_row = va_sc_r
    print(f'{"Metric":28s} | {"VAL (scored)":>14s} | {"TEST (all)":>14s}')
    print('-' * 64)
    rows_cmp = [
        ('N feeds', f'{int(va_sc_f.sum())}', f'{len(te_fid)}'),
        ('N cand rows', f'{int(va_sc_row.sum())}', f'{len(te_item)}'),
        ('Mean M (cand/feed)', f'{va_M[va_sc_f].mean():.2f}', f'{te_M.mean():.2f}'),
        ('Median M', f'{np.median(va_M[va_sc_f]):.1f}', f'{np.median(te_M):.1f}'),
        ('M > 120 frac (%)', f'{(va_M[va_sc_f] > 120).mean() * 100:.2f}%', f'{(te_M > 120).mean() * 100:.2f}%'),
        ('Mean H (hist/feed)', f'{va_H[va_sc_f].mean():.2f}', f'{te_H.mean():.2f}'),
        ('H == 0 frac (%)', f'{(va_H[va_sc_f] == 0).mean() * 100:.2f}%', f'{(te_H == 0).mean() * 100:.2f}%'),
        ('uid == 0 (anon) (%)', f'{(va_uid[va_sc_f] == 0).mean() * 100:.2f}%', f'{(te_uid == 0).mean() * 100:.2f}%'),
        (
            'seg_cold (anon|H0) (%)',
            f'{(va_seg_f[va_sc_f] == 3).mean() * 100:.2f}%',
            f'{(te_seg_f == 3).mean() * 100:.2f}%',
        ),
        (
            'Missing c_emb (eidx<0) (%)',
            f'{(va_eidx[va_sc_row] < 0).mean() * 100:.2f}%',
            f'{(te_eidx < 0).mean() * 100:.2f}%',
        ),
        (
            'Time span (hours)',
            f'{(va_ts[va_sc_f].max() - va_ts[va_sc_f].min()) / 3600:.1f}h',
            f'{(te_ts.max() - te_ts.min()) / 3600:.1f}h',
        ),
        (
            'Feeds / hour density',
            f'{va_sc_f.sum() / max((va_ts[va_sc_f].max() - va_ts[va_sc_f].min()) / 3600, 1):.1f}',
            f'{len(te_fid) / max((te_ts.max() - te_ts.min()) / 3600, 1):.1f}',
        ),
        (
            'f5t2 > 0 cov (val_k4/test)',
            f'{(V["pub_k4"]["f5t2"][va_sc_row] > 1e-6).mean() * 100:.2f}%',
            f'{(T["f5t2"] > 1e-6).mean() * 100:.2f}%',
        ),
        (
            'f5t2 < 0 cov (val_k4/test)',
            f'{(V["pub_k4"]["f5t2"][va_sc_row] < -1e-6).mean() * 100:.2f}%',
            f'{(T["f5t2"] < -1e-6).mean() * 100:.2f}%',
        ),
        (
            'f5t2 > 0 cov (val_k7/test)',
            f'{(V["priv_k7"]["f5t2"][va_sc_row] > 1e-6).mean() * 100:.2f}%',
            f'{(T["f5t2"] > 1e-6).mean() * 100:.2f}%',
        ),
        (
            'f5t2 < 0 cov (val_k7/test)',
            f'{(V["priv_k7"]["f5t2"][va_sc_row] < -1e-6).mean() * 100:.2f}%',
            f'{(T["f5t2"] < -1e-6).mean() * 100:.2f}%',
        ),
        (
            'f5_hawkes != 0 (k4/test)',
            f'{(np.abs(V["pub_k4"]["f5_hawkes_v3"][va_sc_row]) > 1e-6).mean() * 100:.2f}%',
            f'{(np.abs(T["f5_hawkes_v3"]) > 1e-6).mean() * 100:.2f}%',
        ),
        ('Mean f1', f'{va_f[va_sc_row, 0].mean():.4f}', f'{te_f[:, 0].mean():.4f}'),
        ('Mean f2', f'{va_f[va_sc_row, 1].mean():.4f}', f'{te_f[:, 1].mean():.4f}'),
        ('Mean f3', f'{va_f[va_sc_row, 2].mean():.4f}', f'{te_f[:, 2].mean():.4f}'),
        ('Mean f4', f'{va_f[va_sc_row, 3].mean():.4f}', f'{te_f[:, 3].mean():.4f}'),
        ('Mean f5', f'{va_f[va_sc_row, 4].mean():.4f}', f'{te_f[:, 4].mean():.4f}'),
    ]
    for nm, v1, v2 in rows_cmp:
        print(f'{nm:28s} | {v1:>14s} | {v2:>14s}')
    print(f'\nDone in {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
