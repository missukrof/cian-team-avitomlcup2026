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


def compute_same_uid_earlier_mask(
    fid: np.ndarray, uid: np.ndarray, ts: np.ndarray, coff: np.ndarray, item: np.ndarray
) -> np.ndarray:
    """Strictly causal: 1.0 iff named user_id != 0 already saw item_id in a strictly earlier feed in this split."""
    M = np.diff(coff).astype(np.int64)
    n = len(item)
    ts_r = np.repeat(ts.astype(np.int64), M)
    uid_r = np.repeat(uid.astype(np.int64), M)
    fid_r = np.repeat(fid.astype(np.int64), M)
    out = np.zeros(n, dtype=np.float64)
    named = np.flatnonzero(uid_r != 0)
    if len(named) == 0:
        return out
    ord_n = named[np.lexsort((fid_r[named], ts_r[named], item[named], uid_r[named]))]
    u_s, it_s, t_s = uid_r[ord_n], item[ord_n], ts_r[ord_n]

    prev_t = -1
    prev_u = -1
    prev_it = -1
    first_t = -1
    for i, idx in enumerate(ord_n):
        u, it, t = int(u_s[i]), int(it_s[i]), int(t_s[i])
        if u == prev_u and it == prev_it:
            if t > first_t:
                out[idx] = 1.0
        else:
            prev_u, prev_it, first_t = u, it, t
    return out


def apply_greedy_dup_group_dedup(
    coff: np.ndarray,
    cat: np.ndarray,
    f4: np.ndarray,
    base_score: np.ndarray,
    same_uid_earlier: np.ndarray | None = None,
    *,
    dup_penalty: float = 0.80,
    tol_f4: float = 0.003,
    top_k: int = 30,
    lam_same_u: float = 1.5,
    mode: str = 'greedy_count',
) -> np.ndarray:
    """Greedy diversity reranking over top-K candidates sharing category and f4 proximity."""
    out = base_score.astype(np.float64).copy()
    if same_uid_earlier is not None and lam_same_u > 0.0:
        out -= lam_same_u * same_uid_earlier

    nf = len(coff) - 1
    for fi in range(nf):
        a, b = int(coff[fi]), int(coff[fi + 1])
        L = b - a
        if L <= 2:
            continue
        K = min(top_k, L)
        sc = out[a:b]

        P = min(L, K + 15)
        pool_loc = np.argsort(-sc, kind='mergesort')[:P]
        pool_sc = sc[pool_loc].copy()
        pool_cat = cat[a + pool_loc]
        pool_f4 = f4[a + pool_loc].astype(np.float64)
        same_mat = (pool_cat[:, None] == pool_cat[None, :]) & (np.abs(pool_f4[:, None] - pool_f4[None, :]) <= tol_f4)

        if mode == 'decay_pass':
            prior_cnt = np.tril(same_mat[:K, :K], k=-1).sum(axis=1)
            for rk in range(K):
                cnt = int(prior_cnt[rk])
                if cnt > 0:
                    out[a + int(pool_loc[rk])] -= dup_penalty * min(cnt, 3) / np.log2(rk + 2.0)
        else:
            chosen = np.zeros(P, dtype=bool)
            dup_cnt = np.zeros(P, dtype=np.int32)
            chosen_locs = []
            for rk in range(K):
                eff = pool_sc - dup_penalty * np.minimum(dup_cnt, 3) / np.log2(rk + 2.0)
                eff[chosen] = -1e18
                pick = int(np.argmax(eff))
                chosen[pick] = True
                chosen_locs.append(pick)
                dup_cnt += ((~chosen) & same_mat[pick]).astype(np.int32)

            rem = [j for j in range(P) if not chosen[j]]
            rem.sort(key=lambda j: -pool_sc[j])
            new_order = chosen_locs + rem
            sorted_vals = np.sort(pool_sc)[::-1]
            out[a + pool_loc[new_order]] = sorted_vals
    return out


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
    va_same_u = compute_same_uid_earlier_mask(va_fid, va_uid, va_ts, va_coff, va_item)
    va_f4 = va_f[:, 3].astype(np.float64)

    print('=== ZERO-LABEL GREEDY NEAR-DUP DEDUP SWEEP OVER REAL FINAL6 (0.39924 LB) ===', flush=True)
    best = None
    for mode in ('decay_pass', 'greedy_count'):
        for tol in (0.003, 0.005):
            for lam in (0.50, 0.80, 1.20, 1.80):
                cands = {
                    r: apply_greedy_dup_group_dedup(
                        va_coff,
                        va_cat,
                        va_f4,
                        f6_z[r],
                        va_same_u,
                        dup_penalty=lam,
                        tol_f4=tol,
                        top_k=30,
                        lam_same_u=1.5,
                        mode=mode,
                    )
                    for r in reg_map
                }
                rep4 = _audit_6h(
                    f'{mode}_t{tol}_l{lam}',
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
                    f'{mode}_t{tol}_l{lam}_vs_f6',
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
                rg6 = rep6['regimes']
                print(
                    f'  [{mode:12s} tol={tol:.3f} lam={lam:.2f}] '
                    f'fresh={rg6["fresh"]["delta"]:+.6f}({rg6["fresh"]["halves_won"]}/6) '
                    f'k4={rg6["pub_k4"]["delta"]:+.6f}({rg6["pub_k4"]["halves_won"]}/6,t={rg6["pub_k4"]["t_stat"]:.2f}) '
                    f'k7={rg6["priv_k7"]["delta"]:+.6f}({rg6["priv_k7"]["halves_won"]}/6,t={rg6["priv_k7"]["t_stat"]:.2f}) '
                    f'x2off={rg6["x2off_k7"]["delta"]:+.6f}({rg6["x2off_k7"]["halves_won"]}/6) '
                    f'dw={rep6["min_dw"]}/3 flip6={rg6["priv_k7"]["top1_flip_rate"]:.4f} J6={rep6["J_delta"]:+.6f}',
                    flush=True,
                )
                key = (rep6['pass_6_6'], rep6['min_hw'], rep6['min_dw'], rep6['J_delta'])
                if rep6['min_hw'] >= 6 and (best is None or key > best[0]):
                    best = (key, mode, tol, lam, rep4, rep6)

    if best is not None:
        _, mode, tol, lam, rep4, rep6 = best
        print(
            f'\n=== ZERO-LABEL DEDUP WINNER: {mode} tol={tol} lam={lam} | J_vs_f6={rep6["J_delta"]:+.6f} (6/6={rep6["pass_6_6"]}, dw={rep6["min_dw"]}/3) ===',
            flush=True,
        )

        with np.load(STORE / 'test/feeds.npz') as f:
            te_fid, te_uid, te_ts, te_coff = f['feed_id'], f['user_id'], f['ts'], f['c_off']
        with np.load(STORE / 'test/cand.npz') as c:
            te_item, te_cat, te_f = c['item'], c['cat'], c['f']
        te_M = np.diff(te_coff).astype(np.int64)
        te_code = np.repeat(np.arange(len(te_fid), dtype=np.int64), te_M)
        te_fids = np.repeat(te_fid, te_M)
        te_key = pl.DataFrame({'feed_id': te_fids, 'item_id': te_item}).with_row_index('_r')
        f6_sub = pl.read_parquet(SUB_DIR / 'final6_v2_record_verified.parquet')
        f6_te = (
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
        f6_te_z = zfeed(te_code, f6_te)
        te_same_u = compute_same_uid_earlier_mask(te_fid, te_uid, te_ts, te_coff, te_item)
        final_te = apply_greedy_dup_group_dedup(
            te_coff,
            te_cat,
            te_f[:, 3].astype(np.float64),
            f6_te_z,
            te_same_u,
            dup_penalty=lam,
            tol_f4=tol,
            top_k=30,
            lam_same_u=1.5,
            mode=mode,
        )
        flip6 = _top1_flip(f6_te, final_te, np.ones(len(te_fid), dtype=bool), te_coff)
        sample = pl.read_parquet(R6 / 'sample_submission.parquet').select('feed_id', 'item_id')
        clean_te = break_ties_fp32(te_fids, te_item, final_te)
        sub = sample.join(
            pl.DataFrame({'feed_id': te_fids, 'item_id': te_item, 'score': clean_te}),
            on=['feed_id', 'item_id'],
            how='left',
        )
        out_p = SUB_DIR / 'final6_sp_dedup_verified.parquet'
        sub.write_parquet(out_p)
        ver = verify_submission_frame(sub, sample)
        audit = {
            'mode': mode,
            'tol_f4': tol,
            'dup_penalty': lam,
            'lam_same_u': 1.5,
            'test_same_uid_earlier_hits': int(te_same_u.sum()),
            'test_top1_flip_vs_final6': round(flip6, 5),
            'gate_vs_final4': rep4,
            'gate_vs_final6': rep6,
            'verify_submission_frame': ver,
            'elapsed_sec': round(time.time() - t0, 1),
        }
        (SUB_DIR / 'final6_sp_dedup_verified_audit.json').write_text(json.dumps(audit, indent=2))
        print(
            f'[SAVED] {out_p} | test_same_uid_hits={int(te_same_u.sum())} | flip6={flip6:.5f} | verify={ver}',
            flush=True,
        )


if __name__ == '__main__':
    main()
