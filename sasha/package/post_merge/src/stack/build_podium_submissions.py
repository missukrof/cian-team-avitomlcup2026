#!/usr/bin/env python3
"""Build final team `cian` podium submissions (Slot 2 SUB2A & Slot 1 #3 SUB3_NO_XT).

Self-contained post-merge ensemble builder using only relative paths inside the package:
  1. Reconstructs the 3-block base `M1A_pre = z(0.28*z(c46a) + 0.30*z(zp9) + 0.42*z(Sasha_ALL11_w490))`
     and maps `m1a` onto the exact empirical quantile distribution of `M1A_pre` (`M1A_eqm`).
  2. Builds Slot 2 (`SUB2A_m1a_3auth_KP06_Nf045_c51b045_exactleak.parquet`):
       S_SUB2A = M1A_eqm + 0.060 * KP + 0.045 * z(Nastya_final6) + 0.045 * z(Kirill_c51b)
  3. Builds Slot 1 / #3 Private LB (`SUB3_NO_XT_LPM15_PE5_exactleak.parquet`):
       p_mix = 0.245*sm(1.5*z(c46a)) + 0.262*sm(1.5*z(zp9)) + 0.367*sm(1.5*z(Sasha_ALL11_w490))
             + 0.052*sm(1.5*KP) + 0.039*sm(1.5*z(Nastya_final6)) + 0.035*sm(1.5*z(Kirill_c51b))
       LPM15 = z(log(max(p_mix, 1e-12)))
       S_SUB3_NO_XT = 0.90 * (S_SUB2A + 0.015 * z(Sasha_PE5_2seed)) + 0.10 * LPM15
  4. Preserves exact `m1a` ordering on all 117 known future-click leak feeds (`13,081` rows).
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import polars as pl


def make_feed_indexer(fids: np.ndarray):
    dif = np.flatnonzero(np.diff(fids)) + 1
    st = np.r_[0, dif].astype(np.int64)
    en = np.r_[dif, len(fids)].astype(np.int64)
    cnt = (en - st).astype(np.float64)
    f_count = len(st)
    fidx = np.repeat(np.arange(f_count, dtype=np.int32), (en - st))
    return f_count, st, en, cnt, fidx


def zfeed(x: np.ndarray, fidx: np.ndarray, cnt: np.ndarray, f_count: int) -> np.ndarray:
    x64 = x.astype(np.float64, copy=False)
    mu = np.bincount(fidx, weights=x64, minlength=f_count) / cnt
    dx = x64 - mu[fidx]
    sd = np.sqrt(np.bincount(fidx, weights=dx * dx, minlength=f_count) / cnt)
    return dx / np.where(sd < 1e-8, 1.0, sd)[fidx]


def softmax_feed(z: np.ndarray, fidx: np.ndarray, f_count: int, temp: float = 1.5) -> np.ndarray:
    x = (z * temp).astype(np.float64, copy=False)
    mx = np.full(f_count, -1e30, dtype=np.float64)
    np.maximum.at(mx, fidx, x)
    e = np.exp(np.clip(x - mx[fidx], -60.0, 0.0))
    sm = np.bincount(fidx, weights=e, minlength=f_count)
    return e / np.maximum(sm[fidx], 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg-root', type=Path, default=Path(__file__).resolve().parents[3])
    ap.add_argument('--team-blocks-dir', type=Path, default=None)
    ap.add_argument('--out-dir', type=Path, default=None)
    args = ap.parse_args()

    pkg = args.pkg_root.resolve()
    team_ext = (args.team_blocks_dir or (pkg / 'model_submissions/post_merge/team_external_blocks')).resolve()
    out_dir = (args.out_dir or (pkg / '_repro_verified_out')).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    pre_fam = pkg / 'model_submissions/pre_merge/family_blends'
    pre_full = pkg / 'model_submissions/pre_merge/full_solo_submissions'
    post_fam = pkg / 'model_submissions/post_merge/family_blends'
    post_team = pkg / 'model_submissions/post_merge/team_podium_submissions'

    m1a_df_orig = pl.read_parquet(post_team / 'm1a_3pil_c46_zp9_sA11.parquet')
    canon_df = (
        m1a_df_orig.select([pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64)])
        .sort(['feed_id', 'item_id'])
        .with_row_index('r')
    )
    fid = canon_df['feed_id'].to_numpy()
    iid = canon_df['item_id'].to_numpy()
    f_count, st, en, cnt_c, fidx = make_feed_indexer(fid)
    n_c = (en - st).astype(np.int64)

    def load_canon(path: Path) -> np.ndarray:
        d = pl.read_parquet(path)
        col = 'score' if 'score' in d.columns else [x for x in d.columns if x not in ('feed_id', 'item_id')][0]
        d = d.select(
            [
                pl.col('feed_id').cast(pl.Int64),
                pl.col('item_id').cast(pl.Int64),
                pl.col(col).cast(pl.Float64).alias('v'),
            ]
        )
        v = canon_df.join(d, on=['feed_id', 'item_id'], how='left').sort('r')['v'].to_numpy()
        assert not np.isnan(v).any(), f'NaN encountered aligning {path}'
        return v

    zt = lambda arr: zfeed(arr, fidx, cnt_c, f_count)
    sm_t = lambda arr: softmax_feed(arr, fidx, f_count, 1.5)

    m1a_t = load_canon(post_team / 'm1a_3pil_c46_zp9_sA11.parquet')
    c46_t = zt(load_canon(team_ext / 'kirill_c46a_main_test.parquet'))
    zp9_t = zt(load_canon(team_ext / 'kirill_zero_p9_v33_test.parquet'))
    sfull11_t = zt(load_canon(pre_full / 'sasha_FULL_ALL11_w490_PRELEAK_test.parquet'))
    kp_t = zt(load_canon(post_fam / 'sasha_KP_block_test.parquet'))
    pe5_t = zt(load_canon(pre_fam / 'sasha_PE5_2seed_test.parquet'))
    c51b_t = zt(load_canon(team_ext / 'kirill_c51b_fut116_test.parquet'))
    n_final_t = zt(load_canon(team_ext / 'nastya_final6_test.parquet'))

    m1a_pre_t = zt(0.28 * c46_t + 0.30 * zp9_t + 0.42 * sfull11_t)

    fut116_f = (load_canon(team_ext / 'kirill_rule_future_feed_test.parquet') > 0.5)[st]
    leak117_f = np.zeros(f_count, dtype=bool)
    for f in range(f_count):
        s0, s1 = st[f], en[f]
        m = s1 - s0
        rk = np.empty(m, dtype=np.float64)
        rk[np.argsort(m1a_pre_t[s0:s1], kind='mergesort')] = np.arange(1, m + 1, dtype=np.float64)
        if fut116_f[f] or (np.max(np.abs(m1a_t[s0:s1] - rk)) >= 2.0):
            leak117_f[f] = True

    o_t = np.lexsort((-m1a_pre_t, fidx))
    o_s = np.lexsort((-m1a_pre_t, -m1a_t, fidx))
    m1a_eqm_t = np.empty_like(m1a_pre_t)
    m1a_eqm_t[o_s] = m1a_pre_t[o_t]
    leak_rows = leak117_f[fidx]
    rk_m1a_exact = (np.repeat(n_c, n_c) + 1 - m1a_t).astype(np.float32)

    # Slot 2: SUB2A (0.40479915 Public LB)
    s2a_t = m1a_eqm_t + 0.06 * kp_t + 0.045 * n_final_t + 0.045 * c51b_t

    # Slot 1 (#3 Place Private LB: 0.40359042 / Public LB: 0.40487618): SUB3_NO_XT
    pm15_t = (
        0.245 * sm_t(c46_t)
        + 0.262 * sm_t(zp9_t)
        + 0.367 * sm_t(sfull11_t)
        + 0.052 * sm_t(kp_t)
        + 0.039 * sm_t(n_final_t)
        + 0.035 * sm_t(c51b_t)
    )
    lpm15_t = zt(np.log(np.maximum(pm15_t, 1e-12)))
    sub3_no_xt_t = 0.90 * (s2a_t + 0.015 * pe5_t) + 0.10 * lpm15_t

    for cand_name, score_vec, expected_md5 in [
        ('SUB2A_m1a_3auth_KP06_Nf045_c51b045_exactleak.parquet', s2a_t, 'ff748150fd2c83edc3c89e3e7f15c34c'),
        ('SUB3_NO_XT_LPM15_PE5_exactleak.parquet', sub3_no_xt_t, 'a67603734b7f2d2d12542b256f066ef5'),
    ]:
        o = np.lexsort((-m1a_t, -score_vec, fidx))
        rk = np.empty(len(score_vec), dtype=np.float32)
        rk[o] = (np.arange(len(score_vec)) - np.repeat(st, n_c) + 1).astype(np.float32)
        rk = np.where(leak_rows, rk_m1a_exact, rk)
        sc_out = (np.repeat(n_c, n_c).astype(np.float32) + 1.0 - rk).astype(np.float32)

        df_canon = pl.DataFrame({'feed_id': fid.astype(np.int32), 'item_id': iid.astype(np.int32), 'score': sc_out})
        df_out = (
            m1a_df_orig.select(['feed_id', 'item_id'])
            .join(df_canon, on=['feed_id', 'item_id'], how='left')
            .with_columns(
                pl.col('feed_id').cast(pl.Int32),
                pl.col('item_id').cast(pl.Int32),
                pl.col('score').cast(pl.Float32),
            )
        )
        out_p = out_dir / cand_name
        df_out.write_parquet(out_p, compression='zstd')
        got_md5 = hashlib.md5(out_p.read_bytes()).hexdigest()
        rel_out = out_p.relative_to(pkg) if out_p.is_relative_to(pkg) else out_p
        print(
            f'Saved ./{rel_out} | leak_feeds={int(leak117_f.sum())} | MD5={got_md5} (byte_exact={got_md5 == expected_md5})'
        )
        assert got_md5 == expected_md5, f'MD5 mismatch on {cand_name}: {got_md5} != {expected_md5}'


if __name__ == '__main__':
    main()
