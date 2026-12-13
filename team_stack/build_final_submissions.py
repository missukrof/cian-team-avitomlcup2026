#!/usr/bin/env python3
"""Team `cian` final submissions: SUB2A (Public 0.40479915) and SUB3_NO_XT (Public 0.40487618 / Private 0.40359042).

Submission path of the original 08.12 builders, line for line:
  - SUB2A (08.12 19:20) and LogProbMix LPM15 (08.12 20:25)
  - SUB3_NO_XT (08.12 20:41) = SUB3 family without x_t / x_mu; formula from sasha/package/README.md §4 and
    sasha/package/post_merge/src/stack/build_podium_submissions.py:  S = 0.90 * (S_SUB2A + 0.015 * z(PE5_2seed)) + 0.10 * LPM15.
Key order: the keys of m1a sorted by (feed_id, item_id), as in sasha/package/post_merge/src/stack/build_podium_submissions.py.
All per-feed operations are order-free, ties are broken by m1a (a permutation 1..M inside every feed).

Formulas (z = z-score inside the feed, population std, sd < 1e-9 -> 1):
  M1A_pre = z(0.28 z(c46a_main) + 0.30 z(zero_p9_v33) + 0.42 z(sasha_FULL_ALL11_w490_PRELEAK))
  M1A_eqm = M1A_pre values re-assigned in the order of m1a (exact monotone map onto m1a ranks)
  KP      = z(z(z(KFEAT59_5x) + z(KFEAT59_9x) + z(KFEAT59_top6)) + z(PE4))
  SUB2A   = M1A_eqm + 0.060 KP + 0.045 z(N_final) + 0.045 z(c51b_fut116)
  p_mix   = 0.245 sm(z c46a) + 0.262 sm(z zp9) + 0.367 sm(z ALL11_PRELEAK) + 0.052 sm(KP) + 0.039 sm(z N_final) + 0.035 sm(z c51b),
            sm(x) = softmax inside the feed of 1.5 x
  LPM15   = z(log(max(p_mix, 1e-12)))
  SUB3_NO_XT = 0.90 (SUB2A + 0.015 z(PE5_2seed)) + 0.10 LPM15
  rank inside the feed by score (ties -> m1a), 117 leak feeds (116 fut116 + feeds where m1a moved >= 2 places from M1A_pre) keep the
  m1a ranks exactly; written score = M + 1 - rank (float32), rows in the order of the m1a file, zstd.

Usage: python -I build_final_submissions.py --repo <repo root> --out <dir> [--block NAME=path ...]
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

BLOCKS = {  # name -> path relative to the repo root (artifacts as delivered by each author; see README.md, section "Входы")
    'm1a': 'kirill/package/model_submissions/post_merge/team_stacks_kirill/m1a_3pil_c46_zp9_sA11.parquet',
    'c46a_main': 'kirill/package/model_submissions/pre_merge/family_blends/c46a_main_test.parquet',
    'zero_p9_v33': 'kirill/package/model_submissions/pre_merge/family_blends/zero_p9_v33_test.parquet',
    'rule_future_feed': 'kirill/package/model_submissions/pre_merge/family_blends/rule_future_feed_test.parquet',
    'c51b_fut116': 'kirill/package/model_submissions/pre_merge/full_solo_submissions/c51b_warmC_p9_v33_a45_fut116.parquet',
    'sasha_ALL11_PRELEAK': 'sasha/package/model_submissions/pre_merge/full_solo_submissions/sasha_FULL_ALL11_w490_PRELEAK_test.parquet',
    'KFEAT59_5x': 'sasha/package/model_submissions/post_merge/family_blends/sasha_KFEAT59_5x_test.parquet',
    'KFEAT59_9x': 'sasha/package/model_submissions/post_merge/family_blends/sasha_KFEAT59_9x_test.parquet',
    'KFEAT59_top6': 'sasha/package/model_submissions/post_merge/family_blends/sasha_KFEAT59_top6_test.parquet',
    'PE4': 'sasha/package/model_submissions/pre_merge/family_blends/sasha_PE4_test.parquet',
    'PE5_2seed': 'sasha/package/model_submissions/pre_merge/family_blends/sasha_PE5_2seed_test.parquet',
    'N_final': 'nastya/package/model_submissions/post_merge/team_delivery/final_test.parquet',
}
EXPECTED_MD5 = {
    'SUB2A_m1a_3auth_KP06_Nf045_c51b045_exactleak.parquet': 'ff748150fd2c83edc3c89e3e7f15c34c',
    'SUB3_NO_XT_LPM15_PE5_exactleak.parquet': 'a67603734b7f2d2d12542b256f066ef5',
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument(
        '--block', action='append', default=[], help='NAME=path: replace an input block (e.g. a rebuilt one)'
    )
    a = ap.parse_args()
    paths = {k: (a.repo / v) for k, v in BLOCKS.items()}
    for spec in a.block:
        k, v = spec.split('=', 1)
        assert k in paths, f'unknown block {k}'
        paths[k] = Path(v)
    a.out.mkdir(parents=True, exist_ok=True)
    md5_in = {k: hashlib.md5(p.read_bytes()).hexdigest() for k, p in paths.items()}

    # ---- keys: m1a keys sorted by (feed_id, item_id) ----
    m1a_df_orig = pl.read_parquet(paths['m1a'])
    canon = m1a_df_orig.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64)).sort(
        ['feed_id', 'item_id']
    )
    FID, IID = canon['feed_id'].to_numpy(), canon['item_id'].to_numpy()
    dif = np.flatnonzero(np.diff(FID)) + 1
    st = np.r_[0, dif].astype(np.int64)
    en = np.r_[dif, len(FID)].astype(np.int64)
    n = en - st
    F = len(st)
    fidx = np.repeat(np.arange(F, dtype=np.int32), n)

    # ---- helpers: per-feed z-score and softmax ----
    key_t = pl.DataFrame({'feed_id': FID, 'item_id': IID}).with_row_index('r')

    def load_t(path, col=None):
        d = pl.read_parquet(path)
        c = col or ('score' if 'score' in d.columns else [x for x in d.columns if x not in ('feed_id', 'item_id')][0])
        d = d.select(
            [pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col(c).cast(pl.Float64).alias('v')]
        )
        v = key_t.join(d, on=['feed_id', 'item_id'], how='left').sort('r')['v'].to_numpy()
        assert not np.isnan(v).any(), path
        return v

    def zt(x):
        mu = np.bincount(fidx, weights=x, minlength=F) / n
        dx = x - mu[fidx]
        sd = np.sqrt(np.bincount(fidx, weights=dx * dx, minlength=F) / n)
        return dx / np.where(sd < 1e-9, 1.0, sd)[fidx]

    def sm_t(z, T=1.5):
        x = T * z
        mx = np.full(F, -np.inf)
        np.maximum.at(mx, fidx, x)
        e = np.exp(x - mx[fidx])
        s = np.bincount(fidx, weights=e, minlength=F)
        return e / s[fidx]

    # ---- base m1a and its 117 leak feeds ----
    m1a_t = load_t(paths['m1a'])
    c46_t = zt(load_t(paths['c46a_main']))
    zp9_t = zt(load_t(paths['zero_p9_v33']))
    sfull11_t = zt(load_t(paths['sasha_ALL11_PRELEAK']))
    M1A_pre_t = zt(0.28 * c46_t + 0.30 * zp9_t + 0.42 * sfull11_t)
    fut116_f = (load_t(paths['rule_future_feed']) > 0.5)[st]
    leak117_f = np.zeros(F, dtype=bool)
    for f in range(F):
        s0, s1 = st[f], en[f]
        M = s1 - s0
        rk = np.empty(M, dtype=np.float64)
        rk[np.argsort(M1A_pre_t[s0:s1], kind='mergesort')] = np.arange(1, M + 1, dtype=np.float64)
        if fut116_f[f] or (np.max(np.abs(m1a_t[s0:s1] - rk)) >= 2.0):
            leak117_f[f] = True
    o_t = np.lexsort((-M1A_pre_t, fidx))
    o_s = np.lexsort((-M1A_pre_t, -m1a_t, fidx))
    M1A_eqm_t = np.empty_like(M1A_pre_t)
    M1A_eqm_t[o_s] = M1A_pre_t[o_t]
    leak_rows = leak117_f[fidx]
    rk_m1a_exact = (np.repeat(n, n) + 1 - m1a_t).astype(np.float32)

    # ---- added signals ----
    c51b_t = zt(load_t(paths['c51b_fut116']))
    kf5_t, kf9_t, kftop6_t = (zt(load_t(paths[k])) for k in ('KFEAT59_5x', 'KFEAT59_9x', 'KFEAT59_top6'))
    pe4_t = zt(load_t(paths['PE4']))
    pe5_2s_t = zt(load_t(paths['PE5_2seed']))
    KP_t = zt(zt(kf5_t + kf9_t + kftop6_t) + pe4_t)
    n_final_t = zt(load_t(paths['N_final']))

    s2a_t = M1A_eqm_t + 0.06 * KP_t + 0.045 * n_final_t + 0.045 * c51b_t
    pm15_t = (
        0.245 * sm_t(c46_t, 1.5)
        + 0.262 * sm_t(zp9_t, 1.5)
        + 0.367 * sm_t(sfull11_t, 1.5)
        + 0.052 * sm_t(KP_t, 1.5)
        + 0.039 * sm_t(n_final_t, 1.5)
        + 0.035 * sm_t(c51b_t, 1.5)
    )
    lpm15_t = zt(np.log(np.maximum(pm15_t, 1e-12)))
    sub3_t = 0.90 * (s2a_t + 0.015 * pe5_2s_t) + 0.10 * lpm15_t

    report = {
        'inputs_md5': md5_in,
        'leak_feeds': int(leak117_f.sum()),
        'leak_rows': int(leak_rows.sum()),
        'fut116_feeds': int(fut116_f.sum()),
        'outputs': {},
    }
    for fname, s_test in (
        ('SUB2A_m1a_3auth_KP06_Nf045_c51b045_exactleak.parquet', s2a_t),
        ('SUB3_NO_XT_LPM15_PE5_exactleak.parquet', sub3_t),
    ):
        o = np.lexsort((-m1a_t, -s_test, fidx))
        rk = np.empty(len(s_test), dtype=np.float32)
        rk[o] = (np.arange(len(s_test)) - np.repeat(st, n) + 1).astype(np.float32)
        rk = np.where(leak_rows, rk_m1a_exact, rk)
        sc_out = (np.repeat(n, n).astype(np.float32) + 1.0 - rk).astype(np.float32)
        df_canon = pl.DataFrame({'feed_id': FID.astype(np.int32), 'item_id': IID.astype(np.int32), 'score': sc_out})
        df_out = (
            m1a_df_orig.select(['feed_id', 'item_id'])
            .join(df_canon, on=['feed_id', 'item_id'], how='left')
            .with_columns(
                pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').cast(pl.Float32)
            )
        )
        assert df_out.shape == (2904806, 3) and df_out.null_count().sum_horizontal()[0] == 0
        g = df_out.group_by('feed_id').agg(
            [
                pl.len().alias('M'),
                pl.col('score').n_unique().alias('nu'),
                pl.col('score').min().alias('mn'),
                pl.col('score').max().alias('mx'),
            ]
        )
        assert (
            len(g) == 28595
            and (g['M'] == g['nu']).all()
            and (g['mn'] == 1.0).all()
            and (g['mx'] == g['M'].cast(pl.Float32)).all()
        )
        out_path = a.out / fname
        df_out.write_parquet(out_path, compression='zstd')
        md5 = hashlib.md5(out_path.read_bytes()).hexdigest()
        report['outputs'][fname] = {'md5': md5, 'md5_equals_submitted': md5 == EXPECTED_MD5[fname]}
        print(f'{fname}: md5 {md5} (submitted {EXPECTED_MD5[fname]}, equal={md5 == EXPECTED_MD5[fname]})', flush=True)
    (a.out / 'build_report.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
