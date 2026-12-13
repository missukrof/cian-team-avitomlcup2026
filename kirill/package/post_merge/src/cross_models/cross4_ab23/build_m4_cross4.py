"""Build verified Final A (m4a_m3a_cross4_w12.parquet) & Final B 0%-valFT (m4b_zs_m3b_cross4_w12.parquet) + export Cross4 to NFS."""

from __future__ import annotations
import os

from collections import defaultdict
import hashlib
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

T0 = time.time()
FR_DIR = Path('work/fresh_1113/data')
RAW = Path('data/competition')
SH = Path(os.environ.get('SHARED_ROOT', '../../..')) / 'sasha/avito_cup_gemini'
HO = SH / 'stack/handoff_1206'
F12 = SH / 'fable_1202'
C51 = Path('work/fresh12_1126/share_c51b')
RUNS = Path('work/fresh12_1126/agy/cross_full_0612/runs')
OUT_SUB = Path('work/fresh12_1126/agy/subs')
SHARE = Path(os.environ.get('SHARED_ROOT', '../../..')) / 'kirill/avito_cross_preds_1206'


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT_SUB.mkdir(parents=True, exist_ok=True)
    SHARE.mkdir(parents=True, exist_ok=True)

    # 1. Load reference sample_submission order
    ss = pq.read_table(RAW / 'sample_submission.parquet', columns=['feed_id', 'item_id'])
    ref_fid = ss['feed_id'].to_numpy().astype(np.int64)
    ref_iid = ss['item_id'].to_numpy().astype(np.int64)
    N = len(ref_fid)
    ref_key = ref_fid * (1 << 32) + ref_iid
    _, inv_f, cnt_f = np.unique(ref_fid, return_inverse=True, return_counts=True)
    nF = len(cnt_f)
    assert N == 2_904_806, N

    def zf_t(s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        mu = np.bincount(inv_f, weights=s, minlength=nF) / cnt_f
        d = s - mu[inv_f]
        sd = np.sqrt(np.bincount(inv_f, weights=d * d, minlength=nF) / np.maximum(cnt_f - 1, 1))
        sd[cnt_f < 2] = 0.0
        return d / (sd[inv_f] + 1e-6)

    def rd_pq_t(p: Path) -> np.ndarray:
        t = pq.read_table(p, columns=['feed_id', 'item_id', 'score'])
        f, i, s = (
            t['feed_id'].to_numpy().astype(np.int64),
            t['item_id'].to_numpy().astype(np.int64),
            t['score'].to_numpy().astype(np.float64),
        )
        if np.array_equal(f, ref_fid) and np.array_equal(i, ref_iid):
            return s
        k = f * (1 << 32) + i
        o = np.argsort(k)
        pos = o[np.searchsorted(k[o], ref_key)]
        assert np.array_equal(k[pos], ref_key), f'Key mismatch in {p}'
        return s[pos]

    # 2. Exact Sasha leak_sub + leak_link_sub flags + BIT-EXACT verification
    def load_split(sp: str) -> pd.DataFrame:
        d = pd.concat(
            [
                pq.read_table(p, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'history__item_id']).to_pandas()
                for p in sorted((RAW / sp / 'impressions').glob('*.parquet'))
            ],
            ignore_index=True,
        )
        d['split'] = sp
        return d

    F = pd.concat([load_split('val'), load_split('test')], ignore_index=True)
    F_test = F[F['split'] == 'test'].sort_values('timestamp', kind='mergesort')
    pub_fids = set(F_test['feed_id'].iloc[:8519].astype(np.int64).tolist())
    pub_mask = np.isin(ref_fid, list(pub_fids))

    fid_arr = F['feed_id'].to_numpy().astype(np.int64)
    uid_arr = F['user_id'].to_numpy().astype(np.int64)
    ts_arr = F['timestamp'].to_numpy().astype(np.int64)
    split_arr = F['split'].to_numpy()
    hist_sets, item_to_hfeeds, fid_to_meta, uid_to_feeds = {}, defaultdict(list), {}, defaultdict(list)
    for idx in range(len(F)):
        fid = int(fid_arr[idx])
        u = int(uid_arr[idx])
        fid_to_meta[fid] = (u, int(ts_arr[idx]), split_arr[idx])
        if u > 0:
            uid_to_feeds[u].append(idx)
        h = F['history__item_id'].iat[idx]
        hs = set(int(x) for x in h if x > 0) if (h is not None and len(h) > 0) else set()
        hist_sets[fid] = hs
        for x in hs:
            item_to_hfeeds[x].append(fid)

    fp_set, fn_set = set(), set()
    for u, idxs in uid_to_feeds.items():
        if len(idxs) < 2:
            continue
        idxs_s = sorted(idxs, key=lambda k: int(ts_arr[k]))
        for ai in range(len(idxs_s)):
            ia = idxs_s[ai]
            if split_arr[ia] != 'test':
                continue
            fa, ta = int(fid_arr[ia]), int(ts_arr[ia])
            ca = set(int(x) for x in F['item_id'].iat[ia])
            ha = hist_sets[fa]
            for bi in range(ai + 1, len(idxs_s)):
                ib = idxs_s[bi]
                if int(ts_arr[ib]) <= ta:
                    continue
                fb = int(fid_arr[ib])
                hb = hist_sets[fb]
                cb = set(int(x) for x in F['item_id'].iat[ib])
                for x in (ca & hb) - ha:
                    fp_set.add((fa, x))
                for x in ca & cb:
                    fn_set.add((fa, x))

    link_set, pair_cache = set(fp_set), {}
    for idx in range(len(F)):
        if split_arr[idx] != 'test':
            continue
        fa = int(fid_arr[idx])
        ha = hist_sets[fa]
        if len(ha) < 20:
            continue
        ta = int(ts_arr[idx])
        for x in F['item_id'].iat[idx]:
            x = int(x)
            if x in ha or (fa, x) in link_set:
                continue
            for fb in item_to_hfeeds.get(x, ()):
                if fb == fa or fid_to_meta[fb][1] <= ta:
                    continue
                c_ab = pair_cache.get((fa, fb))
                if c_ab is None:
                    hb = hist_sets[fb]
                    c_ab = 0 if len(hb) < 20 else len(ha & hb)
                    pair_cache[(fa, fb)] = c_ab
                if c_ab >= 20:
                    link_set.add((fa, x))
                    break

    fp_uid = np.fromiter((1 if (f, i) in fp_set else 0 for f, i in zip(ref_fid, ref_iid)), dtype=np.int8, count=N)
    fn_uid = np.fromiter((1 if (f, i) in fn_set else 0 for f, i in zip(ref_fid, ref_iid)), dtype=np.int8, count=N)
    link_all = np.fromiter((1 if (f, i) in link_set else 0 for f, i in zip(ref_fid, ref_iid)), dtype=np.int8, count=N)

    def apply_rules(sc: np.ndarray) -> np.ndarray:
        s1 = np.asarray(sc, dtype=np.float64) + 1e4 * fp_uid - 1e4 * ((fn_uid == 1) & (fp_uid == 0))
        r1 = (
            pd.DataFrame({'f': ref_fid, 's': s1})
            .groupby('f', sort=False)['s']
            .rank(method='first')
            .to_numpy(dtype=np.float64)
        )
        s2 = zf_t(r1) + 1e4 * link_all
        return (
            pd.DataFrame({'f': ref_fid, 's': s2})
            .groupby('f', sort=False)['s']
            .rank(method='first')
            .to_numpy(dtype=np.float32)
        )

    s_a11_pre = rd_pq_t(HO / 'sasha_FULL_ALL11_w490_PRELEAK_test.parquet')
    s_a11_fin = rd_pq_t(HO / 'sasha_FULL_ALL11_w490_FINAL_test.parquet')
    diffs_repro = int((apply_rules(s_a11_pre) != s_a11_fin.astype(np.float32)).sum())
    assert diffs_repro == 0, f'Rule repro mismatch: {diffs_repro}'
    print(f'[OK] BIT-EXACT rule repro on ALL11: {diffs_repro}/{N} diffs ({time.time() - T0:.1f}s)', flush=True)

    # 3. Export Cross4_eq val/test aligned parquets for Sasha
    c4_names = [
        'cross_j2_d384_ab23v2_s2001',
        'cross_j2_d384_had_ab23v2_s2002',
        'cross_pe5_d320_ab23v2_s2101',
        'cross_pe5_d384_had_ab23v2_s2102',
    ]
    sv = np.load(F12 / 'stack_val.npz')
    vf, vi = sv['feed_id'].astype(np.int64), sv['item_id'].astype(np.int64)
    starts, sizes, gi = sv['starts'].astype(np.int64), sv['sizes'].astype(np.int64), sv['gi'].astype(np.int64)
    fsum_v = lambda x: np.add.reduceat(x, starts)

    def zf_v(s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        m = (fsum_v(s) / sizes)[gi]
        d = s - m
        sd = np.sqrt(fsum_v(d * d) / np.maximum(sizes - 1, 1))
        sd[sizes < 2] = 0.0
        return d / (sd[gi] + 1e-6)

    c4_v = sum(zf_v(pq.read_table(SHARE / f'{nm}_val.parquet')['score'].to_numpy()) for nm in c4_names) / 4.0
    c4_t = sum(zf_t(rd_pq_t(SHARE / f'{nm}_test.parquet')) for nm in c4_names) / 4.0
    c4_v = zf_v(c4_v)
    c4_t = zf_t(c4_t)

    pq.write_table(
        pa.table(
            {
                'feed_id': pa.array(vf.astype(np.int32)),
                'item_id': pa.array(vi.astype(np.int32)),
                'score': pa.array(c4_v.astype(np.float32)),
            }
        ),
        SHARE / 'cross4_eq_val.parquet',
        compression='zstd',
    )
    pq.write_table(
        pa.table(
            {
                'feed_id': pa.array(ref_fid.astype(np.int32)),
                'item_id': pa.array(ref_iid.astype(np.int32)),
                'score': pa.array(c4_t.astype(np.float32)),
            }
        ),
        SHARE / 'cross4_eq_test.parquet',
        compression='zstd',
    )

    # 4. Build Final A & Final B (0% val-FT) + full PUB30/PRV70 audit
    T_c46 = zf_t(rd_pq_t(C51 / 'parts/c46a_main_test.parquet'))
    T_c46z = zf_t(rd_pq_t(C51 / 'parts/c46a_zs_test.parquet'))
    T_zp9 = zf_t(rd_pq_t(C51 / 'parts/zero_p9_v33_test.parquet'))
    T_s11 = zf_t(s_a11_pre)
    T_j1 = zf_t(rd_pq_t(HO / 'sasha_JOINT2_s1801_test.parquet'))
    T_M1A = zf_t(0.28 * T_c46 + 0.30 * T_zp9 + 0.42 * T_s11)
    T_M2A = zf_t(0.26 * T_c46z + 0.32 * T_zp9 + 0.42 * T_s11)
    T_M3A = zf_t(0.94 * T_M1A + 0.06 * T_j1)
    T_M3B = zf_t(0.94 * T_M2A + 0.06 * T_j1)

    tr_it = (
        pq.read_table(Path(os.environ.get('SHARED_ROOT', '../../..')) / 'sasha/avito_cup/FREEZE_1112/b5_inputs/out/train_items.parquet')['item_id']
        .to_numpy()
        .astype(np.int64)
    )
    cold_mask = ~np.isin(ref_iid, tr_it)
    pub_cold = pub_mask & cold_mask
    prv_cold = (~pub_mask) & cold_mask
    f5corr = rd_pq_t(C51 / 'parts/f5corr_test.parquet')
    anc = rd_pq_t(C51 / 'parts/anchor_test.parquet')
    anc_nl = rd_pq_t(C51 / 'parts/anchor_noleak_test.parquet')
    f5all = zf_t(f5corr) + zf_t(anc - anc_nl)
    c51b_fut = zf_t(rd_pq_t(OUT_SUB / 'c51b_warmC_p9_v33_a45_fut116.parquet'))

    top1_m3a = pd.DataFrame({'f': ref_fid, 's': T_M3A}).groupby('f', sort=False)['s'].idxmax().to_numpy()
    top1_m3a_pub = top1_m3a[np.isin(ref_fid[top1_m3a], list(pub_fids))]
    top1_c51 = pd.DataFrame({'f': ref_fid, 's': c51b_fut}).groupby('f', sort=False)['s'].idxmax().to_numpy()
    top1_c51_pub = top1_c51[np.isin(ref_fid[top1_c51], list(pub_fids))]

    finals_dir = SHARE / 'finals'
    finals_dir.mkdir(parents=True, exist_ok=True)

    for nm, pre_sc in [
        ('m4a_m3a_cross4_w12', 0.88 * T_M3A + 0.12 * c4_t),
        ('m4b_zs_m3b_cross4_w12', 0.88 * T_M3B + 0.12 * c4_t),
    ]:
        fin = apply_rules(pre_sc)
        assert len(fin) == N and np.isfinite(fin).all(), f'Bad scores in {nm}'
        # Check 0 constant feeds
        f_min = pd.Series(fin).groupby(ref_fid, sort=False).min().to_numpy()
        f_max = pd.Series(fin).groupby(ref_fid, sort=False).max().to_numpy()
        const_feeds = int(((f_max - f_min) == 0).sum())
        assert const_feeds == 0, f'Constant feeds: {const_feeds}'

        tbl = pa.table(
            {
                'feed_id': pa.array(ref_fid.astype(np.int32), type=pa.int32()),
                'item_id': pa.array(ref_iid.astype(np.int32), type=pa.int32()),
                'score': pa.array(fin.astype(np.float32), type=pa.float32()),
            }
        )
        p_out = OUT_SUB / f'{nm}.parquet'
        pq.write_table(tbl, p_out, compression='zstd')
        p_sh = finals_dir / f'{nm}.parquet'
        pq.write_table(tbl, p_sh, compression='zstd')
        md5_out = md5_file(p_out)
        md5_sh = md5_file(p_sh)
        assert md5_out == md5_sh

        z_pre = zf_t(pre_sc)
        rc_f5c = float(np.corrcoef(z_pre[pub_cold], f5corr[pub_cold])[0, 1])
        rc_f5a = float(np.corrcoef(z_pre[pub_cold], f5all[pub_cold])[0, 1])
        rv_f5a = float(np.corrcoef(z_pre[prv_cold], f5all[prv_cold])[0, 1])
        r_m3a = float(np.corrcoef(z_pre, T_M3A)[0, 1])
        r_c51 = float(np.corrcoef(z_pre, c51b_fut)[0, 1])
        t1 = pd.DataFrame({'f': ref_fid, 's': z_pre}).groupby('f', sort=False)['s'].idxmax().to_numpy()
        t1_pub = t1[np.isin(ref_fid[t1], list(pub_fids))]
        fl_m3 = t1_pub != top1_m3a_pub
        fl_c51 = t1_pub != top1_c51_pub
        df5c_m3 = float((f5corr[t1_pub[fl_m3]] - f5corr[top1_m3a_pub[fl_m3]]).mean())
        df5c_c51 = float((f5corr[t1_pub[fl_c51]] - f5corr[top1_c51_pub[fl_c51]]).mean())
        df5a_c51 = float((f5all[t1_pub[fl_c51]] - f5all[top1_c51_pub[fl_c51]]).mean())

        # Check 100% link_all top positioning
        df_chk = pd.DataFrame({'f': ref_fid, 's': fin, 'lnk': link_all})
        lnk_feeds = df_chk[df_chk['lnk'] == 1]['f'].unique()
        sub_l = df_chk[df_chk['f'].isin(lnk_feeds)]
        ok_top = 0
        for _, g in sub_l.groupby('f', sort=False):
            k = int(g['lnk'].sum())
            top_k_lnk = int(g.nlargest(k, 's')['lnk'].sum())
            if top_k_lnk == k:
                ok_top += 1
        assert ok_top == len(lnk_feeds), f'link_all top check failed: {ok_top}/{len(lnk_feeds)}'

        print(
            f'[BUILT] {nm}.parquet | rows={N:,} | md5={md5_out} | size={p_out.stat().st_size / 1e6:.1f}MB | const_feeds={const_feeds} | link_top={ok_top}/{len(lnk_feeds)}\n'
            f'        PUB30: r_pub_c(f5c)={rc_f5c:+.5f}, r_pub_c(f5a)={rc_f5a:+.5f}, r_prv_c(f5a)={rv_f5a:+.5f} | '
            f'r(M3A)={r_m3a:.5f}, r(c51b)={r_c51:.5f}\n'
            f'        flips vs M3A: {100 * fl_m3.mean():.2f}% (df5c={df5c_m3:+.5f}) | vs c51b: {100 * fl_c51.mean():.2f}% (df5c={df5c_c51:+.5f}, df5a={df5a_c51:+.5f})',
            flush=True,
        )

    # Update README and MD5.txt on NFS share
    readme = """# Кросс-фичевые модели Кирилла (X2[37] + CF18 + pop6 + ab23_v2, 0% val-FT, 07.12.2026)

Обучены с нуля на полном train (3.15M лент x 3.0 ep, cosine->0, EMA=0.9996, 0% кликов val) на Hub H100.
Объединяют Сашины X2(37) + CF18 + pop6 и наши 23 бездрейфовых A/B-счётчика ab23_v2 (raw23 + zero-init + feed_drop=0.25 + sync pop_drop=0.60).
Порядок строк: val -> stack_val.npz (HMATCH 10.42%), test -> sample_submission.parquet.

## Модели (соло HMATCH 10.42%)
- cross_j2_d384_ab23v2_s2001:     all+r=0.40773 (late=0.40816, NLL=3.7185, PUB_f5c=+0.2470, zd_s=0.0005)
- cross_j2_d384_had_ab23v2_s2002: all+r=0.40923 (late=0.40884, NLL=3.7162, PUB_f5c=+0.2403, zd_s=0.0004)
- cross_pe5_d320_ab23v2_s2101:    all+r=0.40862 (late=0.40921, NLL=3.7162, PUB_f5c=+0.2413, zd_s=0.0025)
- cross_pe5_d384_had_ab23v2_s2102:all+r=0.40902 (late=0.40939, NLL=3.7177, PUB_f5c=+0.2530, zd_s=0.0009)
- cross4_eq (равный z-пул 4 моделей): all+r=0.41117 (late=0.41195, NLL=3.7042, PUB_f5c=+0.2491)

## Финалы (finals/)
- m4a_m3a_cross4_w12.parquet:    0.88*z(M3A) + 0.12*z(cross4_eq) + leak_sub + leak_link_sub (HMATCH +4.94 bp vs M3A / +11.77 bp vs c51b, dNLL -48.14e-4)
- m4b_zs_m3b_cross4_w12.parquet: 0.88*z(M3B_0%valFT) + 0.12*z(cross4_eq) + leak_sub + leak_link_sub (HMATCH +5.26 bp vs M3B / +12.38 bp vs c51b, dNLL -46.54e-4)
"""
    (SHARE / 'README.md').write_text(readme)
    md5_lines = [f'{md5_file(p)}  {p.name}' for p in sorted(SHARE.glob('*.parquet'))]
    for p in sorted(finals_dir.glob('*.parquet')):
        md5_lines.append(f'{md5_file(p)}  finals/{p.name}')
    (SHARE / 'MD5.txt').write_text('\n'.join(md5_lines) + '\n')
    subprocess.run(['chmod', '-R', 'a+rX', str(SHARE)], check=True)
    print(f'[SHARE] Updated {SHARE} (README.md + MD5.txt, chmod a+rX) in {time.time() - T0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
