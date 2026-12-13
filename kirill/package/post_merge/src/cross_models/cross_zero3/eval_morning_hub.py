"""Honest morning HMATCH 10.42% + dNLL + 5f-OOF + blind + PUB30 gate for CrossZero3 on Hub CPU."""

from __future__ import annotations
import os

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

FR_DIR = Path('work/fresh_1113/data')
RAW = Path('data/competition')
SH = Path(os.environ.get('SHARED_ROOT', '../../..')) / 'sasha/avito_cup_gemini'
HO = SH / 'stack/handoff_1206'
F12 = SH / 'fable_1202'
C51 = Path('work/fresh12_1126/share_c51b')
SHARED_PREDS = Path(os.environ.get('SHARED_ROOT', '../../..')) / 'kirill/avito_cross_preds_1206'


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    sv = np.load(F12 / 'stack_val.npz')
    vf = sv['feed_id'].astype(np.int64)
    vi = sv['item_id'].astype(np.int64)
    y = sv['y'].astype(np.float64)
    gi = sv['gi'].astype(np.int64)
    starts = sv['starts'].astype(np.int64)
    sizes = sv['sizes'].astype(np.int64)
    nF, n = len(starts), len(y)
    late = sv['late'].astype(bool)
    clean = sv['clean'].astype(bool)
    rule = sv['rule'].astype(np.float64)
    eps = sv['eps'].astype(np.float64)
    kv = vf * (1 << 32) + vi

    val_uids = np.load(FR_DIR / 'val/user_id.npy').astype(np.int64)
    val_fids = np.load(FR_DIR / 'val/feed_id.npy').astype(np.int64)
    sv_fids = vf[starts]
    if np.array_equal(val_fids, sv_fids):
        feed_uids = val_uids
    else:
        o_f = np.argsort(val_fids)
        pos_f = o_f[np.searchsorted(val_fids[o_f], sv_fids)]
        assert np.array_equal(val_fids[pos_f], sv_fids)
        feed_uids = val_uids[pos_f]
    user_folds = (np.abs(feed_uids) * 2654435761 % (1 << 32)) % 5

    r_pos = np.arange(n) - np.repeat(starts, sizes) + 1
    disc = 1.0 / np.log2(1.0 + r_pos)
    idcg = np.add.reduceat(y[np.lexsort((-y, gi))] * disc, starts)

    def fsum(x: np.ndarray) -> np.ndarray:
        return np.add.reduceat(x, starts)

    def ndcg_f(s: np.ndarray) -> np.ndarray:
        dcg = np.add.reduceat(y[np.lexsort((y, -s, gi))] * disc, starts)
        return np.divide(dcg, idcg, out=np.zeros(nF), where=idcg > 0)

    def zfeed_v(s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        m = (fsum(s) / sizes)[gi]
        d = s - m
        sd = np.sqrt(fsum(d * d) / np.maximum(sizes - 1, 1))
        sd[sizes < 2] = 0.0
        return d / (sd[gi] + 1e-6)

    def cal_nll_f(s: np.ndarray) -> np.ndarray:
        sz = zfeed_v(s)
        ys = np.maximum(fsum(y), 1.0)
        best_t, best_m = 1.0, 1e9
        for t in np.linspace(0.8, 1.4, 13):
            u = t * sz
            mx = np.maximum.reduceat(u, starts)
            lse = np.log(fsum(np.exp(u - mx[gi]))) + mx
            nll = -(fsum(y * (u - lse[gi]))) / ys
            m = float(nll[clean].mean())
            if m < best_m:
                best_m, best_t = m, float(t)
        u = best_t * sz
        mx = np.maximum.reduceat(u, starts)
        lse = np.log(fsum(np.exp(u - mx[gi]))) + mx
        return -(fsum(y * (u - lse[gi]))) / ys

    def fmt(d: np.ndarray) -> str:
        return f'{d.mean() * 1e4:+6.2f}±{d.std(ddof=1) / np.sqrt(len(d)) * 1e4:4.2f}'

    def tstat(d: np.ndarray) -> float:
        return float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-12))

    def ld_pq_v(p: Path, strict_order: bool = False) -> np.ndarray:
        t = pq.read_table(p, columns=['feed_id', 'item_id', 'score'])
        f, i, s = (
            t['feed_id'].to_numpy().astype(np.int64),
            t['item_id'].to_numpy().astype(np.int64),
            t['score'].to_numpy().astype(np.float64),
        )
        if np.array_equal(f, vf) and np.array_equal(i, vi):
            return s
        if strict_order:
            raise AssertionError(f'Val order mismatch in {p}')
        k = f * (1 << 32) + i
        o = np.argsort(k)
        pos = o[np.searchsorted(k[o], kv)]
        assert np.array_equal(k[pos], kv)
        return s[pos]

    tr_it = (
        pq.read_table(Path(os.environ.get('SHARED_ROOT', '../../..')) / 'sasha/avito_cup/FREEZE_1112/b5_inputs/out/train_items.parquet')['item_id']
        .to_numpy()
        .astype(np.int64)
    )
    b3 = (fsum((~np.isin(vi, tr_it)).astype(np.float64)) / sizes) >= 0.45

    ss = pq.read_table(RAW / 'sample_submission.parquet', columns=['feed_id', 'item_id'])
    ref_fid = ss['feed_id'].to_numpy().astype(np.int64)
    ref_iid = ss['item_id'].to_numpy().astype(np.int64)
    ref_key = ref_fid * (1 << 32) + ref_iid
    _, inv_f, cnt_f = np.unique(ref_fid, return_inverse=True, return_counts=True)
    nFt = len(cnt_f)

    def zfeed_t(s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        mu = np.bincount(inv_f, weights=s, minlength=nFt) / cnt_f
        d = s - mu[inv_f]
        sd = np.sqrt(np.bincount(inv_f, weights=d * d, minlength=nFt) / np.maximum(cnt_f - 1, 1))
        sd[cnt_f < 2] = 0.0
        return d / (sd[inv_f] + 1e-6)

    def rd_pq_t(p: Path, strict_order: bool = False) -> np.ndarray:
        t = pq.read_table(p, columns=['feed_id', 'item_id', 'score'])
        f, i, s = (
            t['feed_id'].to_numpy().astype(np.int64),
            t['item_id'].to_numpy().astype(np.int64),
            t['score'].to_numpy().astype(np.float64),
        )
        if np.array_equal(f, ref_fid) and np.array_equal(i, ref_iid):
            return s
        if strict_order:
            raise AssertionError(f'Test order mismatch in {p}')
        k = f * (1 << 32) + i
        o = np.argsort(k)
        pos = o[np.searchsorted(k[o], ref_key)]
        assert np.array_equal(k[pos], ref_key)
        return s[pos]

    fr_tf_fid = np.load(FR_DIR / 'test/feed_id.npy').astype(np.int64)
    fr_tf_ts = np.load(FR_DIR / 'test/ts.npy').astype(np.int64)
    pub_fids = fr_tf_fid[np.argsort(fr_tf_ts, kind='mergesort')[:8519]]
    pub_mask = np.isin(ref_fid, pub_fids)
    cold_mask = ~np.isin(ref_iid, tr_it)
    pub_cold = pub_mask & cold_mask

    f5corr = rd_pq_t(C51 / 'parts/f5corr_test.parquet')

    # Load all base pillars
    V_c46a = zfeed_v(ld_pq_v(C51 / 'parts/c46a_main_hmatch_val.parquet'))
    V_zp9 = zfeed_v(ld_pq_v(C51 / 'parts/zero_p9_v33_hmatch_val.parquet'))
    V_c51b = zfeed_v(ld_pq_v(C51 / 'c51b_hmatch_val.parquet'))
    V_sA11 = zfeed_v(sv['sA'] + 4.90 * zfeed_v(ld_pq_v(HO / 'sasha_ALL11_3FAM_val.parquet')))
    V_j2 = zfeed_v(ld_pq_v(HO / 'sasha_JOINT2_s1801_val.parquet'))
    V_j2_2s = zfeed_v(ld_pq_v(HO / 'sasha_JOINT2_2seed_val.parquet'))
    V_pe5_2s = zfeed_v(ld_pq_v(HO / 'sasha_PE5_2seed_val.parquet'))
    V_c4eq = zfeed_v(ld_pq_v(SHARED_PREDS / 'cross4_eq_val.parquet', strict_order=True))

    T_c46a = zfeed_t(rd_pq_t(C51 / 'parts/c46a_main_test.parquet'))
    T_zp9 = zfeed_t(rd_pq_t(C51 / 'parts/zero_p9_v33_test.parquet'))
    T_sA11 = zfeed_t(rd_pq_t(HO / 'sasha_FULL_ALL11_w490_PRELEAK_test.parquet'))
    T_j2 = zfeed_t(rd_pq_t(HO / 'sasha_JOINT2_s1801_test.parquet'))
    T_j2_2s = zfeed_t(rd_pq_t(HO / 'sasha_JOINT2_2seed_test.parquet'))
    T_pe5_2s = zfeed_t(rd_pq_t(HO / 'sasha_PE5_2seed_test.parquet'))
    T_c4eq = zfeed_t(rd_pq_t(SHARED_PREDS / 'cross4_eq_test.parquet', strict_order=True))

    # Verify our 3 models strictly aligned 1:1 and export crosszero3_eq_{val,test}.parquet
    m_names = ['cross5090_tabr_v33_s1', 'cross5090_pg_v33_s1', 'cross5090_unet_v3_s1']
    cz_v_list, cz_t_list = [], []
    md5_lines = []
    for nm in m_names:
        vp = SHARED_PREDS / f'{nm}_val.parquet'
        tp = SHARED_PREDS / f'{nm}_test.parquet'
        sv_i = ld_pq_v(vp, strict_order=True)
        st_i = rd_pq_t(tp, strict_order=True)
        assert np.isfinite(sv_i).all() and np.isfinite(st_i).all()
        cz_v_list.append(zfeed_v(sv_i))
        cz_t_list.append(zfeed_t(st_i))
        md5_lines.append(f'{md5_file(vp)}  {vp.name}')
        md5_lines.append(f'{md5_file(tp)}  {tp.name}')

    V_cz3 = zfeed_v(sum(cz_v_list) / 3.0)
    T_cz3 = zfeed_t(sum(cz_t_list) / 3.0)

    vp_eq = SHARED_PREDS / 'crosszero3_eq_val.parquet'
    tp_eq = SHARED_PREDS / 'crosszero3_eq_test.parquet'
    pq.write_table(
        pa.table({'feed_id': vf.astype(np.int32), 'item_id': vi.astype(np.int32), 'score': V_cz3.astype(np.float32)}),
        vp_eq,
    )
    pq.write_table(
        pa.table(
            {
                'feed_id': ref_fid.astype(np.int32),
                'item_id': ref_iid.astype(np.int32),
                'score': T_cz3.astype(np.float32),
            }
        ),
        tp_eq,
    )
    md5_lines.append(f'{md5_file(vp_eq)}  {vp_eq.name}')
    md5_lines.append(f'{md5_file(tp_eq)}  {tp_eq.name}')
    (SHARED_PREDS / 'MD5_crosszero3.txt').write_text('\n'.join(md5_lines) + '\n')
    print('[OK] Verified 1:1 alignment & exported crosszero3_eq_{val,test}.parquet + MD5_crosszero3.txt')

    V_M1A = zfeed_v(0.28 * V_c46a + 0.30 * V_zp9 + 0.42 * V_sA11)
    V_M3A = zfeed_v(0.94 * V_M1A + 0.06 * V_j2)
    V_M4A = zfeed_v(0.88 * V_M3A + 0.12 * V_c4eq)

    T_M1A = zfeed_t(0.28 * T_c46a + 0.30 * T_zp9 + 0.42 * T_sA11)
    T_M3A = zfeed_t(0.94 * T_M1A + 0.06 * T_j2)
    T_M4A = zfeed_t(0.88 * T_M3A + 0.12 * T_c4eq)

    V_zp9_cz3_50 = zfeed_v(0.50 * V_zp9 + 0.50 * V_cz3)
    T_zp9_cz3_50 = zfeed_t(0.50 * T_zp9 + 0.50 * T_cz3)

    # 1. SOLO & CORR TABLE
    print('\n=== 1. SOLO COMPARISON (HMATCH 10.42%) & CORRELATIONS ===')
    print(
        f'{"Model":28s} | {"all+r":>8s} | {"cln":>8s} | {"late":>8s} | {"b3":>8s} | {"NLL":>7s} | {"r_zp9":>6s} | {"r_c4eq":>6s} | {"r_M4A":>6s} | {"PUB_f5c":>7s}'
    )
    solos = [
        ('zero_p9_v33 (old 9m)', V_zp9, T_zp9),
        ('CrossZero3 (new 3m 5090)', V_cz3, T_cz3),
        ('0.5*zp9 + 0.5*CrossZero3', V_zp9_cz3_50, T_zp9_cz3_50),
        ('cross4_eq (H100 4m)', V_c4eq, T_c4eq),
        ('sasha_JOINT2_2seed', V_j2_2s, T_j2_2s),
        ('sasha_PE5_2seed', V_pe5_2s, T_pe5_2s),
        ('BASE M3A', V_M3A, T_M3A),
        ('BASE M4A (M3A+12%c4)', V_M4A, T_M4A),
    ]
    for nm, zv, zt in solos:
        nr = ndcg_f(zv + rule + eps)
        n0 = ndcg_f(zv + eps)
        nll = cal_nll_f(zv)[clean].mean()
        rc = float(np.corrcoef(zt[pub_cold], f5corr[pub_cold])[0, 1])
        print(
            f'{nm:28s} | {nr.mean():.6f} | {n0[clean].mean():.6f} | {nr[late].mean():.6f} | {nr[b3].mean():.6f} | '
            f'{nll:.5f} | {np.corrcoef(zv, V_zp9)[0, 1]:.4f} | {np.corrcoef(zv, V_c4eq)[0, 1]:.4f} | {np.corrcoef(zv, V_M4A)[0, 1]:.4f} | {rc:+.4f}'
        )

    # Paired test: CrossZero3 vs zero_p9_v33
    d_cz_zp = ndcg_f(V_cz3 + rule + eps) - ndcg_f(V_zp9 + rule + eps)
    dn_cz_zp = cal_nll_f(V_cz3)[clean] - cal_nll_f(V_zp9)[clean]
    d_50_zp = ndcg_f(V_zp9_cz3_50 + rule + eps) - ndcg_f(V_zp9 + rule + eps)
    dn_50_zp = cal_nll_f(V_zp9_cz3_50)[clean] - cal_nll_f(V_zp9)[clean]
    print('\n=== 2. ZERO PILLAR UPGRADE (SOLO PAIRED) ===')
    print(
        f'  CrossZero3  MINUS zero_p9 : all+r {fmt(d_cz_zp)} (t={tstat(d_cz_zp):+.2f}) | late {fmt(d_cz_zp[late])} | b3 {fmt(d_cz_zp[b3])} | dNLL {fmt(dn_cz_zp)} (t={tstat(dn_cz_zp):+.2f})'
    )
    print(
        f'  50/50 mix   MINUS zero_p9 : all+r {fmt(d_50_zp)} (t={tstat(d_50_zp):+.2f}) | late {fmt(d_50_zp[late])} | b3 {fmt(d_50_zp[b3])} | dNLL {fmt(dn_50_zp)} (t={tstat(dn_50_zp):+.2f})'
    )

    def eval_recipe_table(
        title: str,
        base_nm: str,
        base_v: np.ndarray,
        base_t: np.ndarray,
        recipes: list[tuple[str, np.ndarray, np.ndarray]],
    ) -> None:
        ref_nd = ndcg_f(base_v + rule + eps)
        ref_nll = cal_nll_f(base_v)[clean]
        base_top1 = pd.DataFrame({'f': ref_fid, 's': base_t}).groupby('f', sort=False)['s'].idxmax().to_numpy()
        base_top1_pub = base_top1[np.isin(ref_fid[base_top1], pub_fids)]
        rc_b = float(np.corrcoef(base_t[pub_cold], f5corr[pub_cold])[0, 1])
        print(f'\n=== {title} (base {base_nm} PUB_f5c={rc_b:+.5f}) ===')
        print(
            f'{"Recipe":38s} | {"dNDCG all":>13s} | {"dNDCG late":>13s} | {"dNDCG b3":>13s} | {"dNLL":>13s} | {"tNLL":>6s} | {"PUB_f5c":>8s} | {"flip%":>6s} | {"df5c_fl":>8s}'
        )
        for nm, zv, zt in recipes:
            nr = ndcg_f(zv + rule + eps)
            d = nr - ref_nd
            dn = cal_nll_f(zv)[clean] - ref_nll
            rc = float(np.corrcoef(zt[pub_cold], f5corr[pub_cold])[0, 1])
            top1 = pd.DataFrame({'f': ref_fid, 's': zt}).groupby('f', sort=False)['s'].idxmax().to_numpy()
            top1_pub = top1[np.isin(ref_fid[top1], pub_fids)]
            fl = top1_pub != base_top1_pub
            df5 = float((f5corr[top1_pub[fl]] - f5corr[base_top1_pub[fl]]).mean()) if fl.any() else 0.0
            print(
                f'{nm:38s} | {fmt(d):>13s} | {fmt(d[late]):>13s} | {fmt(d[b3]):>13s} | {fmt(dn):>13s} | {tstat(dn):+6.2f} | {rc:+.5f} | {100.0 * fl.mean():5.2f}% | {df5:+.5f}'
            )

    # Pre-registered clean recipes on top of M3A
    V_M1A_sw50 = zfeed_v(0.28 * V_c46a + 0.30 * V_zp9_cz3_50 + 0.42 * V_sA11)
    T_M1A_sw50 = zfeed_t(0.28 * T_c46a + 0.30 * T_zp9_cz3_50 + 0.42 * T_sA11)
    V_M1A_sw100 = zfeed_v(0.28 * V_c46a + 0.30 * V_cz3 + 0.42 * V_sA11)
    T_M1A_sw100 = zfeed_t(0.28 * T_c46a + 0.30 * T_cz3 + 0.42 * T_sA11)

    V_M3A_sw50 = zfeed_v(0.94 * V_M1A_sw50 + 0.06 * V_j2)
    T_M3A_sw50 = zfeed_t(0.94 * T_M1A_sw50 + 0.06 * T_j2)
    V_M3A_sw100 = zfeed_v(0.94 * V_M1A_sw100 + 0.06 * V_j2)
    T_M3A_sw100 = zfeed_t(0.94 * T_M1A_sw100 + 0.06 * T_j2)

    eval_recipe_table(
        '3. ON TOP OF M3A (ADD 0.05/0.10 & ZERO-PILLAR SWAP 50%/100%)',
        'M3A',
        V_M3A,
        T_M3A,
        [
            ('M3A + 0.05*CrossZero3', zfeed_v(0.95 * V_M3A + 0.05 * V_cz3), zfeed_t(0.95 * T_M3A + 0.05 * T_cz3)),
            ('M3A + 0.10*CrossZero3', zfeed_v(0.90 * V_M3A + 0.10 * V_cz3), zfeed_t(0.90 * T_M3A + 0.10 * T_cz3)),
            ('M3A swap50% zp9->CrossZero3', V_M3A_sw50, T_M3A_sw50),
            ('M3A swap100% zp9->CrossZero3', V_M3A_sw100, T_M3A_sw100),
        ],
    )

    # Pre-registered clean recipes on top of M4A (0.88*M3A + 0.12*cross4_eq)
    V_M4A_sw50 = zfeed_v(0.88 * V_M3A_sw50 + 0.12 * V_c4eq)
    T_M4A_sw50 = zfeed_t(0.88 * T_M3A_sw50 + 0.12 * T_c4eq)
    V_M4A_sw100 = zfeed_v(0.88 * V_M3A_sw100 + 0.12 * V_c4eq)
    T_M4A_sw100 = zfeed_t(0.88 * T_M3A_sw100 + 0.12 * T_c4eq)

    eval_recipe_table(
        '4. ON TOP OF M4A (M3A + 12% H100 cross4_eq)',
        'M4A',
        V_M4A,
        T_M4A,
        [
            ('M4A + 0.05*CrossZero3', zfeed_v(0.95 * V_M4A + 0.05 * V_cz3), zfeed_t(0.95 * T_M4A + 0.05 * T_cz3)),
            ('M4A + 0.10*CrossZero3', zfeed_v(0.90 * V_M4A + 0.10 * V_cz3), zfeed_t(0.90 * T_M4A + 0.10 * T_cz3)),
            ('M4A swap50% zp9->CrossZero3', V_M4A_sw50, T_M4A_sw50),
            ('M4A swap100% zp9->CrossZero3', V_M4A_sw100, T_M4A_sw100),
        ],
    )

    # 5-fold OOF and blind early->late for M4A swap gamma in [0.0, 0.25, 0.50, 0.75, 1.00]
    print('\n=== 5. 5-FOLD USER OOF & BLIND EARLY->LATE FOR ZERO-PILLAR SWAP INSIDE M4A ===')
    ref_m4a = ndcg_f(V_M4A + rule + eps)
    gammas = [0.0, 0.25, 0.50, 0.75, 1.00]
    nd_g = []
    for g in gammas:
        zp_g = zfeed_v((1.0 - g) * V_zp9 + g * V_cz3)
        m1_g = zfeed_v(0.28 * V_c46a + 0.30 * zp_g + 0.42 * V_sA11)
        m3_g = zfeed_v(0.94 * m1_g + 0.06 * V_j2)
        m4_g = zfeed_v(0.88 * m3_g + 0.12 * V_c4eq)
        nd_g.append(ndcg_f(m4_g + rule + eps))
    nd_g_arr = np.array(nd_g)
    oof_d = np.zeros(nF)
    oof_gs = []
    for fold in range(5):
        tr_m = user_folds != fold
        va_m = user_folds == fold
        bi = int(np.argmax(nd_g_arr[:, tr_m].mean(axis=1)))
        oof_gs.append(gammas[bi])
        oof_d[va_m] = nd_g_arr[bi, va_m] - ref_m4a[va_m]
    be = int(np.argmax(nd_g_arr[:, ~late].mean(axis=1)))
    bl_d = nd_g_arr[be, late] - ref_m4a[late]
    print(
        f'  M4A zp9->CrossZero3 swap | 5f-OOF {fmt(oof_d)} (t={tstat(oof_d):+.2f}, gammas={oof_gs}) | blind e->l {fmt(bl_d)} (g_e={gammas[be]:.2f})'
    )

    # Also check vs c51b
    ref_c51b = ndcg_f(V_c51b + rule + eps)
    d_m4a_c51 = ndcg_f(V_M4A + rule + eps) - ref_c51b
    d_m4a_sw50_c51 = ndcg_f(V_M4A_sw50 + rule + eps) - ref_c51b
    d_m4a_sw100_c51 = ndcg_f(V_M4A_sw100 + rule + eps) - ref_c51b
    print(f'\n=== 6. TOTAL GAIN VS c51b_hmatch ===')
    print(f'  M4A (H100 only)       : {fmt(d_m4a_c51)} (late {fmt(d_m4a_c51[late])}, b3 {fmt(d_m4a_c51[b3])})')
    print(
        f'  M4A + swap50% CZ3     : {fmt(d_m4a_sw50_c51)} (late {fmt(d_m4a_sw50_c51[late])}, b3 {fmt(d_m4a_sw50_c51[b3])})'
    )
    print(
        f'  M4A + swap100% CZ3    : {fmt(d_m4a_sw100_c51)} (late {fmt(d_m4a_sw100_c51[late])}, b3 {fmt(d_m4a_sw100_c51[b3])})'
    )


if __name__ == '__main__':
    main()
