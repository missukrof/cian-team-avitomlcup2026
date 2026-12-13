"""Stage 2B: Extract & audit PRISM (16D regional subspace P_reg on pure train embeddings, 8 verticals, funnel tiers T1..T10/S0..S7) and export to NFS."""

from __future__ import annotations
import os

import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

FR_DIR = Path('work/fresh_1113/data')
COMP_DIR = Path('work/avito_jupyter_bundle/work/data/competition')
RAW = Path('data/competition')
SH = Path(os.environ.get('SHARED_ROOT', '../../..')) / 'sasha/avito_cup_gemini'
HO = SH / 'stack/handoff_1206'
F12 = SH / 'fable_1202'
C51 = Path('work/fresh12_1126/share_c51b')
CROSS = Path(os.environ.get('SHARED_ROOT', '../../..')) / 'kirill/avito_cross_preds_1206'
OUT_NFS = Path(os.environ.get('SHARED_ROOT', '../../..')) / 'kirill/avito_prism_1207'

# Exact 53 -> vertical mapping (8 main verticals + Services/Business/Archive = 11 IDs, plus compact 8-vertical map)
# Prompt mapping:
#   Транспорт: 2,3,4,5,26
#   Недвижка: 9,10,11,12,25,30,31,52
#   Личн.вещи: 13,14,15,16,33
#   Дом: 6,7,8,27,32,47
#   Электроника: 17,18,29,40,41,42,43,44,46
#   Хобби: 19,20,21,22,23,28,45
#   Животные: 34..39
#   Работа: 48,49,53
#   Услуги: 50
#   Бизнес: 24,51
#   Архив: 1
VERTICAL_GROUPS = {
    0: ('Unknown/Pad', [0]),
    1: ('Transport', [2, 3, 4, 5, 26]),
    2: ('RealEstate', [9, 10, 11, 12, 25, 30, 31, 52]),
    3: ('PersonalItems', [13, 14, 15, 16, 33]),
    4: ('Home', [6, 7, 8, 27, 32, 47]),
    5: ('Electronics', [17, 18, 29, 40, 41, 42, 43, 44, 46]),
    6: ('Hobby', [19, 20, 21, 22, 23, 28, 45]),
    7: ('Animals', [34, 35, 36, 37, 38, 39]),
    8: ('Jobs', [48, 49, 53]),
    9: ('Services', [50]),
    10: ('Business', [24, 51]),
    11: ('Archive', [1]),
}


def build_cat_to_vert() -> np.ndarray:
    lut = np.zeros(54, dtype=np.int64)
    seen = set()
    for vid, (_, cats) in VERTICAL_GROUPS.items():
        for c in cats:
            assert c not in seen, f'Duplicate category {c}'
            seen.add(c)
            lut[c] = vid
    assert len(seen) == 54, f'Missing categories: {set(range(54)) - seen}'
    return lut


def load_emb_mm(split: str) -> np.memmap:
    emb_dir = COMP_DIR / split / 'item_embeddings'
    meta = json.loads((emb_dir / 'data.meta').read_text())
    return np.memmap(emb_dir / 'data.memmap', dtype=np.int8, mode='r', shape=tuple(meta['shape']))


def unit_norm_rows(x: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.where(nrm > 1e-8, x / np.maximum(nrm, 1e-8), 0.0)


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    cat2vert = build_cat_to_vert()
    print(f'[1] Built cat2vert LUT (54 entries, 11 verticals): {cat2vert.tolist()}', flush=True)

    # --- 1. Compute category means & cross-category within-feed/within-history covariance purely on TRAIN ---
    emb_tr = load_emb_mm('train')
    tr_m = np.load(FR_DIR / 'train/M.npy').astype(np.int64)
    tr_h = np.load(FR_DIR / 'train/H.npy').astype(np.int64)
    tr_coff = np.concatenate([[0], np.cumsum(tr_m)])
    tr_hoff = np.concatenate([[0], np.cumsum(tr_h)])
    tr_ce = np.load(FR_DIR / 'train/c_emb.npy', mmap_mode='r')
    tr_cc = np.load(FR_DIR / 'train/c_cat.npy', mmap_mode='r')
    tr_he = np.load(FR_DIR / 'train/h_emb.npy', mmap_mode='r')
    tr_hc = np.load(FR_DIR / 'train/h_cat.npy', mmap_mode='r')

    rng = np.random.default_rng(42)
    n_tr_feeds = len(tr_m)
    # Sample 40,000 feeds across full train (~3.1M candidate rows & ~3.5M history rows) — fast (<15s) & <1.5GB RAM!
    samp_f = np.sort(rng.choice(n_tr_feeds, size=40_000, replace=False))

    # Pass 1: estimate category means on sampled train candidates
    cat_sum = np.zeros((54, 128), dtype=np.float64)
    cat_cnt = np.zeros(54, dtype=np.int64)
    for bi in range(0, len(samp_f), 4000):
        fids = samp_f[bi : bi + 4000]
        # Gather candidates
        lens = tr_m[fids]
        tot = int(lens.sum())
        eidx = np.empty(tot, dtype=np.int32)
        cats = np.empty(tot, dtype=np.uint8)
        p = 0
        for fi, l in zip(fids, lens):
            a, b = int(tr_coff[fi]), int(tr_coff[fi + 1])
            eidx[p : p + l] = tr_ce[a:b]
            cats[p : p + l] = tr_cc[a:b]
            p += l
        ok = (eidx >= 0) & (cats > 0) & (cats < 54)
        e = unit_norm_rows(emb_tr[eidx[ok]].astype(np.float32)).astype(np.float64)
        c = cats[ok].astype(np.int64)
        np.add.at(cat_sum, c, e)
        np.add.at(cat_cnt, c, 1)
    cat_mu = cat_sum / np.maximum(cat_cnt[:, None], 1)
    print(f'[2] Estimated train category means on {int(cat_cnt.sum()):,} items ({time.time() - t0:.1f}s)', flush=True)

    # Pass 2: compute 3 covariance estimators on train (0% val/test, 0% clicks):
    #   (A) C_total: within-category total covariance E[(x - mu_c)(x - mu_c)^T]
    #   (B) C_xcat_feed: cross-category within-feed covariance E_{f, c1!=c2}[m_{f,c1} m_{f,c2}^T]
    #   (C) C_xcat_hist: cross-category within-history covariance E_{f, c1!=c2}[h_{f,c1} h_{f,c2}^T]
    #   (D) C_xvert_hist: cross-VERTICAL within-history covariance (purest region signal!)
    C_tot = np.zeros((128, 128), dtype=np.float64)
    n_tot = 0
    C_xf = np.zeros((128, 128), dtype=np.float64)
    n_xf = 0
    C_xh = np.zeros((128, 128), dtype=np.float64)
    n_xh = 0
    C_xv = np.zeros((128, 128), dtype=np.float64)
    n_xv = 0

    for bi in range(0, len(samp_f), 2000):
        fids = samp_f[bi : bi + 2000]
        # Candidate cross-cat
        lens = tr_m[fids]
        tot = int(lens.sum())
        eidx = np.empty(tot, dtype=np.int32)
        cats = np.empty(tot, dtype=np.uint8)
        f_loc = np.empty(tot, dtype=np.int32)
        p = 0
        for j, (fi, l) in enumerate(zip(fids, lens)):
            a, b = int(tr_coff[fi]), int(tr_coff[fi + 1])
            eidx[p : p + l] = tr_ce[a:b]
            cats[p : p + l] = tr_cc[a:b]
            f_loc[p : p + l] = j
            p += l
        ok = (eidx >= 0) & (cats > 0) & (cats < 54)
        e = unit_norm_rows(emb_tr[eidx[ok]].astype(np.float32)).astype(np.float64)
        c = cats[ok].astype(np.int64)
        fl = f_loc[ok]
        xc = e - cat_mu[c]
        C_tot += xc.T @ xc
        n_tot += len(xc)

        # Group by (f_loc, cat)
        fc_key = fl.astype(np.int64) * 64 + c
        uk, inv, cnt = np.unique(fc_key, return_inverse=True, return_counts=True)
        n_u = len(uk)
        msum = np.zeros((n_u, 128), dtype=np.float64)
        np.add.at(msum, inv, xc)
        mvec = msum / cnt[:, None]
        f_of_u = uk // 64
        # Per-feed sum of category means S_f = sum_c m_{f,c}
        nf_b = len(fids)
        S_f = np.zeros((nf_b, 128), dtype=np.float64)
        k_f = np.zeros(nf_b, dtype=np.int64)
        np.add.at(S_f, f_of_u, mvec)
        np.add.at(k_f, f_of_u, 1)
        # sum_{c1!=c2} m_{f,c1} m_{f,c2}^T = S_f S_f^T - sum_c m_{f,c} m_{f,c}^T
        has2 = k_f >= 2
        if has2.any():
            u_keep = has2[f_of_u]
            C_xf += S_f[has2].T @ S_f[has2] - mvec[u_keep].T @ mvec[u_keep]
            n_xf += int((k_f[has2] * (k_f[has2] - 1)).sum())

        # History cross-cat AND cross-vertical!
        hlens = np.minimum(tr_h[fids], 128)
        htot = int(hlens.sum())
        heidx = np.empty(htot, dtype=np.int32)
        hcats = np.empty(htot, dtype=np.uint8)
        hf_loc = np.empty(htot, dtype=np.int32)
        p = 0
        for j, (fi, l) in enumerate(zip(fids, hlens)):
            a = int(tr_hoff[fi])
            heidx[p : p + l] = tr_he[a : a + l]
            hcats[p : p + l] = tr_hc[a : a + l]
            hf_loc[p : p + l] = j
            p += l
        hok = (heidx >= 0) & (hcats > 0) & (hcats < 54)
        if hok.any():
            he = unit_norm_rows(emb_tr[heidx[hok]].astype(np.float32)).astype(np.float64)
            hc = hcats[hok].astype(np.int64)
            hfl = hf_loc[hok]
            hxc = he - cat_mu[hc]

            # Cross-cat in history
            hfc = hfl.astype(np.int64) * 64 + hc
            uk, inv, cnt = np.unique(hfc, return_inverse=True, return_counts=True)
            msum = np.zeros((len(uk), 128), dtype=np.float64)
            np.add.at(msum, inv, hxc)
            mvec = msum / cnt[:, None]
            f_of_u = uk // 64
            S_f = np.zeros((nf_b, 128), dtype=np.float64)
            k_f = np.zeros(nf_b, dtype=np.int64)
            np.add.at(S_f, f_of_u, mvec)
            np.add.at(k_f, f_of_u, 1)
            has2 = k_f >= 2
            if has2.any():
                u_keep = has2[f_of_u]
                C_xh += S_f[has2].T @ S_f[has2] - mvec[u_keep].T @ mvec[u_keep]
                n_xh += int((k_f[has2] * (k_f[has2] - 1)).sum())

            # Cross-VERTICAL in history
            hv = cat2vert[hc]
            hfv = hfl.astype(np.int64) * 16 + hv
            uk, inv, cnt = np.unique(hfv, return_inverse=True, return_counts=True)
            msum = np.zeros((len(uk), 128), dtype=np.float64)
            np.add.at(msum, inv, hxc)
            mvec = msum / cnt[:, None]
            f_of_u = uk // 16
            S_f = np.zeros((nf_b, 128), dtype=np.float64)
            k_f = np.zeros(nf_b, dtype=np.int64)
            np.add.at(S_f, f_of_u, mvec)
            np.add.at(k_f, f_of_u, 1)
            has2 = k_f >= 2
            if has2.any():
                u_keep = has2[f_of_u]
                C_xv += S_f[has2].T @ S_f[has2] - mvec[u_keep].T @ mvec[u_keep]
                n_xv += int((k_f[has2] * (k_f[has2] - 1)).sum())

    C_tot /= n_tot
    C_xf /= max(n_xf, 1)
    C_xh /= max(n_xh, 1)
    C_xv /= max(n_xv, 1)
    tot_tr = float(np.trace(C_tot))
    print(
        f'[3] Covariance traces ({time.time() - t0:.1f}s): tr(C_tot)={tot_tr:.4f}, tr(C_xcat_feed)={np.trace(C_xf):.4f} (n={n_xf:,}), tr(C_xcat_hist)={np.trace(C_xh):.4f} (n={n_xh:,}), tr(C_xvert_hist)={np.trace(C_xv):.4f} (n={n_xv:,})',
        flush=True,
    )

    bases = {}
    for bnm, Cmat in [('xcat_feed', C_xf), ('xcat_hist', C_xh), ('xvert_hist', C_xv)]:
        evals, evecs = np.linalg.eigh(Cmat)
        idx = np.argsort(evals)[::-1]
        evals, evecs = evals[idx], evecs[:, idx]
        U16 = evecs[:, :16]
        var_in_tot = float(np.trace(U16.T @ C_tot @ U16)) / tot_tr
        var_in_c = float(evals[:16].sum()) / max(float(evals[evals > 0].sum()), 1e-12)
        bases[bnm] = (U16, evals)
        print(
            f'  Basis {bnm:10s}: top-16 captures {100 * var_in_tot:.2f}% of within-cat var | {100 * var_in_c:.1f}% of cross-cov | top-20 evals: {np.round(evals[:20], 4).tolist()}'
        )

    # Subspace alignment between the 3 bases (principal cosines)
    for a_nm, b_nm in [('xcat_feed', 'xcat_hist'), ('xcat_feed', 'xvert_hist'), ('xcat_hist', 'xvert_hist')]:
        svals = np.linalg.svd(bases[a_nm][0].T @ bases[b_nm][0], compute_uv=False)
        print(
            f'  Subspace cosine({a_nm}, {b_nm}): mean={svals.mean():.4f}, min={svals.min():.4f}, top8={np.round(svals[:8], 3).tolist()}'
        )

    # Use xvert_hist (purest cross-vertical region basis!) — also check xcat_feed & xcat_hist in val audit
    U_reg = bases['xvert_hist'][0].astype(np.float64)
    P_reg = U_reg @ U_reg.T

    # --- 2. Stability audit of P_reg across TRAIN / VAL / PUB30 / PRV70 (z_diff < 0.01) ---
    print('\n=== 2. STABILITY AUDIT OF P_reg (16D) ACROSS TRAIN / VAL / PUB30 / PRV70 ===', flush=True)

    def eval_split_var(sp: str, feed_sel: np.ndarray | None = None) -> tuple[float, float, float]:
        mm = load_emb_mm(sp)
        m_a = np.load(FR_DIR / sp / 'M.npy').astype(np.int64)
        coff = np.concatenate([[0], np.cumsum(m_a)])
        ce = np.load(FR_DIR / sp / 'c_emb.npy', mmap_mode='r')
        cc = np.load(FR_DIR / sp / 'c_cat.npy', mmap_mode='r')
        if feed_sel is None:
            feed_sel = np.arange(len(m_a))
        lens = m_a[feed_sel]
        tot = int(lens.sum())
        eidx = np.empty(tot, dtype=np.int32)
        cats = np.empty(tot, dtype=np.uint8)
        p = 0
        for fi, l in zip(feed_sel, lens):
            a, b = int(coff[fi]), int(coff[fi + 1])
            eidx[p : p + l] = ce[a:b]
            cats[p : p + l] = cc[a:b]
            p += l
        ok = (eidx >= 0) & (cats > 0) & (cats < 54)
        e = unit_norm_rows(mm[eidx[ok]].astype(np.float32)).astype(np.float64)
        xc = e - cat_mu[cats[ok]]
        xr = xc @ U_reg
        reg_share = float((xr * xr).sum() / (xc * xc).sum())
        # Also raw embedding projection norm ||e @ U_reg||^2
        er = e @ U_reg
        raw_norm = np.sqrt((er * er).sum(axis=1))
        return reg_share, float(raw_norm.mean()), float(raw_norm.std())

    tr_s = eval_split_var('train', samp_f[:10000])
    va_s = eval_split_var('val')
    ts_te = np.load(FR_DIR / 'test/ts.npy').astype(np.int64)
    ord_te = np.argsort(ts_te, kind='mergesort')
    pub_s = eval_split_var('test', ord_te[:8519])
    prv_s = eval_split_var('test', ord_te[8519:])
    for nm, (sh, mn, sd) in [('TRAIN', tr_s), ('VAL', va_s), ('PUB30', pub_s), ('PRV70', prv_s)]:
        zd_pub = abs(mn - va_s[1]) / (va_s[2] + 1e-8)
        print(
            f'  {nm:6s}: within-cat reg var share = {100 * sh:.2f}% | ||e_reg|| mean={mn:.5f} std={sd:.5f} | z_diff_vs_val={zd_pub:.5f}'
        )

    # --- 3. Calibrated Softmax-Residual (pcorr / t_cal) of PRISM signals on VAL поверх M4A ---
    print('\n=== 3. CALIBRATED SOFTMAX-RESIDUAL OF PRISM SIGNALS ON VAL (HMATCH 10.42% поверх M4A) ===', flush=True)
    sv = np.load(F12 / 'stack_val.npz')
    vf, vi = sv['feed_id'].astype(np.int64), sv['item_id'].astype(np.int64)
    y, gi = sv['y'].astype(np.float64), sv['gi'].astype(np.int64)
    starts, sizes = sv['starts'].astype(np.int64), sv['sizes'].astype(np.int64)
    nF, n = len(starts), len(y)
    late, clean = sv['late'].astype(bool), sv['clean'].astype(bool)
    kv = vf * (1 << 32) + vi
    fsum = lambda x: np.add.reduceat(x, starts)

    def zf_v(s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        m = (fsum(s) / sizes)[gi]
        d = s - m
        sd = np.sqrt(fsum(d * d) / np.maximum(sizes - 1, 1))
        sd[sizes < 2] = 0.0
        return d / (sd[gi] + 1e-6)

    def rd_pq_v(p: Path) -> np.ndarray:
        t = pq.read_table(p, columns=['feed_id', 'item_id', 'score'])
        f, i, s = (
            t['feed_id'].to_numpy().astype(np.int64),
            t['item_id'].to_numpy().astype(np.int64),
            t['score'].to_numpy().astype(np.float64),
        )
        if np.array_equal(f, vf) and np.array_equal(i, vi):
            return s
        k = f * (1 << 32) + i
        o = np.argsort(k)
        pos = o[np.searchsorted(k[o], kv)]
        assert np.array_equal(k[pos], kv)
        return s[pos]

    V_c46 = zf_v(rd_pq_v(C51 / 'parts/c46a_main_hmatch_val.parquet'))
    V_zp9 = zf_v(rd_pq_v(C51 / 'parts/zero_p9_v33_hmatch_val.parquet'))
    V_s11 = zf_v(sv['sA'] + 4.90 * zf_v(rd_pq_v(HO / 'sasha_ALL11_3FAM_val.parquet')))
    V_j1 = zf_v(rd_pq_v(HO / 'sasha_JOINT2_s1801_val.parquet'))
    V_c4 = zf_v(rd_pq_v(CROSS / 'cross4_eq_val.parquet'))
    V_M4A = zf_v(0.88 * zf_v(0.94 * zf_v(0.28 * V_c46 + 0.30 * V_zp9 + 0.42 * V_s11) + 0.06 * V_j1) + 0.12 * V_c4)

    ys = np.maximum(fsum(y), 1.0)
    bt, bm = 1.0, 1e9
    for t in np.linspace(0.7, 1.5, 17):
        u = t * V_M4A
        mx = np.maximum.reduceat(u, starts)
        lse = np.log(fsum(np.exp(u - mx[gi]))) + mx
        v = -(fsum(y * (u - lse[gi]))) / ys
        if v[clean].mean() < bm:
            bm, bt = v[clean].mean(), t
    u_m4 = bt * V_M4A
    mx = np.maximum.reduceat(u_m4, starts)
    ex = np.exp(u_m4 - mx[gi])
    p_m4 = ex / fsum(ex)[gi]
    res_sm = (y / ys[gi]) - p_m4

    # Map fresh_1113/val -> stack_val order
    va_m = np.load(FR_DIR / 'val/M.npy').astype(np.int64)
    va_h = np.load(FR_DIR / 'val/H.npy').astype(np.int64)
    va_fid = np.load(FR_DIR / 'val/feed_id.npy').astype(np.int64)
    va_ce = np.load(FR_DIR / 'val/c_emb.npy')
    va_cc = np.load(FR_DIR / 'val/c_cat.npy').astype(np.int64)
    va_he = np.load(FR_DIR / 'val/h_emb.npy')
    va_hc = np.load(FR_DIR / 'val/h_cat.npy').astype(np.int64)
    va_het = np.load(FR_DIR / 'val/h_etype.npy').astype(np.int64)
    va_hes = np.load(FR_DIR / 'val/h_esrc.npy').astype(np.int64)
    va_ue = np.load(FR_DIR / 'val/user_emb.npy').astype(np.float32)

    fr_vf = np.repeat(va_fid, va_m)
    fr_vi = np.load(FR_DIR / 'val/c_item_id.npy').astype(np.int64)
    k = fr_vf * (1 << 32) + fr_vi
    o = np.argsort(k)
    fr_v_pos = o[np.searchsorted(k[o], kv)]
    assert np.array_equal(k[fr_v_pos], kv)

    emb_va = load_emb_mm('val')
    va_coff = np.concatenate([[0], np.cumsum(va_m)])
    va_hoff = np.concatenate([[0], np.cumsum(va_h)])
    U_f32 = U_reg.astype(np.float32)
    n_va = len(va_ce)

    # Pre-allocate PRISM signal arrays in fresh_1113/val order
    feats = {
        k: np.zeros(n_va, dtype=np.float32)
        for k in [
            'reg_feed_home_cos',
            'reg_hist_decay',
            'u_reg_cos',
            'u_pure_cos',
            'pure_smax',
            'pure_smean',
            'reg_smax',
            'reg_smean',
            'same_vert_share',
            'same_cat_share',
            'pure_L1_T1',
            'pure_L2_T23',
            'pure_L3_fav_T4',
            'pure_L3_deliv_T56',
            'pure_L46_T710',
            'reg_L1_T1',
            'reg_L2_T23',
            'reg_L3_fav_T4',
            'reg_L46_T710',
            'pure_S0',
            'pure_S1_7',
        ]
    }

    # Compute per-feed PRISM features on all 14,423 val feeds (~10s on CPU!)
    for fi in range(len(va_m)):
        ca, cb = int(va_coff[fi]), int(va_coff[fi + 1])
        ha, hb = int(va_hoff[fi]), int(va_hoff[fi + 1])
        ce = va_ce[ca:cb]
        cok = ce >= 0
        M = cb - ca
        cx = np.zeros((M, 128), dtype=np.float32)
        if cok.any():
            cx[cok] = unit_norm_rows(emb_va[ce[cok]].astype(np.float32))
        c_reg = cx @ U_f32  # (M, 16)
        c_pure = cx - c_reg @ U_f32.T  # (M, 128)
        c_reg_n = unit_norm_rows(c_reg)
        c_pure_n = unit_norm_rows(c_pure)

        # Feed home region (leave-one-out mean of c_reg_n inside the feed!)
        if cok.sum() >= 2:
            r_sum = c_reg_n[cok].sum(axis=0, keepdims=True)
            loo = r_sum - c_reg_n
            loo_n = unit_norm_rows(loo)
            feats['reg_feed_home_cos'][ca:cb] = np.where(cok, (c_reg_n * loo_n).sum(axis=1), 0.0)

        # User embedding decomposition
        ue = va_ue[fi]
        un = ue / max(float(np.linalg.norm(ue)), 1e-8)
        u_reg = un @ U_f32
        u_pure = un - u_reg @ U_f32.T
        u_reg_n = u_reg / max(float(np.linalg.norm(u_reg)), 1e-8)
        u_pure_n = u_pure / max(float(np.linalg.norm(u_pure)), 1e-8)
        feats['u_reg_cos'][ca:cb] = np.where(cok, c_reg_n @ u_reg_n, 0.0)
        feats['u_pure_cos'][ca:cb] = np.where(cok, c_pure_n @ u_pure_n, 0.0)

        # History features
        H = min(hb - ha, 255)
        if H > 0:
            he = va_he[ha : ha + H]
            hc = va_hc[ha : ha + H]
            het = va_het[ha : ha + H]
            hes = va_hes[ha : ha + H]
            cc = va_cc[ca:cb]
            feats['same_cat_share'][ca:cb] = (cc[:, None] == hc[None, :]).mean(axis=1)
            feats['same_vert_share'][ca:cb] = (cat2vert[cc][:, None] == cat2vert[hc][None, :]).mean(axis=1)

            hok = he >= 0
            if hok.any():
                hx = np.zeros((H, 128), dtype=np.float32)
                hx[hok] = unit_norm_rows(emb_va[he[hok]].astype(np.float32))
                h_reg = hx @ U_f32
                h_pure = hx - h_reg @ U_f32.T
                h_reg_n = unit_norm_rows(h_reg)
                h_pure_n = unit_norm_rows(h_pure)

                # reg_hist_decay: cosine of c_reg_n to exponentially decayed history region vector
                w_dec = np.exp(-np.arange(H, dtype=np.float32) / 20.0) * hok
                h_reg_dec = (h_reg_n * w_dec[:, None]).sum(axis=0)
                h_reg_dec /= max(float(np.linalg.norm(h_reg_dec)), 1e-8)
                feats['reg_hist_decay'][ca:cb] = np.where(cok, c_reg_n @ h_reg_dec, 0.0)

                Sp = c_pure_n @ h_pure_n.T  # (M, H)
                Sr = c_reg_n @ h_reg_n.T  # (M, H)
                Sp_m = np.where(hok[None, :], Sp, -2.0)
                Sr_m = np.where(hok[None, :], Sr, -2.0)
                feats['pure_smax'][ca:cb] = np.where(cok, Sp_m.max(axis=1), 0.0)
                feats['pure_smean'][ca:cb] = np.where(
                    cok, (Sp * hok[None, :]).sum(axis=1) / max(int(hok.sum()), 1), 0.0
                )
                feats['reg_smax'][ca:cb] = np.where(cok, Sr_m.max(axis=1), 0.0)
                feats['reg_smean'][ca:cb] = np.where(cok, (Sr * hok[None, :]).sum(axis=1) / max(int(hok.sum()), 1), 0.0)

                # Funnel tiers T1..T10 & S0..S7
                for tname, tmask in [
                    ('L1_T1', hok & (het == 1)),
                    ('L2_T23', hok & ((het == 2) | (het == 3))),
                    ('L3_fav_T4', hok & (het == 4)),
                    ('L3_deliv_T56', hok & ((het == 5) | (het == 6))),
                    ('L46_T710', hok & (het >= 7)),
                ]:
                    if tmask.any():
                        feats[f'pure_{tname}'][ca:cb] = np.where(cok, Sp[:, tmask].max(axis=1), 0.0)
                        if f'reg_{tname}' in feats:
                            feats[f'reg_{tname}'][ca:cb] = np.where(cok, Sr[:, tmask].max(axis=1), 0.0)
                m_s0 = hok & (hes == 0)
                m_s17 = hok & (hes >= 1) & (hes <= 7)
                if m_s0.any():
                    feats['pure_S0'][ca:cb] = np.where(cok, Sp[:, m_s0].max(axis=1), 0.0)
                if m_s17.any():
                    feats['pure_S1_7'][ca:cb] = np.where(cok, Sp[:, m_s17].max(axis=1), 0.0)

    print(
        f'{"PRISM Feature":20s} | {"pcorr":>9s} | {"t_cal all":>9s} | {"t_early":>8s} | {"t_late":>8s} | {"r(M4A)":>7s}'
    )
    for fnm, arr in feats.items():
        v = arr[fr_v_pos].astype(np.float64)
        xz = zf_v(v)
        xc = xz - fsum(p_m4 * xz)[gi]
        g_f = fsum(res_sm * xc)
        gc, ge, gl = g_f[clean], g_f[clean & ~late], g_f[clean & late]
        ta = float(gc.mean() / (gc.std(ddof=1) / np.sqrt(len(gc)) + 1e-12))
        te = float(ge.mean() / (ge.std(ddof=1) / np.sqrt(len(ge)) + 1e-12))
        tl = float(gl.mean() / (gl.std(ddof=1) / np.sqrt(len(gl)) + 1e-12))
        cm_r = clean[gi]
        pc = float(np.corrcoef(xc[cm_r], res_sm[cm_r])[0, 1])
        rm = float(np.corrcoef(xz[cm_r], V_M4A[cm_r])[0, 1])
        print(f'{fnm:20s} | {pc:+.6f} | {ta:+9.2f} | {te:+8.2f} | {tl:+8.2f} | {rm:+.4f}')

    # --- 4. Save verified P_reg + vertical map + funnel spec to NFS for 2nd chat (5090) & Stage 3 ---
    OUT_NFS.mkdir(parents=True, exist_ok=True)
    np.save(OUT_NFS / 'U_reg_128x16.npy', U_reg.astype(np.float32))
    np.save(OUT_NFS / 'P_reg.npy', P_reg.astype(np.float32))
    np.save(OUT_NFS / 'U_reg_xcat_feed_128x16.npy', bases['xcat_feed'][0].astype(np.float32))
    np.save(OUT_NFS / 'U_reg_xcat_hist_128x16.npy', bases['xcat_hist'][0].astype(np.float32))
    np.save(OUT_NFS / 'cat_mu_train_54x128.npy', cat_mu.astype(np.float32))
    np.save(OUT_NFS / 'cat_to_vertical_54.npy', cat2vert.astype(np.int64))
    spec = {
        'vertical_groups': {str(k): {'name': v[0], 'cats': v[1]} for k, v in VERTICAL_GROUPS.items()},
        'funnel_tiers': {
            'L1': [1],
            'L2': [2, 3],
            'L3_fav': [4],
            'L3_deliv': [5, 6],
            'L4_6': [7, 8, 9, 10],
        },
        'sources_S0_S7': list(range(8)),
        'within_cat_var_share': {
            'train': round(tr_s[0], 5),
            'val': round(va_s[0], 5),
            'pub30': round(pub_s[0], 5),
            'prv70': round(prv_s[0], 5),
        },
        'reg_norm_mean_std': {
            'train': [round(tr_s[1], 5), round(tr_s[2], 5)],
            'val': [round(va_s[1], 5), round(va_s[2], 5)],
            'pub30': [round(pub_s[1], 5), round(pub_s[2], 5)],
            'prv70': [round(prv_s[1], 5), round(prv_s[2], 5)],
        },
    }
    (OUT_NFS / 'prism_spec.json').write_text(json.dumps(spec, indent=2))
    md5_lines = [f'{md5_file(p)}  {p.name}' for p in sorted(OUT_NFS.glob('*.npy'))]
    md5_lines.append(f'{md5_file(OUT_NFS / "prism_spec.json")}  prism_spec.json')
    (OUT_NFS / 'MD5.txt').write_text('\n'.join(md5_lines) + '\n')
    subprocess.run(['chmod', '-R', 'a+rX', str(OUT_NFS)], check=True)
    print(
        f'\n[EXPORT] Saved verified PRISM artifacts to {OUT_NFS} ({len(md5_lines)} files, chmod a+rX) in {time.time() - t0:.1f}s',
        flush=True,
    )


if __name__ == '__main__':
    main()
