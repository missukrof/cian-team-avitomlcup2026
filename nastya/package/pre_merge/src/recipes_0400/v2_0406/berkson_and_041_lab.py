from __future__ import annotations

import os
import glob
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

DATA = Path(os.environ.get('AVITO_RAW', 'data/competition'))
STORE = Path(os.environ.get('TMP_ROOT', 'tmp')) / 'avito_v2/store'
DIAG_PARQ = Path(os.environ.get('TMP_ROOT', 'tmp')) / 'avito_v2/final4_val_diag.parquet'
KIT = Path(os.environ.get('WORK_ROOT', '.')) / 'v2_work/kits/v2_kit'
sys.path.insert(0, str(KIT))

from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import ndcg_pessimistic_per_feed, zfeed
from recipes_0400.r6_ensemble_submit.judge_0400 import make_six_user_halves


_EMB_CACHE: dict[str, np.ndarray] = {}


def load_emb_memmap(split: str):
    if split not in _EMB_CACHE:
        p = DATA / split / 'item_embeddings' / 'data.memmap'
        n = p.stat().st_size // 128
        print(f'  loading {split} embeddings ({p.stat().st_size // (1024 * 1024)} MB) into RAM...', flush=True)
        _EMB_CACHE[split] = np.fromfile(p, dtype=np.int8).reshape(n, 128)
    return _EMB_CACHE[split]


def group_z(code: np.ndarray, x: np.ndarray, nf: int) -> np.ndarray:
    x = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    cnt = np.bincount(code, minlength=nf).astype(np.float64)
    s1 = np.bincount(code, weights=x, minlength=nf)
    mean = s1 / np.maximum(cnt, 1.0)
    diff = x - mean[code]
    s2 = np.bincount(code, weights=diff * diff, minlength=nf)
    std = np.sqrt(np.maximum(s2 / np.maximum(cnt, 1.0), 1e-12))
    z = diff / std[code]
    return np.clip(z, -6.0, 6.0).astype(np.float32)


def group_pct_rank(code: np.ndarray, x: np.ndarray, nf: int) -> np.ndarray:
    order = np.lexsort((x, code))
    cnt = np.bincount(code, minlength=nf)
    starts = np.zeros(nf, dtype=np.int64)
    starts[1:] = np.cumsum(cnt[:-1])
    pos = np.empty(len(code), dtype=np.float32)
    pos[order] = np.arange(len(code), dtype=np.float32) - np.repeat(starts, cnt)
    denom = np.maximum(cnt[code] - 1, 1).astype(np.float32)
    return pos / denom


def per_feed_auc(code: np.ndarray, y: np.ndarray, s: np.ndarray, feed_mask: np.ndarray) -> float:
    nf = len(feed_mask)
    cnt = np.bincount(code, minlength=nf)
    pos_cnt = np.bincount(code, weights=(y > 0.5), minlength=nf)
    starts = np.zeros(nf + 1, dtype=np.int64)
    starts[1:] = np.cumsum(cnt)
    aucs = []
    for fi in np.flatnonzero(feed_mask & (pos_cnt > 0) & (pos_cnt < cnt)):
        a, b = starts[fi], starts[fi + 1]
        yy = y[a:b]
        ss = s[a:b]
        if np.std(ss) < 1e-12:
            aucs.append(0.5)
        else:
            aucs.append(roc_auc_score(yy, ss))
    return float(np.mean(aucs)) if aucs else float('nan')


def extract_store_features(tag: str, split: str, max_feeds: int | None = None, seed: int = 42):
    """Extract clean candidate features + ColBERT/emb geometry from store shard(s)."""
    st = STORE / tag
    with np.load(st / 'feeds.npz') as f:
        fid = f['feed_id'].astype(np.int64)
        uid = f['user_id'].astype(np.int64)
        ts = f['ts'].astype(np.int64)
        coff = f['c_off'].astype(np.int64)
        hoff = f['h_off'].astype(np.int64)
        uemb = f['uemb'].astype(np.float32)
    with np.load(st / 'cand.npz') as c:
        item = c['item'].astype(np.int64)
        cat = c['cat'].astype(np.int32)
        eidx = c['eidx'].astype(np.int64)
        ff = c['f'].astype(np.float32)
        f1, f2, f3, f4, f5 = ff[:, 0], ff[:, 1], ff[:, 2], ff[:, 3], ff[:, 4]
        pos = c['pos'].astype(np.int32) if 'pos' in c else np.full(len(item), -1, dtype=np.int32)
        tgt = c['tgt'].astype(np.float32) if 'tgt' in c else np.zeros(len(item), dtype=np.float32)
    with np.load(st / 'hist.npz') as h:
        h_cat = h['cat'].astype(np.int32)
        h_eidx = h['eidx'].astype(np.int64)
        h_et = h['typ'].astype(np.int16)
        h_src = h['src'].astype(np.int16)

    cp = np.load(st / 'crosspop.npy', mmap_mode='r')
    cp_k4 = np.load(st / 'crosspop_k4.npy', mmap_mode='r') if (st / 'crosspop_k4.npy').exists() else cp
    cp_k7 = np.load(st / 'crosspop_k7.npy', mmap_mode='r') if (st / 'crosspop_k7.npy').exists() else cp
    dom = np.load(st / 'dom_e11.npy') if (st / 'dom_e11.npy').exists() else np.ones(len(fid), dtype=np.float32)

    nf_all = len(fid)
    if max_feeds is not None and nf_all > max_feeds:
        rng = np.random.default_rng(seed)
        sel = np.sort(rng.choice(nf_all, size=max_feeds, replace=False))
    else:
        sel = np.arange(nf_all, dtype=np.int64)

    M_all = np.diff(coff)
    H_all = np.diff(hoff)
    M = M_all[sel]
    H = H_all[sel]
    nf = len(sel)
    total_c = int(M.sum())

    c_idx = np.empty(total_c, dtype=np.int64)
    cur = 0
    for fi in sel:
        a, b = coff[fi], coff[fi + 1]
        n = b - a
        c_idx[cur : cur + n] = np.arange(a, b)
        cur += n

    code = np.repeat(np.arange(nf, dtype=np.int64), M)
    s_item = item[c_idx]
    s_cat = cat[c_idx]
    s_eidx = eidx[c_idx]
    s_f1, s_f2, s_f3, s_f4, s_f5 = f1[c_idx], f2[c_idx], f3[c_idx], f4[c_idx], f5[c_idx]
    s_pos = pos[c_idx]
    s_tgt = tgt[c_idx]
    s_cp = np.asarray(cp[c_idx], dtype=np.float32)
    s_cp_k4 = np.asarray(cp_k4[c_idx], dtype=np.float32)
    s_cp_k7 = np.asarray(cp_k7[c_idx], dtype=np.float32)
    s_dom = dom[sel]
    s_uemb = uemb[sel]
    s_fid = fid[sel]
    s_uid = uid[sel]
    s_ts = ts[sel]

    emb_mm = load_emb_memmap(split)
    has_emb = (s_eidx >= 0) & (s_eidx < len(emb_mm))
    c_emb = np.zeros((total_c, 128), dtype=np.float32)
    valid_rows = np.flatnonzero(has_emb)
    c_emb[valid_rows] = emb_mm[s_eidx[valid_rows]].astype(np.float32)
    c_norm = np.linalg.norm(c_emb, axis=1, keepdims=True)
    c_emb_n = c_emb / np.maximum(c_norm, 1e-8)

    u_norm = np.linalg.norm(s_uemb, axis=1, keepdims=True)
    u_emb_n = s_uemb / np.maximum(u_norm, 1e-8)
    cos_uemb = (c_emb_n * u_emb_n[code]).sum(axis=1).astype(np.float32)
    cos_uemb[~has_emb] = 0.0

    cat_in_hist = np.zeros(total_c, dtype=np.float32)
    cat_hist_cnt = np.zeros(total_c, dtype=np.float32)
    cat_hist_rec = np.full(total_c, 300.0, dtype=np.float32)
    h_max_cos = np.zeros(total_c, dtype=np.float32)
    h_mean5_cos = np.zeros(total_c, dtype=np.float32)
    h_samecat_max_cos = np.zeros(total_c, dtype=np.float32)
    h_hi_intent_max_cos = np.zeros(total_c, dtype=np.float32)
    h_recent10_max_cos = np.zeros(total_c, dtype=np.float32)
    uemb_perp_cos = np.zeros(total_c, dtype=np.float32)

    cur = 0
    for j, fi in enumerate(sel):
        m = int(M[j])
        ha, hb = int(hoff[fi]), int(hoff[fi + 1])
        ca, cb = cur, cur + m
        cur = cb
        if hb <= ha:
            continue
        hc = h_cat[ha:hb]
        he = h_eidx[ha:hb]
        het = h_et[ha:hb]
        hlen = hb - ha

        cc = s_cat[ca:cb]

        eq_mat = cc[:, None] == hc[None, :]
        c_cnt = eq_mat.sum(axis=1)
        has_c = c_cnt > 0
        cat_in_hist[ca:cb] = has_c.astype(np.float32)
        cat_hist_cnt[ca:cb] = c_cnt.astype(np.float32)
        if has_c.any():
            last_idx = hlen - 1 - np.argmax(eq_mat[has_c, ::-1], axis=1)
            cat_hist_rec[ca:cb][has_c] = (hlen - 1 - last_idx).astype(np.float32)

        hv = (he >= 0) & (he < len(emb_mm))
        if not hv.any():
            continue
        hv_idx = np.flatnonzero(hv)
        if len(hv_idx) > 64:
            hv_idx = hv_idx[-64:]
        he_mat = emb_mm[he[hv_idx]].astype(np.float32)
        he_n = he_mat / np.maximum(np.linalg.norm(he_mat, axis=1, keepdims=True), 1e-8)

        ce_slice = c_emb_n[ca:cb]
        sim = ce_slice @ he_n.T
        h_max_cos[ca:cb] = sim.max(axis=1)
        k5 = min(5, sim.shape[1])
        h_mean5_cos[ca:cb] = np.partition(sim, -k5, axis=1)[:, -k5:].mean(axis=1)
        h_recent10_max_cos[ca:cb] = sim[:, -10:].max(axis=1)

        hi_mask = het[hv_idx] >= 2
        if hi_mask.any():
            h_hi_intent_max_cos[ca:cb] = sim[:, hi_mask].max(axis=1)

        hc_sub = hc[hv_idx]
        sc_eq = cc[:, None] == hc_sub[None, :]
        sc_any = sc_eq.any(axis=1)
        if sc_any.any():
            sim_masked = np.where(sc_eq[sc_any], sim[sc_any], -2.0)
            h_samecat_max_cos[ca:cb][sc_any] = sim_masked.max(axis=1)

        u_v = u_emb_n[j]
        G = he_n @ he_n.T
        G[np.diag_indices_from(G)] += 0.1
        try:
            a = np.linalg.solve(G, he_n @ u_v)
            u_perp = u_v - he_n.T @ a
            un = np.linalg.norm(u_perp)
            if un > 1e-6:
                u_perp /= un
                uemb_perp_cos[ca:cb] = ce_slice @ u_perp
        except np.linalg.LinAlgError:
            pass

    return {
        'fid': s_fid,
        'uid': s_uid,
        'ts': s_ts,
        'M': M,
        'H': H,
        'dom': s_dom,
        'code': code,
        'item': s_item,
        'cat': s_cat,
        'has_emb': has_emb.astype(np.float32),
        'f1': s_f1,
        'f2': s_f2,
        'f3': s_f3,
        'f4': s_f4,
        'f5': s_f5,
        'pos': s_pos,
        'tgt': s_tgt,
        'cp': s_cp,
        'cp_k4': s_cp_k4,
        'cp_k7': s_cp_k7,
        'cos_uemb': cos_uemb,
        'cat_in_hist': cat_in_hist,
        'cat_hist_cnt': np.log1p(cat_hist_cnt),
        'cat_hist_rec': np.log1p(np.clip(cat_hist_rec, 0.0, 1e6)),
        'h_max_cos': h_max_cos,
        'h_mean5_cos': h_mean5_cos,
        'h_samecat_max_cos': h_samecat_max_cos,
        'h_hi_intent_max_cos': h_hi_intent_max_cos,
        'h_recent10_max_cos': h_recent10_max_cos,
        'uemb_perp_cos': uemb_perp_cos,
    }


def make_candidate_matrix(d: dict, cp_key: str = 'cp'):
    nf = len(d['fid'])
    code = d['code']
    cp = d[cp_key]

    if cp.ndim == 2:
        cp0 = cp[:, 0]
        cp1 = cp[:, 1] if cp.shape[1] > 1 else np.zeros_like(cp0)
        cp2 = cp[:, 2] if cp.shape[1] > 2 else np.zeros_like(cp0)
        is_cold = (np.abs(cp0) < 1e-9).astype(np.float32)
    else:
        cp0 = cp
        cp1 = np.zeros_like(cp0)
        cp2 = np.zeros_like(cp0)
        is_cold = (np.abs(cp0) < 1e-9).astype(np.float32)

    raw_feats = {
        'f1': d['f1'],
        'f2': d['f2'],
        'f3': d['f3'],
        'f4': d['f4'],
        'f5': d['f5'],
        'f5_pos': np.maximum(d['f5'], 0.0),
        'f5_neg': np.minimum(d['f5'], 0.0),
        'cp0': cp0,
        'cp1': cp1,
        'cp2': cp2,
        'is_cold': is_cold,
        'has_emb': d['has_emb'],
        'cos_uemb': d['cos_uemb'],
        'cat_in_hist': d['cat_in_hist'],
        'cat_hist_cnt': d['cat_hist_cnt'],
        'cat_hist_rec': d['cat_hist_rec'],
        'h_max_cos': d['h_max_cos'],
        'h_mean5_cos': d['h_mean5_cos'],
        'h_samecat_max_cos': d['h_samecat_max_cos'],
        'h_hi_intent_max_cos': d['h_hi_intent_max_cos'],
        'h_recent10_max_cos': d['h_recent10_max_cos'],
        'uemb_perp_cos': d['uemb_perp_cos'],
    }

    z_keys = [
        'f1',
        'f2',
        'f3',
        'f4',
        'f5',
        'cp0',
        'cos_uemb',
        'h_max_cos',
        'h_samecat_max_cos',
        'h_recent10_max_cos',
        'uemb_perp_cos',
    ]
    out = dict(raw_feats)
    for k in z_keys:
        out[f'z_{k}'] = group_z(code, raw_feats[k], nf)
        out[f'r_{k}'] = group_pct_rank(code, raw_feats[k], nf)

    fc_key = code * 100000 + (d['cat'].astype(np.int64) % 100000)
    _, fc_inv = np.unique(fc_key, return_inverse=True)
    n_fc = int(fc_inv.max()) + 1
    fc_cnt = np.bincount(fc_inv, minlength=n_fc)
    out['cat_pool_cnt'] = np.log1p(fc_cnt[fc_inv]).astype(np.float32)
    out['cat_pool_share'] = (fc_cnt[fc_inv] / np.maximum(d['M'][code], 1)).astype(np.float32)
    for k in ['f1', 'f2', 'f3', 'f4', 'f5', 'cp0', 'cos_uemb', 'h_max_cos', 'uemb_perp_cos']:
        out[f'zcat_{k}'] = group_z(fc_inv, raw_feats[k], n_fc)
    return out


def main():
    t0 = time.time()
    print('=== LOADING TRAIN (sample 20k feeds from 4 shards), VAL (all), TEST (sample 12k) ===', flush=True)
    tr_parts = [
        extract_store_features(t, 'train', max_feeds=5000, seed=42 + i)
        for i, t in enumerate(['train_0_32', 'train_128_160', 'train_256_288', 'train_448_480'])
    ]

    tr = {}
    off_f = 0
    for k in tr_parts[0].keys():
        if k == 'code':
            cs = []
            for p in tr_parts:
                cs.append(p['code'] + off_f)
                off_f += len(p['fid'])
            tr[k] = np.concatenate(cs)
        else:
            tr[k] = np.concatenate([p[k] for p in tr_parts], axis=0)

    va = extract_store_features('val', 'val', max_feeds=None)
    te = extract_store_features('test', 'test', max_feeds=12000, seed=99)
    print(
        f'Loaded in {time.time() - t0:.1f}s: train={len(tr["fid"])} feeds ({len(tr["item"])} rows), val={len(va["fid"])} feeds ({len(va["item"])} rows), test={len(te["fid"])} feeds ({len(te["item"])} rows)',
        flush=True,
    )

    print('\n================ E1: BERKSON COLLIDER BIAS PROOF ================')
    tr_prod = tr['dom'] < 0.1
    tr_vlike = tr['dom'] > 0.5
    va_sc = scored_feed_mask(va['fid'], va['uid'], va['ts'])
    te_ts_q = np.quantile(te['ts'], 0.30)
    for name, arr in [
        ('train_ALL', tr['M']),
        ('train_prod(dom<0.1)', tr['M'][tr_prod]),
        ('train_vlike(dom>0.5)', tr['M'][tr_vlike]),
        ('val_scored', va['M'][va_sc]),
        ('test_early(pub~30%)', te['M'][te['ts'] <= te_ts_q]),
        ('test_late(priv~70%)', te['M'][te['ts'] > te_ts_q]),
    ]:
        qs = np.quantile(arr, [0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
        gt78 = float((arr > 78).mean())
        print(
            f'  M [{name:22s}] n={len(arr):6d} mean={arr.mean():6.1f} q=[{qs[0]:.0f},{qs[1]:.0f},{qs[2]:.0f},{qs[3]:.0f},{qs[4]:.0f},{qs[5]:.0f}] share(M>78)={gt78:.3f}'
        )

    tr_X = make_candidate_matrix(tr, 'cp')
    va_X = make_candidate_matrix(va, 'cp_k4')
    va_X7 = make_candidate_matrix(va, 'cp_k7')
    te_X = make_candidate_matrix(te, 'cp')

    print(
        '\n-- E1b: Within-feed z-score correlation shift (Berkson signature: corr(A,B) MORE NEGATIVE in train_prod than val/test!) --'
    )
    tr_prod_row = tr_prod[tr['code']]
    va_sc_row = va_sc[va['code']]
    va_deep_row = va_sc_row & (va['M'] > 78)[va['code']]
    pairs = [
        ('z_cos_uemb', 'z_f1'),
        ('z_cos_uemb', 'z_f2'),
        ('z_cos_uemb', 'z_f3'),
        ('z_cos_uemb', 'z_f5'),
        ('z_cos_uemb', 'z_cp0'),
        ('z_h_max_cos', 'z_f1'),
        ('z_h_max_cos', 'z_f3'),
        ('z_h_max_cos', 'z_cp0'),
        ('z_f1', 'z_f3'),
        ('z_f1', 'z_f4'),
        ('z_f3', 'z_f4'),
        ('z_f4', 'z_f5'),
        ('cat_in_hist', 'z_f1'),
        ('cat_in_hist', 'z_cp0'),
        ('cat_in_hist', 'z_cos_uemb'),
    ]
    for a, b in pairs:
        c_tr = np.corrcoef(tr_X[a][tr_prod_row], tr_X[b][tr_prod_row])[0, 1]
        c_va = np.corrcoef(va_X[a][va_sc_row], va_X[b][va_sc_row])[0, 1]
        c_vd = np.corrcoef(va_X[a][va_deep_row], va_X[b][va_deep_row])[0, 1]
        c_te = np.corrcoef(te_X[a], te_X[b])[0, 1]
        print(
            f'  corr({a:13s},{b:10s}): train_prod={c_tr:+.4f} | val={c_va:+.4f} | val(M>78)={c_vd:+.4f} | test={c_te:+.4f} | shift(val-tr)={c_va - c_tr:+.4f}'
        )

    print(
        '\n-- E1c: Multivariate Logistic Regression CTR Slopes (train_prod vs train_vlike vs val_M<=78 vs val_M>78) --'
    )
    slope_cols = [
        'z_f1',
        'z_f2',
        'z_f3',
        'z_f4',
        'z_f5',
        'z_cp0',
        'z_cos_uemb',
        'z_h_max_cos',
        'z_h_samecat_max_cos',
        'z_uemb_perp_cos',
        'cat_in_hist',
        'is_cold',
    ]

    def fit_slopes(Xdict, y, mask):
        Xm = np.column_stack([Xdict[c][mask] for c in slope_cols])
        ym = (y[mask] > 0.5).astype(int)

        if len(ym) > 400000:
            rng = np.random.default_rng(0)
            idx = rng.choice(len(ym), size=400000, replace=False)
            Xm, ym = Xm[idx], ym[idx]
        lr = LogisticRegression(C=10.0, max_iter=300)
        lr.fit(Xm, ym)
        return lr.coef_[0]

    b_tr_prod = fit_slopes(tr_X, tr['tgt'], tr_prod_row)
    b_tr_vlike = fit_slopes(tr_X, tr['tgt'], tr_vlike[tr['code']])
    b_va_sh = fit_slopes(va_X, va['tgt'], va_sc_row & (va['M'] <= 78)[va['code']])
    b_va_dp = fit_slopes(va_X, va['tgt'], va_deep_row)
    print(
        f'  {"Feature":20s} | {"tr_prod":>8s} | {"tr_vlike":>8s} | {"val<=78":>8s} | {"val>78":>8s} | {"val>78 - tr_prod":>16s}'
    )
    for i, c in enumerate(slope_cols):
        print(
            f'  {c:20s} | {b_tr_prod[i]:+8.4f} | {b_tr_vlike[i]:+8.4f} | {b_va_sh[i]:+8.4f} | {b_va_dp[i]:+8.4f} | {b_va_dp[i] - b_tr_prod[i]:+16.4f}'
        )

    print('\n-- E1d: Train CTR(pos) Exposure Curve & Production Ranker Correlation --')
    for label, rmask in [('train_prod(dom<0.1)', tr_prod_row), ('train_vlike(dom>0.5)', tr_vlike[tr['code']])]:
        p = tr['pos'][rmask]
        y = tr['tgt'][rmask]
        bins = [(0, 3), (3, 10), (10, 25), (25, 50), (50, 78), (78, 150), (150, 400)]
        parts = []
        for lo, hi in bins:
            m = (p >= lo) & (p < hi)
            if m.sum() > 100:
                parts.append(f'[{lo}-{hi}):{y[m].mean() * 100:.2f}%(n={m.sum() // 1000}k)')
        print(f'  {label:22s}: ' + ' | '.join(parts))

    p_z = group_z(tr['code'], tr['pos'].astype(np.float32), len(tr['fid']))
    print('  corr(pos_z, feat) in train_prod (negative = production ranker puts HIGHER):')
    for c in ['z_f1', 'z_f2', 'z_f3', 'z_f4', 'z_f5', 'z_cp0', 'z_cos_uemb', 'z_h_max_cos', 'cat_in_hist']:
        r = np.corrcoef(p_z[tr_prod_row], tr_X[c][tr_prod_row])[0, 1]
        print(f'    {c:14s}: {r:+.4f}', end='')
    print()

    print('\n================ E2: FINAL4 ERROR FORENSICS ON VAL ================')
    diag = pl.read_parquet(DIAG_PARQ)

    assert len(diag) == len(va['item']) and np.array_equal(diag['item_id'].to_numpy(), va['item']), 'Row mismatch!'
    f4_k4 = diag['final4_val_k4'].to_numpy().astype(np.float64)
    f4_k7 = diag['final4_val_k7'].to_numpy().astype(np.float64)
    r3_k4 = diag['r3_val_k4'].to_numpy().astype(np.float64)
    r3_k7 = diag['r3_val_k7'].to_numpy().astype(np.float64)

    nf_v = len(va['fid'])
    cnt_v = np.bincount(va['code'], minlength=nf_v)
    starts_v = np.zeros(nf_v + 1, dtype=np.int64)
    starts_v[1:] = np.cumsum(cnt_v)
    rank_f4 = np.empty(len(f4_k4), dtype=np.int32)
    p_hat = np.empty(len(f4_k4), dtype=np.float64)
    for fi in range(nf_v):
        a, b = starts_v[fi], starts_v[fi + 1]
        sc = f4_k4[a:b]
        ord_i = np.argsort(-sc)
        rk = np.empty(b - a, dtype=np.int32)
        rk[ord_i] = np.arange(1, b - a + 1)
        rank_f4[a:b] = rk

        ex = np.exp(sc - sc.max())
        p_hat[a:b] = ex / ex.sum() * max(va['tgt'][a:b].sum(), 1.0)

    resid = va['tgt'] - np.clip(p_hat, 0.0, 1.0)
    fp_top3 = va_sc_row & (va['tgt'] < 0.5) & (rank_f4 <= 3)
    tp_top3 = va_sc_row & (va['tgt'] > 0.5) & (rank_f4 <= 3)
    missed = va_sc_row & (va['tgt'] > 0.5) & (rank_f4 > 10)
    print(f'  Scored val rows: FP(top3)={fp_top3.sum()}, TP(top3)={tp_top3.sum()}, Missed(rank>10)={missed.sum()}')
    print(
        f'  {"Feature":22s} | {"FP_top3":>8s} | {"TP_top3":>8s} | {"Missed>10":>9s} | {"corr_res_all":>12s} | {"corr_res_M>78":>13s}'
    )
    check_feats = [
        'z_f1',
        'z_f2',
        'z_f3',
        'z_f4',
        'z_f5',
        'f5_neg',
        'z_cp0',
        'is_cold',
        'z_cos_uemb',
        'z_h_max_cos',
        'z_h_samecat_max_cos',
        'h_hi_intent_max_cos',
        'z_h_recent10_max_cos',
        'z_uemb_perp_cos',
        'cat_in_hist',
        'cat_pool_share',
        'zcat_f1',
        'zcat_f3',
        'zcat_f4',
        'zcat_f5',
        'zcat_cos_uemb',
        'zcat_uemb_perp_cos',
    ]
    for c in check_feats:
        v = va_X[c]
        r_all = np.corrcoef(resid[va_sc_row], v[va_sc_row])[0, 1]
        r_dp = np.corrcoef(resid[va_deep_row], v[va_deep_row])[0, 1]
        print(
            f'  {c:22s} | {v[fp_top3].mean():+8.4f} | {v[tp_top3].mean():+8.4f} | {v[missed].mean():+9.4f} | {r_all:+12.5f} | {r_dp:+13.5f}'
        )

    print('\n================ E3: UNSUPERVISED CANDIDATE-LEVEL BERKSON PROPENSITY e_cand ================')

    ec_cols = [
        'f1',
        'f2',
        'f3',
        'f4',
        'f5',
        'cp0',
        'cp1',
        'is_cold',
        'has_emb',
        'cos_uemb',
        'cat_in_hist',
        'cat_hist_cnt',
        'cat_hist_rec',
        'h_max_cos',
        'h_mean5_cos',
        'h_samecat_max_cos',
        'h_hi_intent_max_cos',
        'h_recent10_max_cos',
        'uemb_perp_cos',
        'z_f1',
        'z_f2',
        'z_f3',
        'z_f4',
        'z_f5',
        'z_cp0',
        'z_cos_uemb',
        'z_h_max_cos',
        'z_uemb_perp_cos',
        'r_f1',
        'r_f2',
        'r_f3',
        'r_f4',
        'r_f5',
        'r_cp0',
        'r_cos_uemb',
        'r_h_max_cos',
        'cat_pool_share',
        'zcat_f1',
        'zcat_f3',
        'zcat_f4',
        'zcat_f5',
        'zcat_cos_uemb',
    ]

    rng = np.random.default_rng(7)
    tr_idx = np.flatnonzero(tr_prod_row)
    if len(tr_idx) > 400000:
        tr_idx = rng.choice(tr_idx, size=400000, replace=False)
    te_idx = np.arange(len(te['item']))
    if len(te_idx) > 400000:
        te_idx = rng.choice(te_idx, size=400000, replace=False)

    X_ec = np.vstack(
        [
            np.column_stack([tr_X[c][tr_idx] for c in ec_cols]),
            np.column_stack([te_X[c][te_idx] for c in ec_cols]),
        ]
    ).astype(np.float32)
    y_ec = np.r_[np.ones(len(tr_idx), dtype=np.int8), np.zeros(len(te_idx), dtype=np.int8)]
    perm = rng.permutation(len(y_ec))
    split_n = int(0.8 * len(y_ec))
    clf_ec = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        min_child_samples=200,
        n_jobs=16,
        random_state=42,
        verbose=-1,
    )
    clf_ec.fit(X_ec[perm[:split_n]], y_ec[perm[:split_n]])
    p_hold = clf_ec.predict_proba(X_ec[perm[split_n:]])[:, 1]
    adv_auc = roc_auc_score(y_ec[perm[split_n:]], p_hold)
    imp = sorted(zip(clf_ec.feature_importances_, ec_cols), reverse=True)[:12]
    print(f'  Adversarial AUC (train_prod top-78 vs test deep pool, NO M/ts/target): {adv_auc:.4f}')
    print('  Top collider-shift features:', ', '.join(f'{c}({v})' for v, c in imp))

    X_va_k4 = np.column_stack([va_X[c] for c in ec_cols]).astype(np.float32)
    X_va_k7 = np.column_stack([va_X7[c] for c in ec_cols]).astype(np.float32)
    ec_val_k4 = clf_ec.predict_proba(X_va_k4, raw_score=True).astype(np.float64)
    ec_val_k7 = clf_ec.predict_proba(X_va_k7, raw_score=True).astype(np.float64)

    auc_ec_all = per_feed_auc(va['code'], va['tgt'], ec_val_k4, va_sc)
    auc_ec_sh = per_feed_auc(va['code'], va['tgt'], ec_val_k4, va_sc & (va['M'] <= 78))
    auc_ec_dp = per_feed_auc(va['code'], va['tgt'], ec_val_k4, va_sc & (va['M'] > 78))
    print(
        f'  ZERO-SHOT per-feed CLICK AUC of e_cand on val (trained with ZERO clicks!): all={auc_ec_all:.4f} | M<=78={auc_ec_sh:.4f} | M>78={auc_ec_dp:.4f}'
    )
    print(
        f'  corr(resid_final4, z(e_cand)): all={np.corrcoef(resid[va_sc_row], zfeed(va["code"], ec_val_k4)[va_sc_row])[0, 1]:+.5f} | M>78={np.corrcoef(resid[va_deep_row], zfeed(va["code"], ec_val_k4)[va_deep_row])[0, 1]:+.5f}'
    )

    halves = make_six_user_halves(va['uid'], va['fid'])
    hm6 = [va_sc & (~h) for h in halves] + [va_sc & h for h in halves]
    ts_sc = va['ts'][va_sc]
    q33, q66 = np.quantile(ts_sc, [1 / 3, 2 / 3])
    days3 = [va_sc & (va['ts'] <= q33), va_sc & (va['ts'] > q33) & (va['ts'] <= q66), va_sc & (va['ts'] > q66)]

    for reg_name, base_sc, ec_sc in [('val_k4', f4_k4, ec_val_k4), ('val_k7', f4_k7, ec_val_k7)]:
        b_nd = ndcg_pessimistic_per_feed(va['code'], va['tgt'], base_sc, cast_fp32=False)
        z_ec = zfeed(va['code'], ec_sc)
        print(f'\n  [ZERO-LABEL BERKSON CORRECTION on {reg_name}] base final4={b_nd[va_sc].mean():.6f}')
        for alpha in [-0.08, -0.04, -0.02, 0.02, 0.04, 0.08, 0.12]:
            c_nd = ndcg_pessimistic_per_feed(va['code'], va['tgt'], base_sc + alpha * z_ec, cast_fp32=False)
            d_all = float(c_nd[va_sc].mean() - b_nd[va_sc].mean())
            d_sh = float(c_nd[va_sc & (va['M'] <= 78)].mean() - b_nd[va_sc & (va['M'] <= 78)].mean())
            d_dp = float(c_nd[va_sc & (va['M'] > 78)].mean() - b_nd[va_sc & (va['M'] > 78)].mean())
            hw = sum(float(c_nd[m].mean() - b_nd[m].mean()) > 0 for m in hm6)
            dw = sum(float(c_nd[m].mean() - b_nd[m].mean()) > 0 for m in days3)
            print(
                f'    alpha={alpha:+.2f}: delta={d_all:+.6f} (M<=78:{d_sh:+.6f}, M>78:{d_dp:+.6f}) halves={hw}/6 days={dw}/3'
            )

    print('\n================ E4: 0.41 BREAKTHROUGH SIGNAL PROBES ================')

    print('\n-- P1: Same-User Multi-Feed Future History inside VAL and TEST --')
    for sp_name, imp_glob, has_tgt in [
        ('val', str(DATA / 'val/impressions/*.parquet'), True),
        ('test', str(DATA / 'test/impressions/*.parquet'), False),
    ]:
        cols = ['feed_id', 'user_id', 'timestamp', 'item_id', 'history__item_id', 'history__event_type']
        if has_tgt:
            cols.append('target')
        df_sp = pl.concat([pl.read_parquet(f, columns=cols) for f in sorted(glob.glob(imp_glob))])

        u_cnt = df_sp.filter(pl.col('user_id') != 0).group_by('user_id').len().filter(pl.col('len') >= 2)
        n_multi_u = u_cnt.height
        n_multi_f = int(u_cnt['len'].sum())
        sub = df_sp.join(u_cnt.select('user_id'), on='user_id', how='inner').sort(['user_id', 'timestamp'])

        uids_l = sub['user_id'].to_list()
        ts_l = sub['timestamp'].to_list()
        cands_l = sub['item_id'].to_list()
        hists_l = sub['history__item_id'].to_list()
        hets_l = sub['history__event_type'].to_list()
        tgts_l = sub['target'].to_list() if has_tgt else None

        n_matched_feeds = 0
        n_matched_rows = 0
        matched_clicks = 0
        matched_nonclicks = 0
        matched_hi_clicks = 0
        matched_hi_rows = 0
        i = 0
        N_sub = len(uids_l)
        while i < N_sub:
            j = i + 1
            while j < N_sub and uids_l[j] == uids_l[i]:
                j += 1

            for a_i in range(i, j - 1):
                fut_items = {}
                for b_i in range(a_i + 1, j):
                    if ts_l[b_i] > ts_l[a_i]:
                        for it, et in zip(hists_l[b_i], hets_l[b_i]):
                            if it not in fut_items or et > fut_items[it]:
                                fut_items[it] = et
                if not fut_items:
                    continue
                hit_any = False
                for k_c, it in enumerate(cands_l[a_i]):
                    if it in fut_items:
                        hit_any = True
                        n_matched_rows += 1
                        if has_tgt:
                            if tgts_l[a_i][k_c] > 0:
                                matched_clicks += 1
                            else:
                                matched_nonclicks += 1
                        if fut_items[it] >= 2:
                            matched_hi_rows += 1
                            if has_tgt and tgts_l[a_i][k_c] > 0:
                                matched_hi_clicks += 1
                if hit_any:
                    n_matched_feeds += 1
            i = j
        if has_tgt:
            ctr = matched_clicks / max(n_matched_rows, 1) * 100
            ctr_hi = matched_hi_clicks / max(matched_hi_rows, 1) * 100
            print(
                f'  [{sp_name}] total_feeds={df_sp.height}, multi_feed_users={n_multi_u} ({n_multi_f} feeds) | future-same-user matched feeds={n_matched_feeds}, rows={n_matched_rows}, CTR={ctr:.2f}% (hi-intent rows={matched_hi_rows}, CTR={ctr_hi:.2f}%)'
            )
        else:
            print(
                f'  [{sp_name}] total_feeds={df_sp.height}, multi_feed_users={n_multi_u} ({n_multi_f} feeds) | future-same-user matched feeds={n_matched_feeds}, rows={n_matched_rows} (hi-intent rows={matched_hi_rows})'
            )

    print('\n-- P2: Cross-User Event-Typed History Graph (VAL histories on VAL candidates) --')
    val_df = pl.concat(
        [
            pl.read_parquet(
                f,
                columns=[
                    'feed_id',
                    'user_id',
                    'timestamp',
                    'item_id',
                    'history__item_id',
                    'history__event_type',
                    'target',
                ],
            )
            for f in sorted(glob.glob(str(DATA / 'val/impressions/*.parquet')))
        ]
    )

    h_exp = val_df.select(['user_id', 'history__item_id', 'history__event_type']).explode(
        ['history__item_id', 'history__event_type']
    )

    h_u = h_exp.unique()
    item_et_agg = (
        h_u.group_by('history__item_id')
        .agg(
            [
                pl.len().alias('h_u_tot'),
                (pl.col('history__event_type') == 1).sum().alias('h_et1'),
                (pl.col('history__event_type') == 2).sum().alias('h_et2'),
                (pl.col('history__event_type') == 3).sum().alias('h_et3'),
                (pl.col('history__event_type') >= 4).sum().alias('h_et4p'),
            ]
        )
        .rename({'history__item_id': 'item_id'})
    )
    va_tbl = (
        pl.DataFrame(
            {'feed_id': np.repeat(va['fid'], va['M']), 'item_id': va['item'], 'tgt': va['tgt'], 'sc': va_sc_row}
        )
        .join(item_et_agg, on='item_id', how='left')
        .fill_null(0)
    )
    sc_tbl = va_tbl.filter(pl.col('sc'))
    base_ctr = float(sc_tbl['tgt'].mean()) * 100
    print(f'  Val base CTR = {base_ctr:.3f}%')
    for col in ['h_u_tot', 'h_et1', 'h_et2', 'h_et3', 'h_et4p']:
        m1 = sc_tbl.filter(pl.col(col) >= 1)
        m3 = sc_tbl.filter(pl.col(col) >= 3)
        print(
            f'    {col:8s} >=1: cov={m1.height / sc_tbl.height * 100:5.2f}%, CTR={m1["tgt"].mean() * 100 if m1.height else 0:5.2f}% | >=3: cov={m3.height / sc_tbl.height * 100:5.2f}%, CTR={m3["tgt"].mean() * 100 if m3.height else 0:5.2f}%'
        )

    print('\n-- P5: Strict User-Grouped 5-Fold OOF Stage-2 Berkson + Within-Cat + ColBERT Residual over final4 --')

    s2_cols = [
        'f1',
        'f2',
        'f3',
        'f4',
        'f5',
        'f5_pos',
        'f5_neg',
        'cp0',
        'cp1',
        'cp2',
        'is_cold',
        'cos_uemb',
        'cat_in_hist',
        'cat_hist_cnt',
        'cat_hist_rec',
        'h_max_cos',
        'h_mean5_cos',
        'h_samecat_max_cos',
        'h_hi_intent_max_cos',
        'h_recent10_max_cos',
        'uemb_perp_cos',
        'z_f1',
        'z_f2',
        'z_f3',
        'z_f4',
        'z_f5',
        'z_cp0',
        'z_cos_uemb',
        'z_h_max_cos',
        'z_h_samecat_max_cos',
        'z_uemb_perp_cos',
        'r_f1',
        'r_f3',
        'r_f4',
        'r_f5',
        'r_cp0',
        'r_cos_uemb',
        'r_h_max_cos',
        'cat_pool_cnt',
        'cat_pool_share',
        'zcat_f1',
        'zcat_f2',
        'zcat_f3',
        'zcat_f4',
        'zcat_f5',
        'zcat_cp0',
        'zcat_cos_uemb',
        'zcat_h_max_cos',
        'zcat_uemb_perp_cos',
    ]

    uid_key = np.where(va['uid'] != 0, va['uid'], -va['fid'])
    fold_feed = (np.abs(uid_key * np.int64(2654435761)) % 5).astype(np.int32)
    fold_row = fold_feed[va['code']]

    for reg_name, va_Xd, base_sc, r3_sc, ec_sc in [
        ('val_k4', va_X, f4_k4, r3_k4, ec_val_k4),
        ('val_k7', va_X7, f4_k7, r3_k7, ec_val_k7),
    ]:
        z_b = zfeed(va['code'], base_sc)
        r_b = group_pct_rank(va['code'], base_sc, nf_v)
        fc_key = va['code'] * 100000 + (va['cat'].astype(np.int64) % 100000)
        _, fc_inv = np.unique(fc_key, return_inverse=True)
        n_fc = int(fc_inv.max()) + 1
        zcat_b = group_z(fc_inv, base_sc, n_fc)
        gap_top1 = base_sc - np.repeat(np.maximum.reduceat(base_sc, starts_v[:-1]), cnt_v)
        z_ec = zfeed(va['code'], ec_sc)
        z_r3 = zfeed(va['code'], r3_sc)
        extra_names = [
            'base_sc',
            'z_base',
            'r_base',
            'zcat_base',
            'gap_top1',
            'z_r3',
            'ec_raw',
            'z_ec',
            'logM',
            'logH',
            'anon',
        ]
        X_s2 = np.column_stack(
            [va_Xd[c] for c in s2_cols]
            + [
                base_sc,
                z_b,
                r_b,
                zcat_b,
                gap_top1,
                z_r3,
                ec_sc,
                z_ec,
                np.log1p(va['M'][va['code']]),
                np.log1p(va['H'][va['code']]),
                (va['uid'][va['code']] == 0).astype(np.float32),
            ]
        ).astype(np.float32)
        all_names = s2_cols + extra_names

        oof_pred = np.zeros(len(base_sc), dtype=np.float64)
        for fk in range(5):
            tr_m = va_sc_row & (fold_row != fk)
            te_m = fold_row == fk

            tr_fids = np.flatnonzero(va_sc & (fold_feed != fk))

            tr_idx_l = []
            tr_grp = []
            for fi in tr_fids:
                a, b = starts_v[fi], starts_v[fi + 1]

                if b - a <= 60:
                    sel_i = np.arange(a, b)
                else:
                    ord_i = np.argsort(-base_sc[a:b])
                    keep = set(ord_i[:60].tolist()) | set(np.flatnonzero(va['tgt'][a:b] > 0.5).tolist())
                    sel_i = a + np.array(sorted(keep), dtype=np.int64)
                tr_idx_l.append(sel_i)
                tr_grp.append(len(sel_i))
            tr_idx_arr = np.concatenate(tr_idx_l)
            rk_model = lgb.LGBMRanker(
                objective='lambdarank',
                metric='ndcg',
                ndcg_eval_at=[1, 3, 5, 10],
                n_estimators=250,
                learning_rate=0.03,
                num_leaves=31,
                min_child_samples=100,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.7,
                reg_lambda=10.0,
                n_jobs=16,
                random_state=42 + fk,
                verbose=-1,
            )
            rk_model.fit(X_s2[tr_idx_arr], (va['tgt'][tr_idx_arr] > 0.5).astype(int), group=tr_grp)
            oof_pred[te_m] = rk_model.predict(X_s2[te_m])

        b_nd = ndcg_pessimistic_per_feed(va['code'], va['tgt'], base_sc, cast_fp32=False)
        o_nd = ndcg_pessimistic_per_feed(va['code'], va['tgt'], oof_pred, cast_fp32=False)
        z_o = zfeed(va['code'], oof_pred)
        print(
            f'\n  [{reg_name}] 5-fold User-OOF LGBMRanker solo={o_nd[va_sc].mean():.6f} vs final4={b_nd[va_sc].mean():.6f} (delta={o_nd[va_sc].mean() - b_nd[va_sc].mean():+.6f})'
        )
        for w in [0.15, 0.30, 0.50, 0.70, 1.0]:
            bl = (1.0 - w) * z_b + w * z_o
            bl_nd = ndcg_pessimistic_per_feed(va['code'], va['tgt'], bl, cast_fp32=False)
            d_all = float(bl_nd[va_sc].mean() - b_nd[va_sc].mean())
            d_sh = float(bl_nd[va_sc & (va['M'] <= 78)].mean() - b_nd[va_sc & (va['M'] <= 78)].mean())
            d_dp = float(bl_nd[va_sc & (va['M'] > 78)].mean() - b_nd[va_sc & (va['M'] > 78)].mean())
            hw = sum(float(bl_nd[m].mean() - b_nd[m].mean()) > 0 for m in hm6)
            dw = sum(float(bl_nd[m].mean() - b_nd[m].mean()) > 0 for m in days3)
            print(
                f'    blend w={w:.2f}: ndcg={bl_nd[va_sc].mean():.6f} delta={d_all:+.6f} (M<=78:{d_sh:+.6f}, M>78:{d_dp:+.6f}) halves={hw}/6 days={dw}/3'
            )
        imp2 = sorted(zip(rk_model.feature_importances_, all_names), reverse=True)[:15]
        print('    Top OOF reranker features:', ', '.join(f'{c}({v})' for v, c in imp2))

    print(f'\nDONE in {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
