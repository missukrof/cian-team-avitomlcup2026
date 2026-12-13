from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl


def compute_ease_r_matrix(gram: np.ndarray, reg: float = 500.0) -> np.ndarray:
    """Closed-form EASE^R (Steck, WWW 2019): B = I - P / diag(P), diag(B) = 0, P = (G + reg*I)^-1."""
    k = gram.shape[0]
    if k == 0:
        return np.zeros((0, 0), dtype=np.float32)
    G = gram.astype(np.float64, copy=True)
    G[np.arange(k), np.arange(k)] += reg

    P = np.linalg.inv(G)
    diag_P = np.diag(P).copy()
    diag_P = np.where(np.abs(diag_P) < 1e-12, 1e-12, diag_P)
    B = -P / diag_P[None, :]
    B[np.arange(k), np.arange(k)] = 0.0
    return B.astype(np.float32)


def compute_near_dup_group_features(
    e_unit: np.ndarray,
    f4: np.ndarray,
    f5: np.ndarray,
    f1: np.ndarray,
    coff: np.ndarray,
    cos_thr: float = 0.98,
    df4_thr: float = 0.002,
) -> dict[str, np.ndarray]:
    """Within-feed near-duplicate group features from embedding cosine and f4 proximity."""
    from scipy.sparse.csgraph import connected_components

    n = len(f4)
    grp_cnt = np.ones(n, dtype=np.float32)
    in_dup_group = np.zeros(n, dtype=np.float32)
    dup_feed_frac = np.zeros(n, dtype=np.float32)
    dup_f5_pct = np.full(n, 0.5, dtype=np.float32)
    dup_f1_pct = np.full(n, 0.5, dtype=np.float32)
    dup_f5_to_max = np.zeros(n, dtype=np.float32)

    def _unit_rank(vals: np.ndarray) -> np.ndarray:
        k = len(vals)
        ord_idx = np.argsort(vals)
        rk = np.empty(k, dtype=np.float32)
        rk[ord_idx] = np.arange(k, dtype=np.float32)
        return rk / float(k - 1)

    nf = len(coff) - 1
    for fi in range(nf):
        a, b = int(coff[fi]), int(coff[fi + 1])
        m = b - a
        if m < 2:
            continue
        ef = e_unit[a:b]
        f4f = f4[a:b]
        f5f = f5[a:b]
        f1f = f1[a:b]
        sim = ef @ ef.T
        np.fill_diagonal(sim, -1.0)
        adj = (sim > cos_thr) & (np.abs(f4f[:, None] - f4f[None, :]) <= df4_thr)
        if not adj.any():
            continue

        n_comp, labels = connected_components(adj, directed=False)
        for cid in range(n_comp):
            c = np.flatnonzero(labels == cid)
            sz = len(c)
            if sz < 2:
                continue
            gidx = a + c
            grp_cnt[gidx] = float(sz)
            in_dup_group[gidx] = 1.0
            dup_feed_frac[gidx] = float(sz) / float(m)
            dup_f5_pct[gidx] = _unit_rank(f5f[c])
            dup_f1_pct[gidx] = _unit_rank(f1f[c])
            dup_f5_to_max[gidx] = (f5f[c] - np.nanmax(f5f[c])).astype(np.float32)

    return {
        'dup_log_cnt': np.log1p(grp_cnt).astype(np.float32),
        'in_dup_group': in_dup_group,
        'dup_feed_frac': dup_feed_frac,
        'dup_f5_pct': dup_f5_pct,
        'dup_f1_pct': dup_f1_pct,
        'dup_f5_to_max': dup_f5_to_max,
    }


def compute_loo_audience_cos(
    item_ids: np.ndarray,
    u_unit_row: np.ndarray,
    aud_sum: dict[int, np.ndarray],
    aud_cnt: dict[int, int],
    in_own_hist: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly leave-one-out cosine between current user embedding and item's audience centroid."""
    n = len(item_ids)
    cos_out = np.zeros(n, dtype=np.float32)
    cnt_out = np.zeros(n, dtype=np.float32)
    for i in range(n):
        iid = int(item_ids[i])
        c = aud_cnt.get(iid, 0)
        if c == 0:
            continue
        s = aud_sum[iid]
        u = u_unit_row[i]

        if in_own_hist is not None and in_own_hist[i]:
            c_eff = c - 1
            if c_eff <= 0:
                continue
            vec = s - u
        else:
            c_eff = c
            vec = s
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-6:
            cos_out[i] = float(np.dot(u, vec) / nrm)
            cnt_out[i] = float(np.log1p(c_eff))
    return cos_out, cnt_out


def _zfeed_vec(x: np.ndarray, coff: np.ndarray) -> np.ndarray:
    out = np.zeros(len(x), dtype=np.float32)
    for fi in range(len(coff) - 1):
        a, b = int(coff[fi]), int(coff[fi + 1])
        v = x[a:b]
        mu = np.nanmean(v)
        sd = np.nanstd(v)
        if not np.isfinite(mu):
            mu = 0.0
        if not np.isfinite(sd) or sd < 1e-6:
            sd = 1.0
        out[a:b] = np.nan_to_num((v - mu) / sd, nan=0.0).astype(np.float32)
    return out


def _open_emb_memmap(path: str) -> np.memmap:
    sz = os.path.getsize(path)
    return np.memmap(path, dtype=np.int8, mode='r', shape=(sz // 128, 128))


def _load_split_flat(
    comp_dir: str, split: str
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Load val or test impressions in exact feed order (sorted by feed_id for deterministic join)."""
    files = sorted(glob.glob(f'{comp_dir}/{split}/impressions/*.parquet'))
    cols = [
        'feed_id',
        'timestamp',
        'user_id',
        'user_embedding',
        'item_id',
        'item_id__embedding_idx',
        'category_id',
        'f1',
        'f2',
        'f4',
        'f5',
        'history__item_id',
    ]
    df_f = pl.scan_parquet(files).select(cols).collect().sort('feed_id')

    u_emb = np.vstack([np.asarray(x, dtype=np.float32) for x in df_f['user_embedding'].to_list()])
    u_norm = np.linalg.norm(u_emb, axis=1, keepdims=True)
    u_unit = (u_emb / np.maximum(u_norm, 1e-6)).astype(np.float32)

    hists = [np.asarray(x if x is not None else [], dtype=np.int32) for x in df_f['history__item_id'].to_list()]
    lens = df_f['item_id'].list.len().to_numpy().astype(np.int64)
    coff = np.zeros(len(lens) + 1, dtype=np.int64)
    np.cumsum(lens, out=coff[1:])
    feed_uid = df_f['user_id'].to_numpy().astype(np.int64)
    feed_ts = df_f['timestamp'].to_numpy().astype(np.int64)

    flat = df_f.drop(['user_embedding', 'history__item_id']).explode(
        ['item_id', 'item_id__embedding_idx', 'category_id', 'f1', 'f2', 'f4', 'f5']
    )
    return flat, coff, u_unit, feed_uid, feed_ts, hists


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='Competition root (contains train/ val/ test/)')
    ap.add_argument('--out-dir', required=True, help='Output directory for orthogonal feature parquets')
    ap.add_argument('--ease-k', type=int, default=3500, help='Top-K history items per category for EASE^R')
    ap.add_argument('--ease-reg', type=float, default=500.0, help='EASE^R L2 regularization lambda')
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    comp = args.data

    print('[D23] Loading val & test impressions...', flush=True)
    val_df, val_coff, val_u_unit, val_uid, val_ts, val_hists = _load_split_flat(comp, 'val')
    test_df, test_coff, test_u_unit, test_uid, test_ts, test_hists = _load_split_flat(comp, 'test')
    print(
        f'[D23] val={len(val_df)} rows ({len(val_coff) - 1} feeds), test={len(test_df)} rows ({len(test_coff) - 1} feeds) [{time.time() - t0:.1f}s]',
        flush=True,
    )

    val_t0 = int(val_ts.min())
    cut_k4 = val_t0 - 4 * 86400
    cut_k7 = val_t0 - 7 * 86400
    print(f'[D23] val_t0={val_t0}, cut_k4={cut_k4}, cut_k7={cut_k7}', flush=True)

    vt_items = set(val_df['item_id'].unique().to_list()) | set(test_df['item_id'].unique().to_list())
    vt_users = (set(val_uid.tolist()) | set(test_uid.tolist())) - {0}
    print(f'[D23] Tracked unique vt_items={len(vt_items):,}, vt_users={len(vt_users):,}', flush=True)

    tr_files = sorted(glob.glob(f'{comp}/train/impressions/*.parquet'))
    print(f'[D23] Pass 1: streaming {len(tr_files)} train parquet files...', flush=True)

    tr_last_eidx_fresh: dict[int, tuple[int, int]] = {}
    tr_last_eidx_k4: dict[int, tuple[int, int]] = {}
    tr_last_eidx_k7: dict[int, tuple[int, int]] = {}
    tr_cand_cnt_fresh: dict[int, int] = defaultdict(int)
    tr_cand_cnt_k4: dict[int, int] = defaultdict(int)
    tr_cand_cnt_k7: dict[int, int] = defaultdict(int)

    umem_fresh: dict[tuple[int, int], list[int]] = {}
    umem_k4: dict[tuple[int, int], list[int]] = {}
    umem_k7: dict[tuple[int, int], list[int]] = {}

    aud_sum: dict[int, np.ndarray] = {}
    aud_cnt: dict[int, int] = defaultdict(int)
    hist_cnt_all: dict[int, int] = defaultdict(int)
    hist_cnt_vt: dict[int, int] = defaultdict(int)

    cat_item_cnt: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))

    vt_items_series = pl.Series('item_id', list(vt_items), dtype=pl.Int32)
    vt_users_series = pl.Series('user_id', list(vt_users), dtype=pl.Int32)

    for fi, fpath in enumerate(tr_files):
        df = pl.read_parquet(
            fpath,
            columns=[
                'timestamp',
                'user_id',
                'user_embedding',
                'item_id',
                'item_id__embedding_idx',
                'target',
                'history__item_id',
                'history__category_id',
            ],
        )

        c_sub = (
            df.select(['timestamp', 'item_id', 'item_id__embedding_idx'])
            .explode(['item_id', 'item_id__embedding_idx'])
            .filter(pl.col('item_id').is_in(vt_items_series))
        )
        if len(c_sub) > 0:
            ts_a = c_sub['timestamp'].to_numpy()
            it_a = c_sub['item_id'].to_numpy()
            ei_a = c_sub['item_id__embedding_idx'].to_numpy()
            for t, it, ei in zip(ts_a, it_a, ei_a):
                it_i, t_i, ei_i = int(it), int(t), int(ei)
                tr_cand_cnt_fresh[it_i] += 1
                prev = tr_last_eidx_fresh.get(it_i)
                if prev is None or t_i >= prev[0]:
                    tr_last_eidx_fresh[it_i] = (t_i, ei_i)
                if t_i <= cut_k4:
                    tr_cand_cnt_k4[it_i] += 1
                    p4 = tr_last_eidx_k4.get(it_i)
                    if p4 is None or t_i >= p4[0]:
                        tr_last_eidx_k4[it_i] = (t_i, ei_i)
                if t_i <= cut_k7:
                    tr_cand_cnt_k7[it_i] += 1
                    p7 = tr_last_eidx_k7.get(it_i)
                    if p7 is None or t_i >= p7[0]:
                        tr_last_eidx_k7[it_i] = (t_i, ei_i)

        u_sub = df.filter(pl.col('user_id').is_in(vt_users_series))
        if len(u_sub) > 0:
            for row in u_sub.select(['timestamp', 'user_id', 'item_id', 'target', 'history__item_id']).iter_rows():
                t_i, uid_i, c_items, c_tgts, h_items = int(row[0]), int(row[1]), row[2], row[3], row[4]
                dicts = [umem_fresh]
                if t_i <= cut_k4:
                    dicts.append(umem_k4)
                if t_i <= cut_k7:
                    dicts.append(umem_k7)
                if c_items is not None:
                    for it, tg in zip(c_items, c_tgts):
                        if it in vt_items:
                            key = (uid_i, int(it))
                            for d in dicts:
                                rec = d.get(key)
                                if rec is None:
                                    rec = [0, 0, 0]
                                    d[key] = rec
                                if tg > 0:
                                    rec[2] += 1
                                else:
                                    rec[1] += 1
                if h_items is not None:
                    for it in set(h_items):
                        if it in vt_items:
                            key = (uid_i, int(it))
                            for d in dicts:
                                rec = d.get(key)
                                if rec is None:
                                    rec = [0, 0, 0]
                                    d[key] = rec
                                rec[0] += 1

        h_df = df.select(['user_embedding', 'history__item_id', 'history__category_id'])
        for u_raw, h_its, h_cats in h_df.iter_rows():
            if not h_its:
                continue

            if fi % 2 == 0 and h_cats:
                seen_pair = set()
                for it, ct in zip(h_its, h_cats):
                    p = (int(ct), int(it))
                    if p not in seen_pair:
                        seen_pair.add(p)
                        cat_item_cnt[p[0]][p[1]] += 1

            hits = [int(it) for it in set(h_its) if it in vt_items]
            if hits:
                u_vec = np.asarray(u_raw, dtype=np.float32)
                nrm = float(np.linalg.norm(u_vec))
                if nrm > 1e-6:
                    u_vec /= nrm
                    for it in hits:
                        hist_cnt_all[it] += 1
                        aud_cnt[it] += 1
                        if it in aud_sum:
                            aud_sum[it] += u_vec
                        else:
                            aud_sum[it] = u_vec.copy()

        if (fi + 1) % 32 == 0 or (fi + 1) == len(tr_files):
            print(
                f'  [Pass 1] {fi + 1}/{len(tr_files)} files done [{time.time() - t0:.1f}s] aud_items={len(aud_sum):,}',
                flush=True,
            )

    print('[D23] Adding unlabeled val & test histories to audience profile & EASE^R vocab...', flush=True)
    for split_name, u_unit_s, hists_s, df_s in [
        ('val', val_u_unit, val_hists, None),
        ('test', test_u_unit, test_hists, None),
    ]:
        for fi_idx, h_arr in enumerate(hists_s):
            if len(h_arr) == 0:
                continue
            u_vec = u_unit_s[fi_idx]
            for it in set(h_arr.tolist()):
                if it in vt_items:
                    hist_cnt_all[it] += 1
                    hist_cnt_vt[it] += 1
                    aud_cnt[it] += 1
                    if it in aud_sum:
                        aud_sum[it] += u_vec
                    else:
                        aud_sum[it] = u_vec.copy()

    print(f'[D23] Building per-category EASE^R (K={args.ease_k}, reg={args.ease_reg})...', flush=True)
    cat_vocab: dict[int, dict[int, int]] = {}
    cat_gram: dict[int, np.ndarray] = {}
    for ct, cnts in cat_item_cnt.items():
        top = sorted(cnts.items(), key=lambda kv: -kv[1])[: args.ease_k]
        if len(top) >= 10:
            cat_vocab[ct] = {it: idx for idx, (it, _) in enumerate(top)}
            cat_gram[ct] = np.zeros((len(top), len(top)), dtype=np.float32)

    ease_files = (
        tr_files[::2]
        + sorted(glob.glob(f'{comp}/val/impressions/*.parquet'))
        + sorted(glob.glob(f'{comp}/test/impressions/*.parquet'))
    )
    for ef_i, fpath in enumerate(ease_files):
        df = pl.read_parquet(fpath, columns=['history__item_id', 'history__category_id'])
        for h_its, h_cats in df.iter_rows():
            if not h_its or not h_cats:
                continue
            by_cat: dict[int, list[int]] = defaultdict(list)
            for it, ct in zip(h_its, h_cats):
                v = cat_vocab.get(int(ct))
                if v is not None:
                    idx = v.get(int(it))
                    if idx is not None:
                        by_cat[int(ct)].append(idx)
            for ct, idxs in by_cat.items():
                u_idx = list(set(idxs))
                if len(u_idx) >= 2:
                    arr = np.asarray(u_idx, dtype=np.int32)
                    G = cat_gram[ct]
                    G[np.ix_(arr, arr)] += 1.0
                elif len(u_idx) == 1:
                    cat_gram[ct][u_idx[0], u_idx[0]] += 1.0
        if (ef_i + 1) % 64 == 0 or (ef_i + 1) == len(ease_files):
            print(f'  [EASE Gram] {ef_i + 1}/{len(ease_files)} files [{time.time() - t0:.1f}s]', flush=True)

    cat_B: dict[int, np.ndarray] = {}
    for ct, G in cat_gram.items():
        cat_B[ct] = compute_ease_r_matrix(G, reg=args.ease_reg)
    del cat_gram
    gc.collect()
    print(f'[D23] Solved EASE^R for {len(cat_B)} categories [{time.time() - t0:.1f}s]', flush=True)

    E_tr = _open_emb_memmap(f'{comp}/train/item_embeddings/data.memmap')

    for split_name, df_s, coff_s, u_unit_s, uid_s, hists_s in [
        ('val', val_df, val_coff, val_u_unit, val_uid, val_hists),
        ('test', test_df, test_coff, test_u_unit, test_uid, test_hists),
    ]:
        ts_start = time.time()
        print(f'[D23] Computing all 6 feature blocks for {split_name}...', flush=True)
        E_now = _open_emb_memmap(f'{comp}/{split_name}/item_embeddings/data.memmap')
        n = len(df_s)
        item_ids = df_s['item_id'].to_numpy().astype(np.int64)
        eidx = df_s['item_id__embedding_idx'].to_numpy().astype(np.int64)
        cats = df_s['category_id'].to_numpy().astype(np.int64)
        f1 = df_s['f1'].to_numpy().astype(np.float32)
        f2 = df_s['f2'].to_numpy().astype(np.float32)
        f4 = df_s['f4'].to_numpy().astype(np.float32)
        f5 = df_s['f5'].to_numpy().astype(np.float32)

        e_now = E_now[eidx].astype(np.float32)
        e_nrm = np.linalg.norm(e_now, axis=1, keepdims=True)
        e_unit = (e_now / np.maximum(e_nrm, 1e-6)).astype(np.float32)

        feats: dict[str, np.ndarray] = {}

        for reg_suf, last_map in [('fresh', tr_last_eidx_fresh), ('k4', tr_last_eidx_k4), ('k7', tr_last_eidx_k7)]:
            if split_name == 'test' and reg_suf != 'fresh':
                continue
            cos_tv = np.ones(n, dtype=np.float32)
            has_tr_e = np.zeros(n, dtype=np.float32)
            tr_idx_arr = np.full(n, -1, dtype=np.int64)
            for i in range(n):
                rec = last_map.get(int(item_ids[i]))
                if rec is not None:
                    tr_idx_arr[i] = rec[1]
            m_hit = tr_idx_arr >= 0
            if m_hit.any():
                et = E_tr[tr_idx_arr[m_hit]].astype(np.float32)
                et_nrm = np.linalg.norm(et, axis=1, keepdims=True)
                et_u = et / np.maximum(et_nrm, 1e-6)
                cos_tv[m_hit] = (e_unit[m_hit] * et_u).sum(axis=1)
                has_tr_e[m_hit] = 1.0
            suf = '' if reg_suf == 'fresh' else f'_{reg_suf}'
            feats[f'emb_cos_tr{suf}'] = cos_tv
            feats[f'is_emb_changed{suf}'] = ((has_tr_e > 0.5) & (cos_tv < 0.995)).astype(np.float32)

        row_uid = np.repeat(uid_s, np.diff(coff_s))
        in_cur_hist = np.zeros(n, dtype=bool)
        for fi_idx in range(len(coff_s) - 1):
            a, b = int(coff_s[fi_idx]), int(coff_s[fi_idx + 1])
            hset = set(hists_s[fi_idx].tolist())
            if hset:
                for j in range(a, b):
                    if int(item_ids[j]) in hset:
                        in_cur_hist[j] = True

        for reg_suf, umap in [('fresh', umem_fresh), ('k4', umem_k4), ('k7', umem_k7)]:
            if split_name == 'test' and reg_suf != 'fresh':
                continue
            old_h = np.zeros(n, dtype=np.float32)
            old_h_cnt = np.zeros(n, dtype=np.float32)
            sh_nc = np.zeros(n, dtype=np.float32)
            sh_cl = np.zeros(n, dtype=np.float32)
            for i in range(n):
                u = int(row_uid[i])
                if u == 0:
                    continue
                rec = umap.get((u, int(item_ids[i])))
                if rec is not None:
                    if rec[0] > 0 and not in_cur_hist[i]:
                        old_h[i] = 1.0
                        old_h_cnt[i] = float(np.log1p(rec[0]))
                    if rec[1] > 0:
                        sh_nc[i] = float(np.log1p(rec[1]))
                    if rec[2] > 0:
                        sh_cl[i] = float(np.log1p(rec[2]))
            suf = '' if reg_suf == 'fresh' else f'_{reg_suf}'
            feats[f'in_old_train_hist{suf}'] = old_h
            feats[f'old_train_hist_cnt{suf}'] = old_h_cnt
            feats[f'shown_in_train_noclick{suf}'] = sh_nc
            feats[f'shown_in_train_click{suf}'] = sh_cl

        h_all = np.array([np.log1p(hist_cnt_all.get(int(it), 0)) for it in item_ids], dtype=np.float32)
        h_vt = np.array([np.log1p(hist_cnt_vt.get(int(it), 0)) for it in item_ids], dtype=np.float32)
        feats['hist_cnt_all'] = h_all
        feats['hist_cnt_vt'] = h_vt

        for reg_suf, cmap in [('fresh', tr_cand_cnt_fresh), ('k4', tr_cand_cnt_k4), ('k7', tr_cand_cnt_k7)]:
            if split_name == 'test' and reg_suf != 'fresh':
                continue
            raw_imp = np.array([cmap.get(int(it), 0) for it in item_ids], dtype=np.float32)
            is_cold = (raw_imp == 0).astype(np.float32)
            suf = '' if reg_suf == 'fresh' else f'_{reg_suf}'
            feats[f'raw_tr_imp{suf}'] = np.log1p(raw_imp).astype(np.float32)
            feats[f'row_is_cold{suf}'] = is_cold
            feats[f'seen_in_hist_only{suf}'] = np.where((raw_imp == 0) & (h_all > 0), 1.0, 0.0).astype(np.float32)

            fc = np.zeros(n, dtype=np.float32)
            for fi_idx in range(len(coff_s) - 1):
                a, b = int(coff_s[fi_idx]), int(coff_s[fi_idx + 1])
                fc[a:b] = float(is_cold[a:b].mean())
            feats[f'feed_cold_frac{suf}'] = fc

        u_unit_row = np.repeat(u_unit_s, np.diff(coff_s), axis=0)
        aud_cos, aud_c = compute_loo_audience_cos(item_ids, u_unit_row, aud_sum, aud_cnt, in_own_hist=in_cur_hist)
        feats['item_audience_cos'] = aud_cos
        feats['item_audience_cnt'] = aud_c
        del u_unit_row

        grp = compute_near_dup_group_features(e_unit, f4, f5, f1, coff_s, cos_thr=0.98, df4_thr=0.002)
        feats.update(grp)

        ease_sum = np.zeros(n, dtype=np.float32)
        ease_max = np.zeros(n, dtype=np.float32)
        ease_rec = np.zeros(n, dtype=np.float32)
        ease_min = np.zeros(n, dtype=np.float32)
        for fi_idx in range(len(coff_s) - 1):
            a, b = int(coff_s[fi_idx]), int(coff_s[fi_idx + 1])
            h_arr = hists_s[fi_idx]
            if len(h_arr) == 0:
                continue

            hlen = len(h_arr)

            c_cats = cats[a:b]
            c_its = item_ids[a:b]
            for ct in np.unique(c_cats):
                ct_i = int(ct)
                vocab = cat_vocab.get(ct_i)
                if vocab is None:
                    continue
                B = cat_B[ct_i]

                h_idx = []
                h_w = []
                for pos_k in range(hlen):
                    vi = vocab.get(int(h_arr[pos_k]))
                    if vi is not None:
                        h_idx.append(vi)

                        h_w.append(np.exp(-0.04 * (hlen - 1 - pos_k)))
                if not h_idx:
                    continue
                h_idx_a = np.asarray(h_idx, dtype=np.int32)
                h_w_a = np.asarray(h_w, dtype=np.float32)

                loc = np.flatnonzero(c_cats == ct)
                for li in loc:
                    ci = vocab.get(int(c_its[li]))
                    if ci is None:
                        continue
                    col = B[h_idx_a, ci]
                    g = a + int(li)
                    ease_sum[g] = float(col.sum())
                    ease_max[g] = float(col.max())
                    ease_rec[g] = float(np.dot(col, h_w_a))
                    ease_min[g] = float(col.min())

        feats['ease_sum'] = ease_sum
        feats['ease_max'] = ease_max
        feats['ease_rec'] = ease_rec
        feats['ease_min'] = ease_min
        feats['ease_sum_z'] = _zfeed_vec(ease_sum, coff_s)

        feats['f4_raw'] = np.nan_to_num(f4, nan=0.5).astype(np.float32)
        feats['is_f4_ultrafresh'] = (f4 < 0.123).astype(np.float32)
        feats['f1_z'] = _zfeed_vec(f1, coff_s)
        feats['f2_z'] = _zfeed_vec(f2, coff_s)
        feats['f4_z'] = _zfeed_vec(f4, coff_s)
        feats['f5_z'] = _zfeed_vec(f5, coff_s)
        feats['feed_M'] = np.repeat(np.diff(coff_s).astype(np.float32), np.diff(coff_s))

        out_cols = {
            'feed_id': df_s['feed_id'],
            'item_id': df_s['item_id'],
        }
        for k, v in feats.items():
            out_cols[k] = v
        out_df = pl.DataFrame(out_cols)
        out_path = out_dir / f'd15_orth_{split_name}.parquet'
        out_df.write_parquet(out_path)
        print(
            f'[D23] Saved {out_path} ({out_df.shape}) in {time.time() - ts_start:.1f}s | '
            f'cov: aud={(aud_c > 0).mean() * 100:.1f}%, pkg={pkg["is_in_pkg"].mean() * 100:.1f}%, '
            f'ease={(ease_sum != 0).mean() * 100:.1f}%, old_hist={feats["in_old_train_hist"].mean() * 100:.2f}%, '
            f'emb_chg={feats["is_emb_changed"].mean() * 100:.2f}%',
            flush=True,
        )

    meta = {
        'elapsed_sec': round(time.time() - t0, 1),
        'ease_categories': len(cat_B),
        'ease_k': args.ease_k,
        'ease_reg': args.ease_reg,
        'val_t0': val_t0,
        'cut_k4': cut_k4,
        'cut_k7': cut_k7,
    }
    (out_dir / 'd15_orth_meta.json').write_text(json.dumps(meta, indent=2))
    print(f'[D23] ALL DONE in {time.time() - t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
