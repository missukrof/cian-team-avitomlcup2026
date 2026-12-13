from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.special import ive
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    OUT_ROOT,
    STORE_ROOT,
    build_cold_mask,
    exact_feed_ndcg,
    fetch_unit_emb,
    list_train_shards,
    load_split_store,
    log,
    open_embeddings,
    upload_to_gdrive,
    within_feed_auc,
    within_feed_cat_auc,
)
from module1_disentangle import transform_embeddings


def count_all_history_items(
    train_shards: List[Path], val_dir: Path, test_dir: Path
) -> Tuple[np.ndarray, np.ndarray, int]:
    t0 = time.time()
    all_dirs = list(train_shards) + [val_dir, test_dir]
    max_id = 0
    for d in all_dirs:
        hi = np.load(d / 'hitem.npy', mmap_mode='r')
        m = int(hi.max())
        if m > max_id:
            max_id = m
    log(f'Pass 1: max history item_id = {max_id:,}')
    assert max_id < 400_000_000, f'Unexpectedly large max_item_id {max_id}'

    tot_cnt = np.zeros(max_id + 1, dtype=np.int32)
    tr_cnt = np.zeros(max_id + 1, dtype=np.int32)

    for idx, d in enumerate(all_dirs):
        is_train = idx < len(train_shards)
        hi = np.load(d / 'hitem.npy', mmap_mode='r')
        for s in range(0, len(hi), 8_000_000):
            ch = np.asarray(hi[s : s + 8_000_000])
            ch = ch[ch > 0]
            if len(ch) == 0:
                continue
            bc = np.bincount(ch)
            tot_cnt[: len(bc)] += bc
            if is_train:
                tr_cnt[: len(bc)] += bc
    log(
        f'Pass 1 complete in {time.time() - t0:.1f}s | unique hist items={(tot_cnt > 0).sum():,} | train unique={(tr_cnt > 0).sum():,}'
    )
    return tot_cnt, tr_cnt, max_id


def select_warm_vocab(
    tot_cnt: np.ndarray, max_nodes: int = 3_200_000, min_k: int = 6
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Choose smallest threshold K >= min_k giving <= max_nodes warm graph nodes."""
    k = min_k
    while k < 100:
        n_w = int((tot_cnt >= k).sum())
        if n_w <= max_nodes:
            break
        k += 2
    warm_items = np.nonzero(tot_cnt >= k)[0].astype(np.int32)
    item_to_node = np.full(len(tot_cnt), -1, dtype=np.int32)
    item_to_node[warm_items] = np.arange(len(warm_items), dtype=np.int32)
    log(
        f'Selected warm graph vocabulary: K_min={k} -> N_graph={len(warm_items):,} nodes (covers {100.0 * tot_cnt[warm_items].sum() / max(tot_cnt.sum(), 1):.1f}% of all 591M history touches!)'
    )
    return warm_items, item_to_node, k


def build_graph_and_train_targets(
    train_shards: List[Path],
    val_dir: Path,
    test_dir: Path,
    item_to_node: np.ndarray,
    n_graph: int,
    deep_types: List[int],
) -> Tuple[sp.csr_matrix, Dict[str, np.ndarray]]:
    t0 = time.time()
    all_dirs = list(train_shards) + [val_dir, test_dir]
    deep_lut = np.ones(16, dtype=np.float32)
    for dt in deep_types:
        if 0 <= dt < 16:
            deep_lut[dt] = 1.5

    node_eidx = np.full(n_graph, -1, dtype=np.int32)
    node_cat = np.zeros(n_graph, dtype=np.int8)
    node_tr_hcnt = np.zeros(n_graph, dtype=np.int32)

    u_aud_sum = np.zeros((n_graph, 128), dtype=np.float32)
    u_aud_w = np.zeros(n_graph, dtype=np.float32)

    r_prod_sum = np.zeros(n_graph, dtype=np.float64)
    r_prod_cnt = np.zeros(n_graph, dtype=np.int32)

    q_res_sum = np.zeros(n_graph, dtype=np.float64)
    q_w_sum = np.zeros(n_graph, dtype=np.float64)
    q_impr_cnt = np.zeros(n_graph, dtype=np.int32)

    st0 = load_split_store(train_shards[0], load_hist=False)
    dom0 = st0.get('f_dom', np.zeros(len(st0['f_feed_id']), dtype=np.float32))
    M0 = np.diff(st0['f_c_off'])
    rr0 = np.repeat(dom0 > 0.5, M0)
    pos0 = np.clip(st0['c_pos'], 0, 511)
    y0 = (st0['c_tgt'] > 0).astype(np.float64)
    p_cnt = np.bincount(pos0[~rr0], minlength=512)
    p_clk = np.bincount(pos0[~rr0], weights=y0[~rr0], minlength=512)
    pos_ctr_curve = ((p_clk + 5.0 * 0.015) / (p_cnt + 5.0)).astype(np.float32)
    rand_ctr_base = float((y0[rr0].sum() + 1.0) / max(rr0.sum() + 1.0, 1.0)) if rr0.any() else 0.015
    log(
        f'Position CTR curve ready (pos0={pos_ctr_curve[0]:.4f}, pos10={pos_ctr_curve[10]:.4f}, pos50={pos_ctr_curve[50]:.4f}, rand_base={rand_ctr_base:.4f})'
    )
    del st0

    shard_edge_keys: List[np.ndarray] = []
    shard_edge_vals: List[np.ndarray] = []
    SHIFT = np.int64(32)
    MASK32 = np.int64(0xFFFFFFFF)

    for s_idx, d in enumerate(all_dirs):
        is_train = s_idx < len(train_shards)
        st = load_split_store(d, load_hist=True, load_hitem=True)
        h_off = st['f_h_off']
        h_item = np.asarray(st['h_item'])
        h_cat = np.clip(st['h_cat'], 0, 53)
        h_typ = np.clip(st['h_typ'], 0, 15)
        h_eidx = st['h_eidx']
        n_h = len(h_item)

        hi_clip = np.clip(h_item, 0, len(item_to_node) - 1)
        h_node = np.where(h_item > 0, item_to_node[hi_clip], -1)

        bnds = h_off[1:-1]
        h_w = deep_lut[h_typ]
        k_parts, w_parts = [], []
        for d_lag in (1, 2, 3):
            if n_h <= d_lag:
                continue
            u = h_node[:-d_lag]
            v = h_node[d_lag:]
            ok = (u >= 0) & (v >= 0) & (u != v)

            for off_b in range(1, d_lag + 1):
                vb = bnds[(bnds >= off_b) & (bnds < n_h)]
                ok[vb - off_b] = False
            if not ok.any():
                continue
            uu = u[ok].astype(np.int64)
            vv = v[ok].astype(np.int64)
            a = np.minimum(uu, vv)
            b = np.maximum(uu, vv)
            key = (a << SHIFT) | b
            w = (h_w[:-d_lag][ok] * h_w[d_lag:][ok] * (1.0 / d_lag)).astype(np.float32)
            k_parts.append(key)
            w_parts.append(w)

        if k_parts:
            df_e = pl.DataFrame({'k': np.concatenate(k_parts), 'w': np.concatenate(w_parts)})
            df_e = df_e.group_by('k').agg(pl.col('w').sum())
            shard_edge_keys.append(df_e['k'].to_numpy())
            shard_edge_vals.append(df_e['w'].to_numpy())
            del df_e
        del k_parts, w_parts

        if is_train:
            vh = (h_node >= 0) & (h_eidx >= 0) & (h_cat >= 1)
            if vh.any():
                vn = h_node[vh]
                need = node_eidx[vn] < 0
                if need.any():
                    node_eidx[vn[need]] = h_eidx[vh][need]
                    node_cat[vn[need]] = h_cat[vh][need]

            hn_pos = h_node[h_node >= 0]
            if len(hn_pos) > 0:
                bc = np.bincount(hn_pos, minlength=n_graph)
                node_tr_hcnt += bc

            f_u = st['f_uemb'].astype(np.float32)
            f_un = np.linalg.norm(f_u, axis=1, keepdims=True)
            f_u_ok = f_un[:, 0] > 1e-6
            f_u_unit = np.divide(f_u, np.maximum(f_un, 1e-6))
            L_h = np.diff(h_off)
            h_fid = np.repeat(np.arange(len(L_h), dtype=np.int32), L_h)
            valid_ua = (h_node >= 0) & f_u_ok[h_fid]
            if valid_ua.any():
                idx_ua = np.nonzero(valid_ua)[0]
                for cs in range(0, len(idx_ua), 2_000_000):
                    sl = idx_ua[cs : cs + 2_000_000]
                    nn_s = h_node[sl]
                    ff_s = h_fid[sl]
                    ww_s = h_w[sl]
                    np.add.at(u_aud_sum, nn_s, f_u_unit[ff_s] * ww_s[:, None])
                    np.add.at(u_aud_w, nn_s, ww_s)

            c_item = st['c_item']
            c_eidx = st['c_eidx']
            c_cat = np.clip(st['c_cat'], 0, 53)
            c_pos = np.clip(st['c_pos'], 0, 511)
            c_tgt = (st['c_tgt'] > 0).astype(np.float64)
            c_off = st['f_c_off']
            M_c = np.diff(c_off)
            c_fid = np.repeat(np.arange(len(M_c), dtype=np.int32), M_c)
            dom = st.get('f_dom', np.zeros(len(M_c), dtype=np.float32))
            c_is_prod = dom[c_fid] < 0.2
            c_is_rand = dom[c_fid] > 0.5

            ci_clip = np.clip(c_item, 0, len(item_to_node) - 1)
            c_node = np.where(c_item > 0, item_to_node[ci_clip], -1)
            vc = (c_node >= 0) & (c_eidx >= 0) & (c_cat >= 1)
            if vc.any():
                vn = c_node[vc]
                need = node_eidx[vn] < 0
                if need.any():
                    node_eidx[vn[need]] = c_eidx[vc][need]
                    node_cat[vn[need]] = c_cat[vc][need]

            pm = (c_node >= 0) & c_is_prod
            if pm.any():
                df_p = pl.DataFrame(
                    {
                        'fid': c_fid[c_is_prod],
                        'cat': c_cat[c_is_prod],
                        'pos': c_pos[c_is_prod],
                        'node': c_node[c_is_prod],
                    }
                )
                df_p = (
                    df_p.with_columns(
                        pl.col('pos').rank(method='average').over(['fid', 'cat']).alias('rk'),
                        pl.len().over(['fid', 'cat']).alias('mc'),
                    )
                    .filter((pl.col('node') >= 0) & (pl.col('mc') >= 3))
                    .with_columns((1.0 - (pl.col('rk') - 1.0) / (pl.col('mc') - 1.0)).alias('rprod'))
                    .group_by('node')
                    .agg(pl.col('rprod').sum().alias('rs'), pl.len().alias('rc'))
                )
                rn = df_p['node'].to_numpy()
                r_prod_sum[rn] += df_p['rs'].to_numpy()
                r_prod_cnt[rn] += df_p['rc'].to_numpy()
                del df_p

            qm = c_node >= 0
            if qm.any():
                cn_q = c_node[qm]
                exp_p = np.where(c_is_rand[qm], rand_ctr_base, pos_ctr_curve[c_pos[qm]]).astype(np.float64)
                std_p = np.sqrt(np.maximum(exp_p * (1.0 - exp_p), 1e-4))
                res_q = (c_tgt[qm] - exp_p) / std_p
                w_q = np.where(c_is_rand[qm], 3.0, 1.0)
                np.add.at(q_res_sum, cn_q, res_q * w_q)
                np.add.at(q_w_sum, cn_q, w_q)
                np.add.at(q_impr_cnt, cn_q, 1)

        if (s_idx + 1) % 4 == 0 or s_idx == len(all_dirs) - 1:
            log(f'  Pass 2: {s_idx + 1}/{len(all_dirs)} splits done ({time.time() - t0:.1f}s)')

    log('Merging co-occurrence edge tables across all 18 splits (591M histories)...')
    t_m = time.time()
    half = len(shard_edge_keys) // 2
    df_a = (
        pl.DataFrame({'k': np.concatenate(shard_edge_keys[:half]), 'w': np.concatenate(shard_edge_vals[:half])})
        .group_by('k')
        .agg(pl.col('w').sum())
    )
    df_b = (
        pl.DataFrame({'k': np.concatenate(shard_edge_keys[half:]), 'w': np.concatenate(shard_edge_vals[half:])})
        .group_by('k')
        .agg(pl.col('w').sum())
    )
    del shard_edge_keys, shard_edge_vals
    gc.collect()
    df_all = pl.concat([df_a, df_b]).group_by('k').agg(pl.col('w').sum())
    del df_a, df_b
    n_raw_edges = len(df_all)

    df_all = df_all.filter(pl.col('w') >= 1.5)
    if len(df_all) > 110_000_000:
        df_all = df_all.sort('w', descending=True).head(110_000_000)
    keys = df_all['k'].to_numpy()
    vals = df_all['w'].to_numpy().astype(np.float32)
    del df_all
    gc.collect()

    u = (keys >> SHIFT).astype(np.int32)
    v = (keys & MASK32).astype(np.int32)
    del keys

    row = np.concatenate([u, v])
    col = np.concatenate([v, u])
    dat = np.concatenate([vals, vals])
    del u, v, vals
    A = sp.csr_matrix((dat, (row, col)), shape=(n_graph, n_graph), dtype=np.float32)
    del row, col, dat
    gc.collect()
    log(
        f'  Built symmetric co-occurrence CSR in {time.time() - t_m:.1f}s | raw_undir={n_raw_edges:,} -> kept_nnz={A.nnz:,}'
    )

    u_aud_norm = np.linalg.norm(u_aud_sum, axis=1, keepdims=True)
    has_uaud = (u_aud_w >= 2.0) & (u_aud_norm[:, 0] > 1e-6)
    u_aud = np.divide(u_aud_sum, np.maximum(u_aud_norm, 1e-6)).astype(np.float16)
    del u_aud_sum

    r_prod = ((r_prod_sum + 5.0 * 0.5) / (r_prod_cnt + 5.0)).astype(np.float32)
    q_ctr = (q_res_sum / (q_w_sum + 10.0)).astype(np.float32)

    targets = {
        'node_eidx': node_eidx,
        'node_cat': node_cat,
        'node_tr_hcnt': node_tr_hcnt,
        'u_aud': u_aud,
        'has_uaud': has_uaud,
        'r_prod': r_prod,
        'r_prod_cnt': r_prod_cnt,
        'q_ctr': q_ctr,
        'q_impr_cnt': q_impr_cnt,
    }
    log(
        f'Train node target coverage: valid_eidx={(node_eidx >= 0).sum():,}, has_uaud={has_uaud.sum():,}, '
        f'r_prod(>=3)={(r_prod_cnt >= 3).sum():,}, q_ctr(>=3)={(q_impr_cnt >= 3).sum():,}'
    )
    return A, targets


@torch.no_grad()
def compute_prone_gpu(
    A: sp.csr_matrix, dim: int = 64, device: torch.device = torch.device('cuda')
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute SPPMI Randomized SVD + ProNE Chebyshev Spectral Enhancement directly on H200 GPU."""
    t0 = time.time()
    N = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel().astype(np.float64)
    vol = float(deg.sum())
    log(f'Stage 4B: Building SPPMI matrix (N={N:,}, nnz={A.nnz:,}, active_nodes={(deg > 0).sum():,})...')

    row_nnz = np.diff(A.indptr)
    row_idx = np.repeat(np.arange(N, dtype=np.int32), row_nnz)
    d_i = np.maximum(deg[row_idx], 1e-9)
    d_j = np.maximum(deg[A.indices], 1e-9)
    pmi = np.log(np.maximum(A.data.astype(np.float64) * vol / (d_i * d_j), 1e-12)) - math.log(2.0)
    data = np.maximum(pmi, 0.0).astype(np.float32)
    del row_idx, d_i, d_j, pmi

    M = sp.csr_matrix((data, A.indices, A.indptr), shape=(N, N), dtype=np.float32)
    M.eliminate_zeros()
    del data

    d_m = np.asarray(M.sum(axis=1)).ravel().astype(np.float32)
    inv_sqrt = np.where(d_m > 1e-9, 1.0 / np.sqrt(np.maximum(d_m, 1e-9)), 0.0).astype(np.float32)
    D_inv = sp.diags(inv_sqrt, format='csr')
    M_norm = (D_inv @ M @ D_inv).tocsr()
    del M, D_inv
    gc.collect()
    log(f'  SPPMI normalized CSR ready: nnz={M_norm.nnz:,} ({time.time() - t0:.1f}s). Moving to H200 GPU...')

    crow = torch.from_numpy(M_norm.indptr.astype(np.int64)).to(device)
    col = torch.from_numpy(M_norm.indices.astype(np.int64)).to(device)
    val = torch.from_numpy(M_norm.data.astype(np.float32)).to(device)
    M_gpu = torch.sparse_csr_tensor(crow, col, val, size=(N, N), device=device)
    del M_norm, crow, col, val

    q = dim + 16
    torch.manual_seed(42)
    Y = torch.randn((N, q), device=device, dtype=torch.float32)
    Y = torch.sparse.mm(M_gpu, Y)
    for it in range(5):
        Q, _ = torch.linalg.qr(Y, mode='reduced')
        Y = torch.sparse.mm(M_gpu, Q)
    Q, _ = torch.linalg.qr(Y, mode='reduced')
    MQ = torch.sparse.mm(M_gpu, Q)
    B = Q.T @ MQ
    B = 0.5 * (B + B.T)
    eigvals, eigvecs = torch.linalg.eigh(B)
    order = torch.argsort(eigvals, descending=True)[:dim]
    ev = eigvals[order].clamp_min(1e-6)
    U_raw = (Q @ eigvecs[:, order]) * torch.sqrt(ev).unsqueeze(0)
    U_raw_u = F.normalize(U_raw, dim=-1)
    log(
        f'  GPU Randomized SVD done in {time.time() - t0:.1f}s | top-5 eigvals={[round(float(x), 4) for x in ev[:5].cpu()]}'
    )

    theta = 0.5
    mu = 0.2
    K_cheb = 8

    coeffs = []
    for k in range(K_cheb + 1):
        c_k = float((-1.0) ** k * ive(k, theta))
        if k == 0:
            c_k *= 1.0
        else:
            c_k *= 2.0
        coeffs.append(c_k)

    T0 = U_raw
    T1 = torch.sparse.mm(M_gpu, U_raw)
    Z_prop = float(ive(0, theta)) * T0 + 2.0 * float(ive(1, theta)) * T1
    for k in range(2, K_cheb + 1):
        T2 = 2.0 * torch.sparse.mm(M_gpu, T1) - T0
        Z_prop = Z_prop + 2.0 * float(ive(k, theta)) * T2
        T0, T1 = T1, T2

    Z_prone = F.normalize(U_raw + 0.5 * Z_prop, dim=-1)

    u_raw_np = U_raw_u.half().cpu().numpy()
    z_prone_np = Z_prone.half().cpu().numpy()
    del M_gpu, Q, MQ, Y, U_raw, U_raw_u, T0, T1, Z_prop, Z_prone
    torch.cuda.empty_cache()
    log(f'Stage 4B ProNE complete in {time.time() - t0:.1f}s! Shapes: {z_prone_np.shape}')
    return u_raw_np, z_prone_np


@torch.no_grad()
def exact_cat_knn16_gpu(
    q_pure: np.ndarray,
    q_cat: np.ndarray,
    q_valid: np.ndarray,
    q_item_ids: np.ndarray,
    bank_pure: np.ndarray,
    bank_cat: np.ndarray,
    bank_item_ids: np.ndarray,
    bank_z: np.ndarray,
    bank_uaud: np.ndarray,
    bank_rprod: np.ndarray,
    bank_qctr: np.ndarray,
    bank_cnt: np.ndarray,
    device: torch.device = torch.device('cuda'),
    tau: float = 0.08,
    chunk_q: int = 4096,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    N = len(q_cat)
    knn_z = np.zeros((N, 64), dtype=np.float16)
    knn_uaud = np.zeros((N, 128), dtype=np.float16)
    knn_rprod = np.full(N, 0.5, dtype=np.float32)
    knn_qctr = np.zeros(N, dtype=np.float32)
    knn_stats = np.zeros((N, 6), dtype=np.float32)

    for c in range(1, 54):
        b_idx = np.nonzero(bank_cat == c)[0]
        q_idx = np.nonzero(q_valid & (q_cat == c))[0]
        if len(b_idx) < 20 or len(q_idx) == 0:
            continue
        K_mat = torch.from_numpy(bank_pure[b_idx]).to(device=device, dtype=torch.float16)
        B_ids = torch.from_numpy(bank_item_ids[b_idx].astype(np.int64)).to(device)
        B_z = torch.from_numpy(bank_z[b_idx]).to(device=device, dtype=torch.float16)
        B_u = torch.from_numpy(bank_uaud[b_idx]).to(device=device, dtype=torch.float16)
        B_r = torch.from_numpy(bank_rprod[b_idx]).to(device=device, dtype=torch.float32)
        B_q = torch.from_numpy(bank_qctr[b_idx]).to(device=device, dtype=torch.float32)
        B_c = torch.from_numpy(np.log1p(bank_cnt[b_idx].astype(np.float32))).to(device)

        K_t = K_mat.T.contiguous()
        k_fetch = min(17, len(b_idx))
        for s in range(0, len(q_idx), chunk_q):
            qi = q_idx[s : s + chunk_q]
            Q_mat = torch.from_numpy(q_pure[qi]).to(device=device, dtype=torch.float16)
            Q_ids = torch.from_numpy(q_item_ids[qi].astype(np.int64)).to(device)

            sims = torch.matmul(Q_mat, K_t)
            top_v, top_i = torch.topk(sims, k=k_fetch, dim=1)

            nb_ids = B_ids[top_i]
            is_self = (Q_ids.unsqueeze(1) > 0) & (nb_ids == Q_ids.unsqueeze(1))
            top_v_masked = top_v.float().masked_fill(is_self, -1e4)

            k_use = min(16, k_fetch - 1)
            v16, ord16 = torch.topk(top_v_masked, k=k_use, dim=1)
            i16 = top_i.gather(1, ord16)

            w = torch.softmax(v16 / tau, dim=1)

            z_agg = torch.einsum('bk,bkd->bd', w, B_z[i16].float())
            z_agg = F.normalize(z_agg, dim=-1)
            u_agg = torch.einsum('bk,bkd->bd', w, B_u[i16].float())
            u_agg = F.normalize(u_agg, dim=-1)
            r_agg = (w * B_r[i16]).sum(dim=1)
            q_agg = (w * B_q[i16]).sum(dim=1)
            c_agg = (w * B_c[i16]).sum(dim=1)

            stats = torch.stack(
                [
                    v16[:, 0],
                    v16[:, min(3, k_use - 1)],
                    v16[:, k_use - 1],
                    v16.mean(dim=1),
                    v16.std(dim=1),
                    c_agg,
                ],
                dim=1,
            )

            knn_z[qi] = z_agg.half().cpu().numpy()
            knn_uaud[qi] = u_agg.half().cpu().numpy()
            knn_rprod[qi] = r_agg.cpu().numpy()
            knn_qctr[qi] = q_agg.cpu().numpy()
            knn_stats[qi] = stats.cpu().numpy()

        del K_mat, K_t, B_ids, B_z, B_u, B_r, B_q, B_c
    torch.cuda.empty_cache()
    return knn_z, knn_uaud, knn_rprod, knn_qctr, knn_stats


class FiLMSwiGLUBlock(nn.Module):
    def __init__(self, d: int, d_cond: int, drop: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.film = nn.Linear(d_cond, 2 * d)
        self.w12 = nn.Linear(d, 2 * d)
        self.w3 = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + 0.1 * gamma) + 0.1 * beta
        u, v = self.w12(h).chunk(2, dim=-1)
        return x + self.drop(self.w3(F.silu(u) * v))


class BehaviorBridgeNet(nn.Module):
    """Multi-task inductive translator T_theta: Content + kNN-16 -> (z_graph_64, u_aud_128, r_prod, q_ctr)."""

    def __init__(self, e_avibe_64: np.ndarray, d_model: int = 512, n_blocks: int = 4):
        super().__init__()
        self.register_buffer('e_avibe', torch.from_numpy(e_avibe_64.astype(np.float32)))
        self.cat_emb = nn.Embedding(54, 32)
        d_cond = 32 + 64

        self.in_norm = nn.LayerNorm(441)
        self.in_proj = nn.Linear(441, d_model)
        self.blocks = nn.ModuleList([FiLMSwiGLUBlock(d_model, d_cond, drop=0.1) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(d_model)
        self.head_z = nn.Linear(d_model, 64)
        self.head_u = nn.Linear(d_model, 128)
        self.head_r = nn.Linear(d_model, 1)
        self.head_q = nn.Linear(d_model, 1)

        self.alpha_z = nn.Parameter(torch.tensor(0.5))
        self.alpha_u = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        e_pure: torch.Tensor,
        e_reg: torch.Tensor,
        cat: torch.Tensor,
        dim6: torch.Tensor,
        knn_z: torch.Tensor,
        knn_u: torch.Tensor,
        knn_r: torch.Tensor,
        knn_q: torch.Tensor,
        knn_stats: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cond = torch.cat([self.cat_emb(cat), self.e_avibe[cat]], dim=-1)
        x = torch.cat(
            [
                e_pure,
                e_reg,
                dim6.unsqueeze(-1),
                knn_z,
                knn_u,
                knn_r.unsqueeze(-1),
                knn_q.unsqueeze(-1),
                knn_stats,
                cond,
            ],
            dim=-1,
        )
        h = self.in_proj(self.in_norm(x))
        for blk in self.blocks:
            h = blk(h, cond)
        h = self.out_norm(h)
        z_hat = F.normalize(knn_z + self.alpha_z * self.head_z(h), dim=-1)
        u_hat = F.normalize(knn_u + self.alpha_u * self.head_u(h), dim=-1)
        r_hat = knn_r + self.head_r(h).squeeze(-1)
        q_hat = knn_q + self.head_q(h).squeeze(-1)
        return z_hat, u_hat, r_hat, q_hat


def train_behavior_bridge(
    bank: Dict[str, np.ndarray],
    e_avibe_64: np.ndarray,
    device: torch.device = torch.device('cuda'),
    epochs: int = 12,
    batch_size: int = 4096,
) -> Tuple[BehaviorBridgeNet, Dict[str, float]]:
    """Train T_theta on 90% of train warm bank, early-stop on 10% held-out warm items."""
    t0 = time.time()
    N = len(bank['cat'])
    rng = np.random.default_rng(777)
    perm = rng.permutation(N)
    n_va = min(150_000, N // 10)
    va_idx = perm[:n_va]
    tr_idx = perm[n_va:]
    log(
        f'Stage 4C: Training BehaviorBridgeNet (T_theta) on {len(tr_idx):,} train warm items, {len(va_idx):,} held-out warm items...'
    )

    g_pure = torch.from_numpy(bank['e_pure']).to(device)
    g_reg = torch.from_numpy(bank['e_reg']).to(device)
    g_cat = torch.from_numpy(bank['cat'].astype(np.int64)).to(device)
    g_dim6 = torch.from_numpy(bank['dim6']).to(device)
    g_kz = torch.from_numpy(bank['knn_z']).to(device)
    g_ku = torch.from_numpy(bank['knn_uaud']).to(device)
    g_kr = torch.from_numpy(bank['knn_rprod']).to(device)
    g_kq = torch.from_numpy(bank['knn_qctr']).to(device)
    g_ks = torch.from_numpy(bank['knn_stats']).to(device)

    g_tz = torch.from_numpy(bank['z_graph']).to(device)
    g_tu = torch.from_numpy(bank['u_aud']).to(device)
    g_tr = torch.from_numpy(bank['r_prod']).to(device)
    g_tq = torch.from_numpy(bank['q_ctr']).to(device)
    g_mr = torch.from_numpy(bank['has_rprod']).to(device)
    g_mq = torch.from_numpy(bank['has_qctr']).to(device)
    g_mu = torch.from_numpy(bank['has_uaud']).to(device)
    g_w = torch.from_numpy(np.sqrt(np.log1p(bank['cnt'].astype(np.float32)))).to(device)

    model = BehaviorBridgeNet(e_avibe_64, d_model=512, n_blocks=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    steps_per_ep = math.ceil(len(tr_idx) / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=5e-5)

    tr_idx_t = torch.from_numpy(tr_idx).to(device)
    va_idx_t = torch.from_numpy(va_idx).to(device)

    best_score = -1e9
    best_state = None
    best_metrics = {}

    for ep in range(1, epochs + 1):
        model.train()
        shuf = tr_idx_t[torch.randperm(len(tr_idx_t), device=device)]
        tot_loss = 0.0
        for s in range(0, len(shuf), batch_size):
            bi = shuf[s : s + batch_size]
            ep_b = g_pure[bi].float()
            er_b = g_reg[bi].float()
            c_b = g_cat[bi]
            d6_b = g_dim6[bi]
            kz_b = g_kz[bi].float()
            ku_b = g_ku[bi].float()
            kr_b = g_kr[bi]
            kq_b = g_kq[bi]
            ks_b = g_ks[bi]

            drop_m = (torch.rand(len(bi), 1, device=device) < 0.25).float()
            kz_b = F.normalize(kz_b + drop_m * 0.15 * torch.randn_like(kz_b), dim=-1)
            ku_b = F.normalize(ku_b + drop_m * 0.15 * torch.randn_like(ku_b), dim=-1)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                zh, uh, rh, qh = model(ep_b, er_b, c_b, d6_b, kz_b, ku_b, kr_b, kq_b, ks_b)
                tz = g_tz[bi].float()
                tu = g_tu[bi].float()
                w = g_w[bi]
                w = w / w.mean().clamp_min(1e-6)

                l_z_cos = ((1.0 - (zh * tz).sum(dim=-1)) * w).mean()
                sub = min(512, len(bi))
                logits_nce = (zh[:sub] @ tz[:sub].T) / 0.12
                l_z_nce = F.cross_entropy(logits_nce, torch.arange(sub, device=device))

                mu_b = g_mu[bi]
                l_u = ((1.0 - (uh[mu_b] * tu[mu_b]).sum(dim=-1)) * w[mu_b]).mean() if mu_b.any() else zh.sum() * 0.0

                mr_b = g_mr[bi]
                mq_b = g_mq[bi]
                l_r = F.huber_loss(rh[mr_b], g_tr[bi][mr_b], delta=0.15) if mr_b.any() else zh.sum() * 0.0
                l_q = F.huber_loss(qh[mq_b], g_tq[bi][mq_b], delta=0.25) if mq_b.any() else zh.sum() * 0.0

                loss = 2.0 * l_z_cos + 0.15 * l_z_nce + 1.5 * l_u + 1.5 * l_r + 1.0 * l_q

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            tot_loss += float(loss.item())

        model.eval()
        with torch.no_grad():
            z_cos_l, kz_cos_l, u_cos_l, ku_cos_l = [], [], [], []
            r_pred_l, r_true_l, kr_l = [], [], []
            q_pred_l, q_true_l, kq_l = [], [], []
            for s in range(0, len(va_idx_t), batch_size):
                bi = va_idx_t[s : s + batch_size]
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    zh, uh, rh, qh = model(
                        g_pure[bi].float(),
                        g_reg[bi].float(),
                        g_cat[bi],
                        g_dim6[bi],
                        g_kz[bi].float(),
                        g_ku[bi].float(),
                        g_kr[bi],
                        g_kq[bi],
                        g_ks[bi],
                    )
                tz = g_tz[bi].float()
                tu = g_tu[bi].float()
                z_cos_l.append((zh.float() * tz).sum(dim=-1).cpu())
                kz_cos_l.append((g_kz[bi].float() * tz).sum(dim=-1).cpu())
                mu_b = g_mu[bi]
                if mu_b.any():
                    u_cos_l.append((uh[mu_b].float() * tu[mu_b]).sum(dim=-1).cpu())
                    ku_cos_l.append((g_ku[bi][mu_b].float() * tu[mu_b]).sum(dim=-1).cpu())
                mr_b = g_mr[bi]
                if mr_b.any():
                    r_pred_l.append(rh[mr_b].float().cpu())
                    r_true_l.append(g_tr[bi][mr_b].cpu())
                    kr_l.append(g_kr[bi][mr_b].cpu())
                mq_b = g_mq[bi]
                if mq_b.any():
                    q_pred_l.append(qh[mq_b].float().cpu())
                    q_true_l.append(g_tq[bi][mq_b].cpu())
                    kq_l.append(g_kq[bi][mq_b].cpu())

            zc = float(torch.cat(z_cos_l).mean())
            kzc = float(torch.cat(kz_cos_l).mean())
            uc = float(torch.cat(u_cos_l).mean())
            kuc = float(torch.cat(ku_cos_l).mean())
            rp, rt, krp = torch.cat(r_pred_l).numpy(), torch.cat(r_true_l).numpy(), torch.cat(kr_l).numpy()
            qp, qt, kqp = torch.cat(q_pred_l).numpy(), torch.cat(q_true_l).numpy(), torch.cat(kq_l).numpy()
            r_corr = float(np.corrcoef(rp, rt)[0, 1])
            kr_corr = float(np.corrcoef(krp, rt)[0, 1])
            q_corr = float(np.corrcoef(qp, qt)[0, 1])
            kq_corr = float(np.corrcoef(kqp, qt)[0, 1])
            score = zc + uc + 0.5 * r_corr + 0.5 * q_corr
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_metrics = {
                    'ep': ep,
                    'val_z_cos': round(zc, 4),
                    'val_knn_z_cos': round(kzc, 4),
                    'val_u_cos': round(uc, 4),
                    'val_knn_u_cos': round(kuc, 4),
                    'val_r_prod_corr': round(r_corr, 4),
                    'val_knn_r_prod_corr': round(kr_corr, 4),
                    'val_q_ctr_corr': round(q_corr, 4),
                    'val_knn_q_ctr_corr': round(kq_corr, 4),
                }
            if ep in (1, 4, 8, epochs):
                log(
                    f'  ep {ep:2d}/{epochs} loss={tot_loss / steps_per_ep:.4f} | z_cos={zc:.4f}(knn={kzc:.4f}) '
                    f'u_cos={uc:.4f}(knn={kuc:.4f}) r_corr={r_corr:.4f}(knn={kr_corr:.4f}) q_corr={q_corr:.4f}(knn={kq_corr:.4f})'
                )

    model.load_state_dict(best_state)
    model.eval()
    del g_pure, g_reg, g_cat, g_dim6, g_kz, g_ku, g_kr, g_kq, g_ks, g_tz, g_tu, g_tr, g_tq, g_mr, g_mq, g_mu, g_w
    torch.cuda.empty_cache()
    log(f'Stage 4C T_theta training complete in {time.time() - t0:.1f}s! Best: {best_metrics}')
    return model, best_metrics


@torch.no_grad()
def infer_split_bbridge_features(
    split: str,
    store: Dict[str, np.ndarray],
    emb_mm: np.memmap,
    basis: Dict[str, np.ndarray],
    best_mode: str,
    bank: Dict[str, np.ndarray],
    model: BehaviorBridgeNet,
    item_to_node: np.ndarray,
    z_graph_all: np.ndarray,
    tot_hist_cnt: np.ndarray,
    deep_types: List[int],
    device: torch.device = torch.device('cuda'),
) -> Tuple[np.ndarray, List[str]]:
    t0 = time.time()
    c_off = store['f_c_off']
    h_off = store['f_h_off']
    c_item = store['c_item']
    h_item = np.asarray(store['h_item'])
    c_eidx = store['c_eidx']
    h_eidx = store['h_eidx']
    c_cat = np.clip(store['c_cat'], 0, 53)
    h_cat = np.clip(store['h_cat'], 0, 53)
    h_typ = np.clip(store['h_typ'], 0, 15)
    n_c = len(c_cat)
    n_f = len(c_off) - 1

    log(f'Stage 4D: Running BehaviorBridge inference for split={split} ({n_f:,} feeds, {n_c:,} cands)...')

    all_eidx = np.concatenate([c_eidx, h_eidx])
    all_cat = np.concatenate([c_cat, h_cat])
    all_item = np.concatenate([c_item, h_item])
    valid_row = (all_eidx >= 0) & (all_cat >= 1)

    df_u = pl.DataFrame({'eidx': all_eidx[valid_row], 'cat': all_cat[valid_row], 'item': all_item[valid_row]}).unique(
        maintain_order=False
    )
    u_eidx = df_u['eidx'].to_numpy()
    u_cat = df_u['cat'].to_numpy()
    u_item = df_u['item'].to_numpy()
    n_u = len(u_eidx)
    log(f'  Unique valid (eidx, cat, item) tuples in {split}: {n_u:,}')

    df_u_idx = df_u.with_row_index('uid')
    df_all = pl.DataFrame({'eidx': all_eidx, 'cat': all_cat, 'item': all_item}).join(
        df_u_idx, on=['eidx', 'cat', 'item'], how='left'
    )
    uid_all = df_all['uid'].fill_null(-1).to_numpy().astype(np.int32)
    c_uid = uid_all[:n_c]
    h_uid = uid_all[n_c:]
    del df_u, df_u_idx, df_all, uid_all

    u_emb, u_val = fetch_unit_emb(emb_mm, u_eidx)
    u_pure = transform_embeddings(u_emb, u_val, u_cat, basis, mode=best_mode).astype(np.float16)
    Qr16 = basis['Q_reg'][:, :16]
    u_ec = np.where(u_val[:, None], u_emb - basis['cat_means'][u_cat], 0.0)
    u_reg = (u_ec @ Qr16).astype(np.float16)
    u_dim6 = np.where(u_val, u_emb[:, 6], 0.0).astype(np.float32)
    del u_emb, u_ec

    kz, ku, kr, kq, kstats = exact_cat_knn16_gpu(
        u_pure,
        u_cat,
        u_val,
        u_item,
        bank['e_pure'],
        bank['cat'],
        bank['item_id'],
        bank['z_graph'],
        bank['u_aud'],
        bank['r_prod'],
        bank['q_ctr'],
        bank['cnt'],
        device=device,
    )

    z_hat = np.zeros((n_u, 64), dtype=np.float32)
    u_hat = np.zeros((n_u, 128), dtype=np.float32)
    r_hat = np.full(n_u, 0.5, dtype=np.float32)
    q_hat = np.zeros(n_u, dtype=np.float32)
    bs = 8192
    for s in range(0, n_u, bs):
        e = min(s + bs, n_u)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            zh, uh, rh, qh = model(
                torch.from_numpy(u_pure[s:e]).to(device=device, dtype=torch.float32),
                torch.from_numpy(u_reg[s:e]).to(device=device, dtype=torch.float32),
                torch.from_numpy(u_cat[s:e].astype(np.int64)).to(device),
                torch.from_numpy(u_dim6[s:e]).to(device),
                torch.from_numpy(kz[s:e]).to(device=device, dtype=torch.float32),
                torch.from_numpy(ku[s:e]).to(device=device, dtype=torch.float32),
                torch.from_numpy(kr[s:e]).to(device),
                torch.from_numpy(kq[s:e]).to(device),
                torch.from_numpy(kstats[s:e]).to(device),
            )
        z_hat[s:e] = zh.float().cpu().numpy()
        u_hat[s:e] = uh.float().cpu().numpy()
        r_hat[s:e] = rh.float().cpu().numpy()
        q_hat[s:e] = qh.float().cpu().numpy()
    z_hat[~u_val] = 0.0
    u_hat[~u_val] = 0.0

    ui_clip = np.clip(u_item, 0, len(item_to_node) - 1)
    u_node = np.where(u_item > 0, item_to_node[ui_clip], -1)
    z_hyb = z_hat.copy()
    in_g = u_node >= 0
    if in_g.any():
        zg = z_graph_all[u_node[in_g]].astype(np.float32)
        zg_ok = np.linalg.norm(zg, axis=1) > 1e-4
        idx_ig = np.nonzero(in_g)[0][zg_ok]
        z_hyb[idx_ig] = zg[zg_ok]

    u_f = store['f_uemb'].astype(np.float32)
    u_fn = np.linalg.norm(u_f, axis=1, keepdims=True)
    u_f_unit = np.divide(u_f, np.maximum(u_fn, 1e-6))

    ci_clip = np.clip(c_item, 0, len(tot_hist_cnt) - 1)
    c_gcnt = np.where(c_item > 0, tot_hist_cnt[ci_clip], 0).astype(np.float32)

    feat_names = [
        'bb_ind_hist_max',
        'bb_ind_hist_top3',
        'bb_ind_hist_decay',
        'bb_ind_hist_samecat_max',
        'bb_ind_hist_deep_max',
        'bb_ind_hist_max_catz',
        'bb_hyb_hist_max',
        'bb_hyb_hist_decay',
        'bb_hyb_hist_samecat_max',
        'bb_ind_cand_mean_cos',
        'bb_ind_samecat_mean_cos',
        'bb_u_aud_cos',
        'bb_u_aud_cos_catz',
        'bb_u_aud_knn_cos',
        'bb_r_prod_hat',
        'bb_r_prod_hat_catz',
        'bb_r_prod_knn',
        'bb_q_ctr_hat',
        'bb_q_ctr_hat_catz',
        'bb_q_ctr_knn',
        'bb_knn_sim1',
        'bb_knn_sim_mean',
        'bb_knn_sim_gap',
        'bb_log1p_graph_cnt',
    ]
    X = np.zeros((n_c, len(feat_names)), dtype=np.float32)
    X[:, 23] = np.log1p(c_gcnt)

    cv_all = c_uid >= 0
    X[cv_all, 14] = r_hat[c_uid[cv_all]]
    X[cv_all, 16] = kr[c_uid[cv_all]]
    X[cv_all, 17] = q_hat[c_uid[cv_all]]
    X[cv_all, 19] = kq[c_uid[cv_all]]
    X[cv_all, 20] = kstats[c_uid[cv_all], 0]
    X[cv_all, 21] = kstats[c_uid[cv_all], 3]
    X[cv_all, 22] = kstats[c_uid[cv_all], 0] - kstats[c_uid[cv_all], 2]

    decay_w = np.exp(-np.arange(256, dtype=np.float32) / 16.0)
    deep_set = np.zeros(16, dtype=bool)
    for dt in deep_types:
        if 0 <= dt < 16:
            deep_set[dt] = True

    ku_f32 = ku.astype(np.float32)

    for f in range(n_f):
        ca, cb = int(c_off[f]), int(c_off[f + 1])
        ha, hb = int(h_off[f]), int(h_off[f + 1])
        if cb <= ca:
            continue
        cu = c_uid[ca:cb]
        cv_idx = np.nonzero(cu >= 0)[0]
        cc_all = c_cat[ca:cb]
        if len(cv_idx) > 0:
            cu_v = cu[cv_idx]
            Zc_ind = z_hat[cu_v]
            Zc_hyb = z_hyb[cu_v]

            uf = u_f_unit[f]
            X[ca + cv_idx, 11] = u_hat[cu_v] @ uf
            X[ca + cv_idx, 13] = ku_f32[cu_v] @ uf

            if len(cv_idx) > 1:
                CC = Zc_ind @ Zc_ind.T
                np.fill_diagonal(CC, 0.0)
                X[ca + cv_idx, 9] = CC.sum(axis=1) / (len(cv_idx) - 1)
                cc_v = cc_all[cv_idx]
                for cc in np.unique(cc_v):
                    loc = np.nonzero(cc_v == cc)[0]
                    if len(loc) >= 2:
                        sub = CC[np.ix_(loc, loc)]
                        X[ca + cv_idx[loc], 10] = sub.sum(axis=1) / (len(loc) - 1)

            if hb > ha:
                hu = h_uid[ha:hb]
                hv_idx = np.nonzero(hu >= 0)[0]
                if len(hv_idx) > 0:
                    hu_v = hu[hv_idx]
                    Zh = z_hyb[hu_v]
                    hc_v = h_cat[ha + hv_idx]
                    ht_v = h_typ[ha + hv_idx]
                    w = decay_w[hv_idx]
                    w_n = w / w.sum()

                    S_ind = Zc_ind @ Zh.T
                    S_hyb = Zc_hyb @ Zh.T

                    X[ca + cv_idx, 0] = S_ind.max(axis=1)
                    X[ca + cv_idx, 1] = (
                        np.partition(S_ind, -3, axis=1)[:, -3:].mean(axis=1)
                        if S_ind.shape[1] >= 3
                        else S_ind.mean(axis=1)
                    )
                    X[ca + cv_idx, 2] = S_ind @ w_n
                    X[ca + cv_idx, 6] = S_hyb.max(axis=1)
                    X[ca + cv_idx, 7] = S_hyb @ w_n

                    dm = deep_set[ht_v]
                    if dm.any():
                        X[ca + cv_idx, 4] = S_ind[:, dm].max(axis=1)

                    cc_v = cc_all[cv_idx]
                    sc_m = cc_v[:, None] == hc_v[None, :]
                    has_sc = sc_m.any(axis=1)
                    if has_sc.any():
                        X[ca + cv_idx[has_sc], 3] = np.where(sc_m[has_sc], S_ind[has_sc], -2.0).max(axis=1)
                        X[ca + cv_idx[has_sc], 8] = np.where(sc_m[has_sc], S_hyb[has_sc], -2.0).max(axis=1)

        for cc in np.unique(cc_all):
            loc = np.nonzero(cc_all == cc)[0]
            if len(loc) >= 2:
                for src_c, dst_c in [(0, 5), (11, 12), (14, 15), (17, 18)]:
                    vv = X[ca + loc, src_c]
                    sd = float(vv.std())
                    if sd > 1e-6:
                        X[ca + loc, dst_c] = (vv - vv.mean()) / sd

    log(f'  Built M4 BehaviorBridge features for {split} in {time.time() - t0:.1f}s | shape={X.shape}')
    return X, feat_names


def main() -> None:
    t_start = time.time()
    out_dir = OUT_ROOT / 'behavior_bridge'
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    basis = dict(np.load(OUT_ROOT / 'disentangle' / 'disentangle_basis.npz'))
    best_mode = str(basis['best_mode'].item()) if 'best_mode' in basis else 'raw_r16'
    e_avibe_64 = np.load(OUT_ROOT / 'avibe' / 'E_avibe_64.npy')
    events = json.loads((OUT_ROOT / 'taxonomy' / 'events_10_decoded.json').read_text())
    deep_types = [int(k) for k, v in events.items() if v.get('is_deep', False)]
    log(f'BehaviorBridge starting | best_mode={best_mode} | deep_types={deep_types} | device={device}')

    train_shards = list_train_shards()
    val_dir = STORE_ROOT / 'val'
    test_dir = STORE_ROOT / 'test'

    tot_cnt, tr_cnt, max_id = count_all_history_items(train_shards, val_dir, test_dir)
    warm_items, item_to_node, k_min = select_warm_vocab(tot_cnt, max_nodes=3_200_000, min_k=6)
    A, targets = build_graph_and_train_targets(
        train_shards, val_dir, test_dir, item_to_node, len(warm_items), deep_types
    )

    u_raw, z_prone = compute_prone_gpu(A, dim=64, device=device)
    del A
    gc.collect()

    val_store = load_split_store(val_dir, load_hist=True, load_hitem=True)
    c_off = val_store['f_c_off']
    h_off = val_store['f_h_off']
    tgt = val_store['c_tgt']
    c_cat = val_store['c_cat']
    c_n_va = np.where(val_store['c_item'] > 0, item_to_node[np.clip(val_store['c_item'], 0, max_id)], -1)
    h_n_va = np.where(
        np.asarray(val_store['h_item']) > 0, item_to_node[np.clip(np.asarray(val_store['h_item']), 0, max_id)], -1
    )

    def eval_warm_graph(Z_f16: np.ndarray) -> Tuple[float, float]:
        s_max = np.full(len(c_n_va), -2.0, dtype=np.float32)
        for f in range(len(c_off) - 1):
            ca, cb = int(c_off[f]), int(c_off[f + 1])
            ha, hb = int(h_off[f]), int(h_off[f + 1])
            cn = c_n_va[ca:cb]
            hn = h_n_va[ha:hb]
            cm = cn >= 0
            hm = hn >= 0
            if cm.any() and hm.any():
                S = Z_f16[cn[cm]].astype(np.float32) @ Z_f16[hn[hm]].astype(np.float32).T
                s_max[ca + np.nonzero(cm)[0]] = S.max(axis=1)
        m = s_max > -1.5
        return within_feed_auc(s_max, tgt, c_off, mask=m)[0], within_feed_cat_auc(s_max, tgt, c_cat, c_off, mask=m)[0]

    wf_raw, wc_raw = eval_warm_graph(u_raw)
    wf_pro, wc_pro = eval_warm_graph(z_prone)
    log(
        f'Stage 4B Warm Graph VAL Check: SVD_raw wf={wf_raw:.5f} wcat={wc_raw:.5f} | ProNE wf={wf_pro:.5f} wcat={wc_pro:.5f}'
    )
    if wc_pro >= wc_raw:
        z_graph_all = z_prone
        chosen_graph = 'ProNE'
    else:
        z_graph_all = u_raw
        chosen_graph = 'SVD_raw'
    del u_raw, z_prone
    gc.collect()

    z_norm_ok = np.linalg.norm(z_graph_all.astype(np.float32), axis=1) > 1e-4
    bank_mask = (
        (targets['node_eidx'] >= 0)
        & (targets['node_cat'] >= 1)
        & (targets['node_cat'] <= 53)
        & (targets['node_tr_hcnt'] >= 3)
        & z_norm_ok
    )
    bank_nodes = np.nonzero(bank_mask)[0]
    log(f'Train warm kNN bank size: {len(bank_nodes):,} items (out of {len(warm_items):,} graph nodes)')

    emb_tr = open_embeddings('train')
    b_eidx = targets['node_eidx'][bank_nodes]
    b_cat = targets['node_cat'][bank_nodes]
    b_u, b_val = fetch_unit_emb(emb_tr, b_eidx)

    bank_nodes = bank_nodes[b_val]
    b_u = b_u[b_val]
    b_cat = b_cat[b_val]
    b_val_true = np.ones(len(bank_nodes), dtype=bool)
    b_pure = transform_embeddings(b_u, b_val_true, b_cat, basis, mode=best_mode).astype(np.float16)
    Qr16 = basis['Q_reg'][:, :16]
    b_ec = b_u - basis['cat_means'][b_cat]
    b_reg = (b_ec @ Qr16).astype(np.float16)
    b_dim6 = b_u[:, 6].astype(np.float32)
    del b_u, b_ec
    gc.collect()

    bank = {
        'item_id': warm_items[bank_nodes],
        'cat': b_cat,
        'e_pure': b_pure,
        'e_reg': b_reg,
        'dim6': b_dim6,
        'z_graph': z_graph_all[bank_nodes],
        'u_aud': targets['u_aud'][bank_nodes],
        'has_uaud': targets['has_uaud'][bank_nodes],
        'r_prod': targets['r_prod'][bank_nodes],
        'has_rprod': targets['r_prod_cnt'][bank_nodes] >= 3,
        'q_ctr': targets['q_ctr'][bank_nodes],
        'has_qctr': targets['q_impr_cnt'][bank_nodes] >= 3,
        'cnt': targets['node_tr_hcnt'][bank_nodes],
    }

    log('Computing exact within-category GPU kNN-16 (self-excluded!) for train warm bank...')
    t_k = time.time()
    kz, ku, kr, kq, kstats = exact_cat_knn16_gpu(
        bank['e_pure'],
        bank['cat'],
        b_val_true,
        bank['item_id'],
        bank['e_pure'],
        bank['cat'],
        bank['item_id'],
        bank['z_graph'],
        bank['u_aud'],
        bank['r_prod'],
        bank['q_ctr'],
        bank['cnt'],
        device=device,
    )
    bank['knn_z'] = kz
    bank['knn_uaud'] = ku
    bank['knn_rprod'] = kr
    bank['knn_qctr'] = kq
    bank['knn_stats'] = kstats
    log(f'  Bank exact GPU kNN-16 complete in {time.time() - t_k:.1f}s!')

    model, train_metrics = train_behavior_bridge(bank, e_avibe_64, device=device, epochs=12, batch_size=4096)
    torch.save(
        {
            'state_dict': model.state_dict(),
            'best_mode': best_mode,
            'k_min': k_min,
            'chosen_graph': chosen_graph,
            'train_metrics': train_metrics,
        },
        out_dir / 'bbridge_model.pt',
    )

    np.savez(
        out_dir / 'warm_bank_compact.npz',
        item_id=bank['item_id'],
        cat=bank['cat'],
        e_pure=bank['e_pure'],
        z_graph=bank['z_graph'],
        u_aud=bank['u_aud'],
        r_prod=bank['r_prod'],
        q_ctr=bank['q_ctr'],
        cnt=bank['cnt'],
    )

    emb_va = open_embeddings('val')
    X_val, feat_names = infer_split_bbridge_features(
        'val',
        val_store,
        emb_va,
        basis,
        best_mode,
        bank,
        model,
        item_to_node,
        z_graph_all,
        tot_cnt,
        deep_types,
        device=device,
    )
    np.save(out_dir / 'prism_m4_bbridge_val.npy', X_val)
    (out_dir / 'feature_names.json').write_text(json.dumps(feat_names, indent=2))

    log('Running Strict Cold-Item Audit on VAL (computing exact train-cold mask)...')
    cold_masks = build_cold_mask(val_store['c_item'], train_shards, cache_path=OUT_ROOT / 'val_cold_mask.npz')
    zero_any_hist = X_val[:, 23] == 0.0
    segments = {
        'ALL': np.ones(len(tgt), dtype=bool),
        'WARM_in_train': ~cold_masks['cold_strict'],
        'COLD_unseen_in_train': cold_masks['cold_strict'],
        'COLD_zero_any_history': cold_masks['cold_strict'] & zero_any_hist,
    }

    X_m1_val = np.load(OUT_ROOT / 'disentangle' / 'prism_m1_disentangle_val.npy', mmap_mode='r')
    raw_hist_max = X_m1_val[:, 0] - X_m1_val[:, 6]
    pure_hist_max = X_m1_val[:, 0]

    seg_audit = {}
    for seg_name, sm in segments.items():
        res_s = {'rows': int(sm.sum()), 'row_pct': round(100.0 * float(sm.mean()), 2)}
        for nm, arr in [
            ('baseline_raw128_hist_max', raw_hist_max),
            ('m1_pure_hist_max', pure_hist_max),
            ('bb_ind_hist_max', X_val[:, 0]),
            ('bb_ind_hist_decay', X_val[:, 2]),
            ('bb_hyb_hist_max', X_val[:, 6]),
            ('bb_u_aud_cos', X_val[:, 11]),
            ('bb_r_prod_hat', X_val[:, 14]),
            ('bb_q_ctr_hat', X_val[:, 17]),
            ('bb_knn_sim1', X_val[:, 20]),
        ]:
            wf_a, _ = within_feed_auc(arr, tgt, c_off, mask=sm)
            wc_a, _ = within_feed_cat_auc(arr, tgt, c_cat, c_off, mask=sm)
            res_s[nm] = {'wf_auc': round(wf_a, 5), 'wcat_auc': round(wc_a, 5)}
        seg_audit[seg_name] = res_s
        log(
            f'  [{seg_name:22s}] rows={res_s["rows"]:,} ({res_s["row_pct"]}%) | wcat_AUC: '
            f'raw128={res_s["baseline_raw128_hist_max"]["wcat_auc"]:.5f} pure={res_s["m1_pure_hist_max"]["wcat_auc"]:.5f} '
            f'| bb_ind={res_s["bb_ind_hist_max"]["wcat_auc"]:.5f} bb_hyb={res_s["bb_hyb_hist_max"]["wcat_auc"]:.5f} '
            f'u_aud={res_s["bb_u_aud_cos"]["wcat_auc"]:.5f} r_prod={res_s["bb_r_prod_hat"]["wcat_auc"]:.5f} q_ctr={res_s["bb_q_ctr_hat"]["wcat_auc"]:.5f}'
        )

    ndcg_raw, _ = exact_feed_ndcg(raw_hist_max, tgt, c_off)
    ndcg_pure, _ = exact_feed_ndcg(pure_hist_max, tgt, c_off)
    ndcg_bb_ind, _ = exact_feed_ndcg(X_val[:, 0], tgt, c_off)
    ndcg_bb_hyb, _ = exact_feed_ndcg(X_val[:, 6], tgt, c_off)

    combo = (
        (pure_hist_max - pure_hist_max.mean()) / max(float(pure_hist_max.std()), 1e-6)
        + 0.7 * (X_val[:, 6] - X_val[:, 6].mean()) / max(float(X_val[:, 6].std()), 1e-6)
        + 0.5 * (X_val[:, 11] - X_val[:, 11].mean()) / max(float(X_val[:, 11].std()), 1e-6)
        + 0.5 * (X_val[:, 14] - X_val[:, 14].mean()) / max(float(X_val[:, 14].std()), 1e-6)
        + 0.4 * (X_val[:, 17] - X_val[:, 17].mean()) / max(float(X_val[:, 17].std()), 1e-6)
    )
    ndcg_combo, _ = exact_feed_ndcg(combo, tgt, c_off)
    log(
        f'VAL NDCG check: raw128={ndcg_raw:.5f} | pure={ndcg_pure:.5f} | bb_ind={ndcg_bb_ind:.5f} | bb_hyb={ndcg_bb_hyb:.5f} | 5-signal combo={ndcg_combo:.5f}'
    )

    test_store = load_split_store(test_dir, load_hist=True, load_hitem=True)
    emb_te = open_embeddings('test')
    X_test, _ = infer_split_bbridge_features(
        'test',
        test_store,
        emb_te,
        basis,
        best_mode,
        bank,
        model,
        item_to_node,
        z_graph_all,
        tot_cnt,
        deep_types,
        device=device,
    )
    np.save(out_dir / 'prism_m4_bbridge_test.npy', X_test)

    audit = {
        'k_min': k_min,
        'n_graph_nodes': int(len(warm_items)),
        'n_train_bank': int(len(bank['item_id'])),
        'chosen_graph': chosen_graph,
        'warm_graph_val_svd_raw': {'wf_auc': round(wf_raw, 5), 'wcat_auc': round(wc_raw, 5)},
        'warm_graph_val_prone': {'wf_auc': round(wf_pro, 5), 'wcat_auc': round(wc_pro, 5)},
        't_theta_train_metrics': train_metrics,
        'val_segment_audit': seg_audit,
        'val_ndcg_summary': {
            'raw128_hist_max': round(ndcg_raw, 5),
            'm1_pure_hist_max': round(ndcg_pure, 5),
            'bb_ind_hist_max': round(ndcg_bb_ind, 5),
            'bb_hyb_hist_max': round(ndcg_bb_hyb, 5),
            'five_signal_combo': round(ndcg_combo, 5),
        },
        'total_elapsed_sec': round(time.time() - t_start, 1),
    }
    (out_dir / 'm4_audit.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False))
    log(f'Module 4 BehaviorBridge complete in {audit["total_elapsed_sec"]}s! Uploading to Google Drive...')
    upload_to_gdrive(out_dir, 'behavior_bridge')


if __name__ == '__main__':
    main()
