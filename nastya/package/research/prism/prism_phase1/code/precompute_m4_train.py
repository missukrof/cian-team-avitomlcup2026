from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import polars as pl
import torch


PHASE0_SRC = Path('runs/prism_phase0/src')
if str(PHASE0_SRC) not in sys.path:
    sys.path.insert(0, str(PHASE0_SRC))

from common import (
    OUT_ROOT as P0_OUT,
    STORE_ROOT,
    fetch_unit_emb,
    list_train_shards,
    load_split_store,
    log,
    open_embeddings,
)
from module1_disentangle import transform_embeddings
from module4_behavior_bridge import BehaviorBridgeNet, exact_cat_knn16_gpu

CACHE_ROOT = Path('runs/prism_phase1/cache')


@torch.no_grad()
def aggregate_shard_bbridge_gpu(
    c_off: np.ndarray,
    h_off: np.ndarray,
    c_uid: np.ndarray,
    h_uid: np.ndarray,
    c_cat: np.ndarray,
    h_cat: np.ndarray,
    h_typ: np.ndarray,
    c_gcnt: np.ndarray,
    u_f_unit: np.ndarray,
    z_hat: np.ndarray,
    z_hyb: np.ndarray,
    u_hat: np.ndarray,
    ku_f16: np.ndarray,
    r_hat: np.ndarray,
    kr: np.ndarray,
    q_hat: np.ndarray,
    kq: np.ndarray,
    kstats: np.ndarray,
    deep_types: List[int],
    device: torch.device,
    batch_feeds: int = 512,
) -> np.ndarray:
    """Fast GPU-batched 24D BehaviorBridge feature aggregation matching module4_behavior_bridge.py exactly."""
    n_c = len(c_cat)
    n_f = len(c_off) - 1
    X = np.zeros((n_c, 24), dtype=np.float16)

    X[:, 23] = np.log1p(c_gcnt.astype(np.float32)).astype(np.float16)
    cv_all = c_uid >= 0
    cu_ok = c_uid[cv_all]
    X[cv_all, 14] = r_hat[cu_ok].astype(np.float16)
    X[cv_all, 16] = kr[cu_ok].astype(np.float16)
    X[cv_all, 17] = q_hat[cu_ok].astype(np.float16)
    X[cv_all, 19] = kq[cu_ok].astype(np.float16)
    X[cv_all, 20] = kstats[cu_ok, 0].astype(np.float16)
    X[cv_all, 21] = kstats[cu_ok, 3].astype(np.float16)
    X[cv_all, 22] = (kstats[cu_ok, 0] - kstats[cu_ok, 2]).astype(np.float16)

    M_arr = np.diff(c_off)
    H_arr = np.diff(h_off)
    order = np.argsort(M_arr * 2 + H_arr, kind='mergesort')

    n_u = len(z_hat)
    g_zhat = torch.zeros((n_u + 1, 64), dtype=torch.float16, device=device)
    g_zhat[1:].copy_(torch.from_numpy(z_hat))
    g_zhyb = torch.zeros((n_u + 1, 64), dtype=torch.float16, device=device)
    g_zhyb[1:].copy_(torch.from_numpy(z_hyb))
    g_uhat = torch.zeros((n_u + 1, 128), dtype=torch.float16, device=device)
    g_uhat[1:].copy_(torch.from_numpy(u_hat))
    g_ku = torch.zeros((n_u + 1, 128), dtype=torch.float16, device=device)
    g_ku[1:].copy_(torch.from_numpy(ku_f16))
    g_rhat = torch.zeros(n_u + 1, dtype=torch.float32, device=device)
    g_rhat[1:].copy_(torch.from_numpy(r_hat))
    g_qhat = torch.zeros(n_u + 1, dtype=torch.float32, device=device)
    g_qhat[1:].copy_(torch.from_numpy(q_hat))

    decay_w = torch.exp(-torch.arange(256, dtype=torch.float32, device=device) / 16.0)
    deep_lut = torch.zeros(16, dtype=torch.bool, device=device)
    for dt in deep_types:
        if 0 <= dt < 16:
            deep_lut[dt] = True

    for s in range(0, n_f, batch_feeds):
        bf = order[s : s + batch_feeds]
        B = len(bf)
        ca_b = c_off[bf]
        cb_b = c_off[bf + 1]
        ha_b = h_off[bf]
        hb_b = h_off[bf + 1]
        m_max = int(np.max(cb_b - ca_b))
        h_max = int(np.max(hb_b - ha_b))
        if m_max == 0:
            continue

        cu_pad = np.zeros((B, m_max), dtype=np.int64)
        cc_pad = np.zeros((B, m_max), dtype=np.int64)
        cm_pad = np.zeros((B, m_max), dtype=bool)
        for i in range(B):
            L = int(cb_b[i] - ca_b[i])
            if L > 0:
                cu_pad[i, :L] = c_uid[ca_b[i] : cb_b[i]] + 1
                cc_pad[i, :L] = c_cat[ca_b[i] : cb_b[i]]
                cm_pad[i, :L] = True

        cu_t = torch.from_numpy(cu_pad).to(device)
        cc_t = torch.from_numpy(cc_pad).to(device)
        cm_t = torch.from_numpy(cm_pad).to(device)
        cv_t = (cu_t > 0) & cm_t
        uf_t = torch.from_numpy(u_f_unit[bf]).to(device=device, dtype=torch.float16)

        Zc_ind = g_zhat[cu_t]
        Zc_hyb = g_zhyb[cu_t]
        Uc_hat = g_uhat[cu_t]
        Uc_knn = g_ku[cu_t]

        out_b = torch.zeros((B, m_max, 14), dtype=torch.float32, device=device)

        out_b = torch.zeros((B, m_max, 16), dtype=torch.float32, device=device)

        u_aud_cos = torch.bmm(Uc_hat, uf_t.unsqueeze(-1)).squeeze(-1).float() * cv_t.float()
        u_knn_cos = torch.bmm(Uc_knn, uf_t.unsqueeze(-1)).squeeze(-1).float() * cv_t.float()
        out_b[:, :, 11] = u_aud_cos
        out_b[:, :, 13] = u_knn_cos

        if m_max > 1:
            CC = torch.bmm(Zc_ind, Zc_ind.transpose(1, 2)).float()
            eye = torch.eye(m_max, dtype=torch.bool, device=device).unsqueeze(0)
            ok_pair = cv_t.unsqueeze(2) & cv_t.unsqueeze(1) & (~eye)
            cnt_all = ok_pair.sum(dim=2).clamp_min(1).float()
            out_b[:, :, 9] = (CC * ok_pair.float()).sum(dim=2) / cnt_all * cv_t.float()
            sc_pair = ok_pair & (cc_t.unsqueeze(2) == cc_t.unsqueeze(1))
            cnt_sc = sc_pair.sum(dim=2)
            out_b[:, :, 10] = torch.where(
                cnt_sc > 0, (CC * sc_pair.float()).sum(dim=2) / cnt_sc.clamp_min(1).float(), 0.0
            )

        if h_max > 0:
            h_use = min(h_max, 256)
            hu_pad = np.zeros((B, h_use), dtype=np.int64)
            hc_pad = np.zeros((B, h_use), dtype=np.int64)
            ht_pad = np.zeros((B, h_use), dtype=np.int64)
            for i in range(B):
                L = min(int(hb_b[i] - ha_b[i]), h_use)
                if L > 0:
                    hu_pad[i, :L] = h_uid[ha_b[i] : ha_b[i] + L] + 1
                    hc_pad[i, :L] = h_cat[ha_b[i] : ha_b[i] + L]
                    ht_pad[i, :L] = h_typ[ha_b[i] : ha_b[i] + L]
            hu_t = torch.from_numpy(hu_pad).to(device)
            hc_t = torch.from_numpy(hc_pad).to(device)
            ht_t = torch.from_numpy(ht_pad).to(device)
            hv_t = hu_t > 0
            Zh = g_zhyb[hu_t]

            S_ind = torch.bmm(Zc_ind, Zh.transpose(1, 2)).float()
            S_hyb = torch.bmm(Zc_hyb, Zh.transpose(1, 2)).float()

            hv_m = hv_t.unsqueeze(1)
            has_h = hv_t.any(dim=1, keepdim=True) & cv_t

            S_ind_m = S_ind.masked_fill(~hv_m, -2.0)
            S_hyb_m = S_hyb.masked_fill(~hv_m, -2.0)
            out_b[:, :, 0] = torch.where(has_h, S_ind_m.max(dim=2).values, 0.0)
            out_b[:, :, 6] = torch.where(has_h, S_hyb_m.max(dim=2).values, 0.0)

            k3 = min(3, h_use)
            top3 = S_ind_m.topk(k3, dim=2).values
            top3_ok = top3 > -1.5
            out_b[:, :, 1] = torch.where(
                has_h,
                (top3 * top3_ok.float()).sum(dim=2) / top3_ok.sum(dim=2).clamp_min(1).float(),
                0.0,
            )

            w = decay_w[:h_use].unsqueeze(0) * hv_t.float()
            w_n = w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)
            out_b[:, :, 2] = torch.bmm(S_ind * hv_m.float(), w_n.unsqueeze(-1)).squeeze(-1) * has_h.float()
            out_b[:, :, 7] = torch.bmm(S_hyb * hv_m.float(), w_n.unsqueeze(-1)).squeeze(-1) * has_h.float()

            dm = (hv_t & deep_lut[ht_t.clamp(0, 15)]).unsqueeze(1)
            has_d = dm.any(dim=2) & cv_t
            out_b[:, :, 4] = torch.where(has_d, S_ind.masked_fill(~dm, -2.0).max(dim=2).values, 0.0)

            sc_m = hv_m & (cc_t.unsqueeze(2) == hc_t.unsqueeze(1))
            has_sc = sc_m.any(dim=2) & cv_t
            out_b[:, :, 3] = torch.where(has_sc, S_ind.masked_fill(~sc_m, -2.0).max(dim=2).values, 0.0)
            out_b[:, :, 8] = torch.where(has_sc, S_hyb.masked_fill(~sc_m, -2.0).max(dim=2).values, 0.0)

        same_c = (cc_t.unsqueeze(2) == cc_t.unsqueeze(1)) & cm_t.unsqueeze(2) & cm_t.unsqueeze(1)
        cnt_c = same_c.sum(dim=2).float()
        sc_f = same_c.float()
        r_vals = g_rhat[cu_t]
        q_vals = g_qhat[cu_t]
        for vals, dst in [(out_b[:, :, 0], 5), (out_b[:, :, 11], 12), (r_vals, 14), (q_vals, 15)]:
            mu = torch.bmm(sc_f, vals.unsqueeze(-1)).squeeze(-1) / cnt_c.clamp_min(1.0)
            diff2 = (vals.unsqueeze(1) - mu.unsqueeze(2)) ** 2
            var = (diff2 * sc_f).sum(dim=2) / cnt_c.clamp_min(1.0)
            sd = var.clamp_min(0.0).sqrt()
            out_b[:, :, dst] = torch.where((cnt_c >= 2.0) & (sd > 1e-5), (vals - mu) / sd.clamp_min(1e-5), 0.0)

        out_np = out_b.half().cpu().numpy()
        for i in range(B):
            L = int(cb_b[i] - ca_b[i])
            if L > 0:
                a, b = int(ca_b[i]), int(cb_b[i])
                X[a:b, 0:14] = out_np[i, :L, 0:14]
                X[a:b, 15] = out_np[i, :L, 14]
                X[a:b, 18] = out_np[i, :L, 15]

    del g_zhat, g_zhyb, g_uhat, g_ku, g_rhat, g_qhat
    torch.cuda.empty_cache()
    return X


def main() -> None:
    t_all = time.time()
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda')

    for sp in ('val', 'test'):
        dst = CACHE_ROOT / sp / 'prism_m4_bbridge_fp16.npy'
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            arr = np.load(P0_OUT / 'behavior_bridge' / f'prism_m4_bbridge_{sp}.npy')
            np.save(dst, np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16))
            log(f'Copied {sp} M4 fp16 cache: {arr.shape}')

    train_shards = list_train_shards()
    todo = [sh for sh in train_shards if not (CACHE_ROOT / sh.name / 'prism_m4_bbridge_fp16.npy').exists()]
    if not todo:
        log('All 16 train shards already have prism_m4_bbridge_fp16.npy! Done.')
        return

    log(f'Precomputing BehaviorBridge 24D fp16 for {len(todo)}/16 train shards...')
    basis = dict(np.load(P0_OUT / 'disentangle' / 'disentangle_basis.npz'))
    best_mode = str(basis['best_mode'].item()) if 'best_mode' in basis else 'raw_r16'
    e_avibe_64 = np.load(P0_OUT / 'avibe' / 'E_avibe_64.npy')
    events = json.loads((P0_OUT / 'taxonomy' / 'events_10_decoded.json').read_text())
    deep_types = [int(k) for k, v in events.items() if v.get('is_deep', False)]

    ckpt = torch.load(P0_OUT / 'behavior_bridge' / 'bbridge_model.pt', map_location='cpu', weights_only=False)
    model = BehaviorBridgeNet(e_avibe_64, d_model=512, n_blocks=4).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()

    wb = np.load(P0_OUT / 'behavior_bridge' / 'warm_bank_compact.npz')
    bank = {k: wb[k] for k in wb.files}
    max_bid = int(bank['item_id'].max())

    item_to_bank = np.full(max_bid + 1, -1, dtype=np.int32)
    item_to_bank[bank['item_id']] = np.arange(len(bank['item_id']), dtype=np.int32)
    log(f'Loaded warm bank ({len(bank["item_id"]):,} items) & T_theta on {device}')

    emb_tr = open_embeddings('train')
    Qr16 = basis['Q_reg'][:, :16]
    cat_means = basis['cat_means']

    for sh in todo:
        t0 = time.time()
        st = load_split_store(sh, load_hist=True, load_hitem=True)
        c_off = st['f_c_off']
        h_off = st['f_h_off']
        c_item = st['c_item']
        h_item = np.asarray(st['h_item'])
        c_eidx = st['c_eidx']
        h_eidx = st['h_eidx']
        c_cat = np.clip(st['c_cat'], 0, 53)
        h_cat = np.clip(st['h_cat'], 0, 53)
        h_typ = np.clip(st['h_typ'], 0, 15)
        n_c = len(c_cat)

        all_e = np.concatenate([c_eidx, h_eidx])
        all_c = np.concatenate([c_cat, h_cat])
        all_i = np.concatenate([c_item, h_item])
        ok = (all_e >= 0) & (all_c >= 1)
        df_u = pl.DataFrame({'e': all_e[ok], 'c': all_c[ok], 'i': all_i[ok]}).unique(maintain_order=False)
        u_e = df_u['e'].to_numpy()
        u_c = df_u['c'].to_numpy()
        u_i = df_u['i'].to_numpy()
        n_u = len(u_e)

        df_ui = df_u.with_row_index('uid')
        uid_all = (
            pl.DataFrame({'e': all_e, 'c': all_c, 'i': all_i})
            .join(df_ui, on=['e', 'c', 'i'], how='left')['uid']
            .fill_null(-1)
            .to_numpy()
            .astype(np.int32)
        )
        c_uid = uid_all[:n_c]
        h_uid = uid_all[n_c:]
        del df_u, df_ui, uid_all, all_e, all_c, all_i

        u_emb, u_val = fetch_unit_emb(emb_tr, u_e, chunk=400_000)
        u_pure = transform_embeddings(u_emb, u_val, u_c, basis, mode=best_mode).astype(np.float16)
        u_ec = np.where(u_val[:, None], u_emb - cat_means[u_c], 0.0)
        u_reg = (u_ec @ Qr16).astype(np.float16)
        u_dim6 = np.where(u_val, u_emb[:, 6], 0.0).astype(np.float32)
        del u_emb, u_ec

        kz, ku, kr, kq, kstats = exact_cat_knn16_gpu(
            u_pure,
            u_c,
            u_val,
            u_i,
            bank['e_pure'],
            bank['cat'],
            bank['item_id'],
            bank['z_graph'],
            bank['u_aud'],
            bank['r_prod'],
            bank['q_ctr'],
            bank['cnt'],
            device=device,
            chunk_q=4096,
        )

        z_hat = np.zeros((n_u, 64), dtype=np.float16)
        u_hat = np.zeros((n_u, 128), dtype=np.float16)
        r_hat = np.full(n_u, 0.5, dtype=np.float32)
        q_hat = np.zeros(n_u, dtype=np.float32)
        bs = 16384
        with torch.no_grad():
            for s in range(0, n_u, bs):
                e = min(s + bs, n_u)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    zh, uh, rh, qh = model(
                        torch.from_numpy(u_pure[s:e]).to(device=device, dtype=torch.float32),
                        torch.from_numpy(u_reg[s:e]).to(device=device, dtype=torch.float32),
                        torch.from_numpy(u_c[s:e].astype(np.int64)).to(device),
                        torch.from_numpy(u_dim6[s:e]).to(device),
                        torch.from_numpy(kz[s:e]).to(device=device, dtype=torch.float32),
                        torch.from_numpy(ku[s:e]).to(device=device, dtype=torch.float32),
                        torch.from_numpy(kr[s:e]).to(device),
                        torch.from_numpy(kq[s:e]).to(device),
                        torch.from_numpy(kstats[s:e]).to(device),
                    )
                z_hat[s:e] = zh.half().cpu().numpy()
                u_hat[s:e] = uh.half().cpu().numpy()
                r_hat[s:e] = rh.float().cpu().numpy()
                q_hat[s:e] = qh.float().cpu().numpy()
        z_hat[~u_val] = 0
        u_hat[~u_val] = 0
        del u_pure, u_reg, u_dim6, kz

        u_bidx = np.where((u_i > 0) & (u_i <= max_bid), item_to_bank[np.clip(u_i, 0, max_bid)], -1)
        z_hyb = z_hat.copy()
        in_b = u_bidx >= 0
        if in_b.any():
            z_hyb[in_b] = bank['z_graph'][u_bidx[in_b]]

        c_bidx = np.where((c_item > 0) & (c_item <= max_bid), item_to_bank[np.clip(c_item, 0, max_bid)], -1)
        c_gcnt = np.where(c_bidx >= 0, bank['cnt'][np.maximum(c_bidx, 0)], 0).astype(np.int32)

        uf = st['f_uemb'].astype(np.float32)
        uf_n = np.linalg.norm(uf, axis=1, keepdims=True)
        u_f_unit = np.divide(uf, np.maximum(uf_n, 1e-6))

        X = aggregate_shard_bbridge_gpu(
            c_off,
            h_off,
            c_uid,
            h_uid,
            c_cat,
            h_cat,
            h_typ,
            c_gcnt,
            u_f_unit,
            z_hat,
            z_hyb,
            u_hat,
            ku,
            r_hat,
            kr,
            q_hat,
            kq,
            kstats,
            deep_types,
            device=device,
        )

        dst = CACHE_ROOT / sh.name / 'prism_m4_bbridge_fp16.npy'
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix('.tmp.npy')
        np.save(tmp, X)
        tmp.rename(dst)
        log(f'  [{sh.name:14s}] n_u={n_u:,} cands={n_c:,} -> saved fp16 {X.shape} in {time.time() - t0:.1f}s')

        del st, c_uid, h_uid, z_hat, z_hyb, u_hat, ku, r_hat, kr, q_hat, kq, kstats, X
        gc.collect()
        torch.cuda.empty_cache()

    log(f'All 16 train shards BehaviorBridge 24D fp16 precompute COMPLETE in {(time.time() - t_all) / 60:.1f} min!')


if __name__ == '__main__':
    main()
