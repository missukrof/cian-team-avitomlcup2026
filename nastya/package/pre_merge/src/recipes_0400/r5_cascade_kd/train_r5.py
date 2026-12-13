from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from ln import data as LN_D

from recipes_0400.common.constants import CUT_DAYS, scored_feed_mask
from recipes_0400.common.metrics import break_ties_fp32, ndcg_pessimistic_per_feed, zfeed
from recipes_0400.r1_unified_fusion.agepop_12d import CausalAgePopTable, N_POP_FEATURES
from recipes_0400.r1_unified_fusion.causal_cfcand import N_CF_FEATURES, build_causal_cf_for_store
from recipes_0400.r1_unified_fusion.hist_restore import apply_hist_restore, build_hist_restore_maps
from recipes_0400.r1_unified_fusion.losses_fusion import (
    apply_private_block_dropout,
    click_vs_negatives_loss,
    ndcg_lambda_loss,
    order_cat_loss,
    order_prefix_loss,
    within_category_loss,
)
from recipes_0400.r1_unified_fusion.model_fusion import FusionJoint, FusionXDec
from recipes_0400.r1_unified_fusion.train_r1 import (
    _gather_batch,
    _load_extra_concat,
    eval_scored_ndcg,
    predict_split_fp32,
)
from recipes_0400.r1_unified_fusion.x2_hist_ext import N_X2_EXT_FEATURES, build_x2_extended_for_store
from recipes_0400.r3_debiased_top3.nuisance import ExtendedPositionNuisance
from recipes_0400.r4_argus_stack.train_r4 import _load_stage1_aligned
from recipes_0400.r5_cascade_kd.oof_kd import listwise_kd_loss
from recipes_0400.r5_cascade_kd.top40_reranker import TopKCascadeReranker, merge_top_k_with_tail


def _extract_topk_batch(
    sp: LN_D.Split,
    tables: LN_D.Tables,
    fi_arr: np.ndarray,
    s1_z_mat: np.ndarray,
    cf_arr: np.ndarray | None,
    dom_arr: np.ndarray,
    *,
    top_k: int,
    device: torch.device,
) -> tuple[dict, list[np.ndarray]]:
    """Build padded [B, K] batch strictly from top-K candidates of each feed by Stage-1 mean z-score."""
    B = len(fi_arr)
    n_m = s1_z_mat.shape[1]
    s1_mean_all = s1_z_mat.mean(axis=1)
    s1_std_all = s1_z_mat.std(axis=1) if n_m > 1 else np.zeros_like(s1_mean_all)

    topk_local: list[np.ndarray] = []
    K_eff = 0
    for f in fi_arr:
        lo, hi = int(sp.c_off_np[f]), int(sp.c_off_np[f + 1])
        m = hi - lo
        k_use = min(top_k, m)
        order = np.argsort(-s1_mean_all[lo:hi], kind='mergesort')[:k_use]
        topk_local.append(order)
        K_eff = max(K_eff, k_use)

    K_eff = max(K_eff, 1)
    H_max = max(1, int(sp.H_np[fi_arr].max()))

    cm = np.zeros((B, K_eff), dtype=np.bool_)
    hm = np.zeros((B, H_max), dtype=np.bool_)
    c_eidx = np.full((B, K_eff), -1, dtype=np.int64)
    h_eidx = np.full((B, H_max), -1, dtype=np.int64)
    c_cat = np.zeros((B, K_eff), dtype=np.int64)
    h_cat = np.zeros((B, H_max), dtype=np.int64)
    h_typ = np.zeros((B, H_max), dtype=np.int64)
    h_src = np.zeros((B, H_max), dtype=np.int64)
    f_mat = np.zeros((B, K_eff, 5), dtype=np.float32)
    tgt = np.zeros((B, K_eff), dtype=np.float32)
    pos = np.zeros((B, K_eff), dtype=np.float32)
    s1_mat = np.zeros((B, K_eff, n_m), dtype=np.float32)
    s1_mean = np.zeros((B, K_eff), dtype=np.float32)
    s1_spread = np.zeros((B, K_eff), dtype=np.float32)
    s1_rank = np.zeros((B, K_eff), dtype=np.float32)
    cf_sig = np.zeros((B, K_eff), dtype=np.float32)

    c_eidx_sp = sp.c_eidx.cpu().numpy()
    h_eidx_sp = sp.h_eidx.cpu().numpy()
    c_cat_sp = sp.c_cat.cpu().numpy()
    h_cat_sp = sp.h_cat.cpu().numpy()
    h_typ_sp = sp.h_typ.cpu().numpy()
    h_src_sp = sp.h_src.cpu().numpy()
    f_sp = sp.c_f.cpu().numpy()
    tgt_sp = sp.c_tgt.cpu().numpy()
    pos_sp = sp.c_pos.cpu().numpy()
    h_off_sp = np.r_[0, np.cumsum(sp.H_np)]

    for i, (f, loc) in enumerate(zip(fi_arr, topk_local)):
        lo = int(sp.c_off_np[f])
        k = len(loc)
        g_idx = lo + loc
        cm[i, :k] = True
        c_eidx[i, :k] = c_eidx_sp[g_idx]
        c_cat[i, :k] = c_cat_sp[g_idx]
        f_mat[i, :k] = f_sp[g_idx]
        tgt[i, :k] = tgt_sp[g_idx]
        pos[i, :k] = pos_sp[g_idx]
        s1_mat[i, :k] = s1_z_mat[g_idx]
        s1_mean[i, :k] = s1_mean_all[g_idx]
        s1_spread[i, :k] = s1_std_all[g_idx]
        s1_rank[i, :k] = np.arange(k, dtype=np.float32) / max(k - 1, 1)
        if cf_arr is not None:
            cf_sig[i, :k] = cf_arr[g_idx, 0].astype(np.float32)

        hlo, hhi = int(h_off_sp[f]), int(h_off_sp[f + 1])
        hl = hhi - hlo
        if hl > 0:
            hm[i, :hl] = True
            h_eidx[i, :hl] = h_eidx_sp[hlo:hhi]
            h_cat[i, :hl] = h_cat_sp[hlo:hhi]
            h_typ[i, :hl] = h_typ_sp[hlo:hhi]
            h_src[i, :hl] = h_src_sp[hlo:hhi]

    c_emb, c_has = tables.unit(torch.from_numpy(c_eidx).to(tables.E.device))
    h_emb, h_has = tables.unit(torch.from_numpy(h_eidx).to(tables.E.device))
    batch = {
        'cm': torch.from_numpy(cm).to(device),
        'hm': torch.from_numpy(hm).to(device),
        'c_emb': c_emb.to(device),
        'c_has': c_has.to(device) & torch.from_numpy(cm).to(device),
        'h_emb': h_emb.to(device),
        'h_has': h_has.to(device) & torch.from_numpy(hm).to(device),
        'u_emb': sp.uemb[torch.from_numpy(fi_arr).to(sp.device)].to(device).float(),
        'c_cat': torch.from_numpy(c_cat).to(device),
        'h_cat': torch.from_numpy(h_cat).to(device),
        'h_typ': torch.from_numpy(h_typ).to(device),
        'h_src': torch.from_numpy(h_src).to(device),
        'f': torch.from_numpy(f_mat).to(device),
        'tgt': torch.from_numpy(tgt).to(device),
        'pos': torch.from_numpy(pos).to(device),
        'dom': torch.from_numpy(dom_arr[fi_arr].astype(np.float32)).to(device),
        's1_mat': torch.from_numpy(s1_mat).to(device),
        's1_mean': torch.from_numpy(s1_mean).to(device),
        's1_spread': torch.from_numpy(s1_spread).to(device),
        's1_rank': torch.from_numpy(s1_rank).to(device),
        'cf_sig': torch.from_numpy(cf_sig).to(device),
    }
    return batch, topk_local


def run_recipe5(argv=None) -> dict:
    ap = argparse.ArgumentParser(description='Recipe 5: Top-40 Cascade Re-ranker + Strict OOF-KD Student')
    ap.add_argument('--data', required=True)
    ap.add_argument('--store', required=True)
    ap.add_argument('--dom-table', required=True)
    ap.add_argument('--train-tags', default='')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tag', default='r5_cascade_kd')
    ap.add_argument(
        '--stage1-json', default='', help='JSON mapping Stage-1 family -> {train_oof, val, val_k4, val_k7, test}'
    )
    ap.add_argument('--mode', choices=('top40', 'oof_kd', 'both'), default='both')
    ap.add_argument('--top-k', type=int, default=40)
    ap.add_argument('--d-top40', type=int, default=384)
    ap.add_argument('--layers-top40', type=int, default=4)
    ap.add_argument('--d-kd', type=int, default=320)
    ap.add_argument('--kd-arch', choices=('xdec', 'joint'), default='xdec')
    ap.add_argument('--kd-temp', type=float, default=1.2)
    ap.add_argument('--kd-vt-dose', type=float, default=0.04)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--batch-feeds', type=int, default=48)
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--seed', type=int, default=82)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args(argv)

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device=args.device).manual_seed(args.seed + 88801)
    dev = torch.device(args.device)

    data_dir, store_dir, out_dir = Path(args.data), Path(args.store), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_tags = args.train_tags.split(',') if args.train_tags else LN_D.train_tags()

    restore_dir = store_dir / 'hist_restore_r1'
    if not (restore_dir / 'restore_meta.json').exists():
        build_hist_restore_maps(store_dir, train_tags, restore_dir)
    if not (store_dir / 'x2cand_x2ext.json').exists():
        build_x2_extended_for_store(
            store_dir, train_tags, Path(args.dom_table), out_name='x2ext', draws=2, device=args.device
        )
    if not (store_dir / 'cfcand_cf18.json').exists():
        build_causal_cf_for_store(store_dir, train_tags, out_name='cf18', device=args.device)

    data_dev = (
        dev
        if (dev.type == 'cuda' and torch.cuda.get_device_properties(dev).total_memory >= 70 * (1024**3))
        else torch.device('cpu')
    )
    tables = LN_D.Tables(data_dir, ['train', 'val', 'test'], device=data_dev)
    tr = LN_D.Split(store_dir, train_tags, tables.off['train'], data_dev, with_items=True, with_hitem=False)
    va = LN_D.Split(store_dir, ['val'], tables.off['val'], data_dev, with_items=True, with_hitem=False)
    te = LN_D.Split(store_dir, ['test'], tables.off['test'], data_dev, with_items=True, with_hitem=False)
    for sp, name in ((va, 'val'), (te, 'test')):
        sp.h_eidx.copy_(
            torch.from_numpy(
                apply_hist_restore(sp.h_eidx.cpu().numpy(), restore_dir / f'{name}.npz', tables.off['train'])
            ).to(data_dev)
        )

    dom_tr = np.concatenate([np.load(store_dir / t / 'dom_e11.npy') for t in train_tags]).astype(np.float32)
    ow_tr = np.concatenate([np.load(store_dir / t / 'order_w_e11.npy') for t in train_tags]).astype(np.float32)
    hold_tr = np.concatenate([np.load(store_dir / t / 'hold_e11.npy') for t in train_tags]).astype(np.bool_)

    tr_fids_row = np.repeat(tr.feed_id, tr.M_np)
    va_fids_row = np.repeat(va.feed_id, va.M_np)
    te_fids_row = np.repeat(te.feed_id, te.M_np)
    tr_code = np.repeat(np.arange(tr.nf, dtype=np.int64), tr.M_np)
    va_code = np.repeat(np.arange(va.nf, dtype=np.int64), va.M_np)
    te_code = np.repeat(np.arange(te.nf, dtype=np.int64), te.M_np)

    def _to_zmat(d: dict[str, np.ndarray], code: np.ndarray) -> np.ndarray:
        return np.stack([zfeed(code, d[k]) for k in sorted(d.keys())], axis=1).astype(np.float32)

    if args.stage1_json and Path(args.stage1_json).exists():
        s1_cfg = json.loads(Path(args.stage1_json).read_text())
        s1_tr_z = _to_zmat(
            _load_stage1_aligned({k: v['train_oof'] for k, v in s1_cfg.items()}, tr_fids_row, tr.item), tr_code
        )
        s1_va_f_z = _to_zmat(
            _load_stage1_aligned({k: v['val'] for k, v in s1_cfg.items()}, va_fids_row, va.item), va_code
        )
        s1_va_k4_z = _to_zmat(
            _load_stage1_aligned({k: v['val_k4'] for k, v in s1_cfg.items()}, va_fids_row, va.item), va_code
        )
        s1_va_k7_z = _to_zmat(
            _load_stage1_aligned({k: v['val_k7'] for k, v in s1_cfg.items()}, va_fids_row, va.item), va_code
        )
        s1_te_z = _to_zmat(
            _load_stage1_aligned({k: v['test'] for k, v in s1_cfg.items()}, te_fids_row, te.item), te_code
        )
    else:

        def _proxy3(sp: LN_D.Split, code: np.ndarray) -> np.ndarray:
            f = sp.c_f.cpu().numpy()
            return np.stack(
                [
                    zfeed(code, f[:, 0] + f[:, 4]),
                    zfeed(code, f[:, 2] + 0.5 * f[:, 1]),
                    zfeed(code, f[:, 4] - 0.3 * f[:, 3]),
                ],
                axis=1,
            ).astype(np.float32)

        s1_tr_z = _proxy3(tr, tr_code)
        s1_va_f_z = _proxy3(va, va_code)
        s1_va_k4_z = s1_va_f_z
        s1_va_k7_z = s1_va_f_z
        s1_te_z = _proxy3(te, te_code)

    cf_tr = _load_extra_concat(store_dir, train_tags, 'xcand_cf18.npy')
    cf_va = np.asarray(np.load(store_dir / 'val' / 'xcand_cf18.npy'), np.float16)
    cf_te = np.asarray(np.load(store_dir / 'test' / 'xcand_cf18.npy'), np.float16)

    keep_v = scored_feed_mask(va.feed_id, va.user_id, va.ts)
    tgt_va = va.c_tgt.cpu().numpy().astype(np.float64)
    out_summary = {'tag': args.tag, 'top40': None, 'oof_kd': None}

    if args.mode in ('top40', 'both'):
        s1_tr_mean = s1_tr_z.mean(axis=1)
        tr_tgt_np = tr.c_tgt.cpu().numpy()

        valid_top40_feeds = []
        for f in np.flatnonzero(~hold_tr):
            lo, hi = int(tr.c_off_np[f]), int(tr.c_off_np[f + 1])
            m = hi - lo
            if m < 2:
                continue
            top_idx = np.argsort(-s1_tr_mean[lo:hi], kind='mergesort')[: min(args.top_k, m)]
            if (tr_tgt_np[lo + top_idx] > 0).any():
                valid_top40_feeds.append(int(f))
        valid_top40_feeds = np.array(valid_top40_feeds, dtype=np.int64)
        rand_t40 = valid_top40_feeds[dom_tr[valid_top40_feeds] > 0.5]
        if len(rand_t40) == 0:
            rand_t40 = valid_top40_feeds

        reranker = TopKCascadeReranker(
            d=args.d_top40,
            heads=8 if args.d_top40 % 8 == 0 else 4,
            layers=args.layers_top40,
            n_s1_models=s1_tr_z.shape[1],
        ).to(dev)
        nuis = ExtendedPositionNuisance(hidden=32).to(dev)
        ema_rr = copy.deepcopy(reranker)
        for p in ema_rr.parameters():
            p.requires_grad_(False)
        opt_rr = torch.optim.AdamW(list(reranker.parameters()) + list(nuis.parameters()), lr=2.5e-4, weight_decay=0.05)

        steps_ep = max(1, math.ceil(len(valid_top40_feeds) / args.batch_feeds))
        tot_steps = args.max_steps if args.max_steps > 0 else steps_ep * args.epochs
        cool_s = int(round(tot_steps * 0.85))
        step = 0
        reranker.train()
        for _ in range(args.epochs):
            if step >= tot_steps:
                break
            perm = rng.permutation(valid_top40_feeds)
            for a in range(0, len(perm), args.batch_feeds):
                if step >= tot_steps:
                    break
                if step >= cool_s and rng.random() < 0.02:
                    fi = rng.choice(rand_t40, size=min(args.batch_feeds, len(rand_t40)), replace=False)
                else:
                    fi = perm[a : a + args.batch_feeds]
                if len(fi) < 2:
                    continue
                b, _ = _extract_topk_batch(tr, tables, fi, s1_tr_z, cf_tr, dom_tr, top_k=args.top_k, device=dev)
                s_ref, _ = reranker(b)
                s_obs, _ = nuis(s_ref, b['pos'], b['f'][..., 3], b['cm'], b['dom'])
                loss = ndcg_lambda_loss(s_obs, b['tgt'], b['cm']) + 0.5 * click_vs_negatives_loss(
                    s_obs, b['tgt'], b['cm']
                )
                opt_rr.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(reranker.parameters(), 2.0)
                opt_rr.step()
                with torch.no_grad():
                    ed = min(0.9995, (1.0 + step) / (10.0 + step))
                    for pe, pm in zip(ema_rr.parameters(), reranker.parameters()):
                        pe.mul_(ed).add_(pm, alpha=1.0 - ed)
                step += 1

        @torch.no_grad()
        def _score_top40(sp: LN_D.Split, s1_z: np.ndarray, cf_s: np.ndarray, fids_row: np.ndarray) -> pl.DataFrame:
            ema_rr.eval()
            dom1 = np.ones(sp.nf, dtype=np.float32)
            all_idx: list[np.ndarray] = []
            all_sc: list[np.ndarray] = []
            for a in range(0, sp.nf, args.batch_feeds):
                fi = np.arange(a, min(a + args.batch_feeds, sp.nf), dtype=np.int64)
                b, loc_list = _extract_topk_batch(sp, tables, fi, s1_z, cf_s, dom1, top_k=args.top_k, device=dev)
                s_ref, _ = ema_rr(b)
                s_np = s_ref.float().cpu().numpy()
                for row_i, loc in enumerate(loc_list):
                    all_idx.append(loc)
                    all_sc.append(s_np[row_i, : len(loc)].astype(np.float64))
            merged = merge_top_k_with_tail(s1_z.mean(axis=1), sp.c_off_np, all_idx, all_sc)
            clean = break_ties_fp32(fids_row, sp.item, merged)
            return pl.DataFrame({'feed_id': fids_row, 'item_id': sp.item, 'score': clean})

        rr_exports, rr_metrics = {}, {}
        for rg, sp, s1z, cfs, fids_r in (
            ('val', va, s1_va_f_z, cf_va, va_fids_row),
            ('val_k4', va, s1_va_k4_z, cf_va, va_fids_row),
            ('val_k7', va, s1_va_k7_z, cf_va, va_fids_row),
            ('test', te, s1_te_z, cf_te, te_fids_row),
        ):
            df_r = _score_top40(sp, s1z, cfs, fids_r)
            p = out_dir / f'{args.tag}_top40_{rg}.parquet'
            df_r.write_parquet(p)
            rr_exports[rg] = str(p)
            if rg != 'test':
                rr_metrics[rg] = round(
                    float(ndcg_pessimistic_per_feed(va_code, tgt_va, df_r['score'].to_numpy())[keep_v].mean()), 6
                )
        out_summary['top40'] = {
            'steps': step,
            'train_feeds_with_pos_in_topk': int(len(valid_top40_feeds)),
            'metrics': rr_metrics,
            'exports': rr_exports,
        }

    if args.mode in ('oof_kd', 'both'):
        teacher_tr = s1_tr_z.mean(axis=1).astype(np.float32)
        teacher_va = s1_va_f_z.mean(axis=1).astype(np.float32)
        teacher_te = s1_te_z.mean(axis=1).astype(np.float32)

        agepop = CausalAgePopTable(store_dir, train_tags)
        pop_va_f = agepop.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['fresh'])
        pop_va_k4 = agepop.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['k4'])
        pop_va_k7 = agepop.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['k7'])
        pop_te = agepop.lookup(te.item, te.day_np, te.c_off_np, max_cut_day=CUT_DAYS['fresh'])

        x2_tr = _load_extra_concat(store_dir, train_tags, 'xcand_x2ext_e0.npy')
        x2_va_f = np.asarray(np.load(store_dir / 'val' / 'xcand_x2ext.npy'), np.float16)
        x2_va_k4 = np.asarray(np.load(store_dir / 'val' / 'xcand_x2ext_k4.npy'), np.float16)
        x2_va_k7 = np.asarray(np.load(store_dir / 'val' / 'xcand_x2ext_k7.npy'), np.float16)
        x2_te = np.asarray(np.load(store_dir / 'test' / 'xcand_x2ext.npy'), np.float16)

        heads_kd = 8 if args.d_kd % 8 == 0 else 4
        if args.kd_arch == 'xdec':
            student = FusionXDec(
                d=args.d_kd,
                heads=heads_kd,
                enc_layers=2,
                dec_layers=3,
                pop_dim=N_POP_FEATURES,
                x2_dim=N_X2_EXT_FEATURES,
                cf_dim=N_CF_FEATURES,
            ).to(dev)
        else:
            student = FusionJoint(
                d=args.d_kd,
                heads=heads_kd,
                layers=4,
                pop_dim=N_POP_FEATURES,
                x2_dim=N_X2_EXT_FEATURES,
                cf_dim=N_CF_FEATURES,
            ).to(dev)
        ema_st = copy.deepcopy(student)
        for p in ema_st.parameters():
            p.requires_grad_(False)
        opt_st = torch.optim.AdamW(student.parameters(), lr=4e-4, weight_decay=0.05, betas=(0.9, 0.98))

        fit_feeds = np.flatnonzero(~hold_tr)
        steps_ep = max(1, math.ceil(len(fit_feeds) / args.batch_feeds))
        tot_steps = args.max_steps if args.max_steps > 0 else steps_ep * args.epochs
        cool_s = int(round(tot_steps * 0.80))

        step = 0
        student.train()
        for _ in range(args.epochs):
            if step >= tot_steps:
                break
            pop_tr = agepop.lookup(tr.item, tr.day_np, tr.c_off_np, sample_lag_rng=rng)
            perm = rng.permutation(fit_feeds)
            for a in range(0, len(perm), args.batch_feeds):
                if step >= tot_steps:
                    break
                in_cool = step >= cool_s

                if in_cool and rng.random() < args.kd_vt_dose:
                    fi_t = rng.choice(te.nf, size=min(args.batch_feeds, te.nf), replace=False)
                    b_t = _gather_batch(
                        te,
                        tables,
                        fi_t,
                        dom=np.ones(te.nf, np.float32),
                        order_w=None,
                        pop_arr=pop_te,
                        x2_arr=x2_te,
                        cf_arr=cf_te,
                        device=dev,
                    )
                    b_t = apply_private_block_dropout(
                        b_t, pop_drop=0.60, x2_drop=0.35, cf_drop=0.25, h_emb_drop=0.15, gen=gen
                    )
                    raw_t = te.gather(torch.from_numpy(fi_t).to(te.device))
                    t_sc = torch.from_numpy(teacher_te[raw_t['ci'].cpu().numpy()]).to(dev)
                    s_sc = student(b_t, return_aux=False)
                    loss = listwise_kd_loss(s_sc, t_sc, b_t['cm'], temp=args.kd_temp)
                else:
                    fi = perm[a : a + args.batch_feeds]
                    if len(fi) < 2:
                        continue
                    b = _gather_batch(
                        tr,
                        tables,
                        fi,
                        dom=dom_tr,
                        order_w=ow_tr,
                        pop_arr=pop_tr,
                        x2_arr=x2_tr,
                        cf_arr=cf_tr,
                        device=dev,
                    )
                    b = apply_private_block_dropout(
                        b, pop_drop=0.60, x2_drop=0.35, cf_drop=0.25, h_emb_drop=0.15, gen=gen
                    )
                    raw_tr = tr.gather(torch.from_numpy(fi).to(tr.device))
                    t_sc = torch.from_numpy(teacher_tr[raw_tr['ci'].cpu().numpy()]).to(dev)

                    sc, ord_sc = student(b, return_aux=True)
                    l_clk = click_vs_negatives_loss(sc, b['tgt'], b['cm']) + 0.5 * within_category_loss(
                        sc, b['c_cat'], b['tgt'], b['cm']
                    )
                    l_kd = listwise_kd_loss(sc, t_sc, b['cm'], temp=args.kd_temp)
                    l_ord = order_prefix_loss(ord_sc, b['pos'], b['cm'], tau=10.0, order_weight=b['order_w'])
                    l_ocat = order_cat_loss(ord_sc, b['pos'], b['c_cat'], b['cm'], tau=3.0, order_weight=b['order_w'])
                    l_ssl = student.ssl_loss(b, gen=gen)
                    loss = (
                        0.5 * l_clk
                        + 0.5 * l_kd
                        + 5.0 * l_ord
                        + 5.0 * l_ocat
                        + (0.5 * l_ssl if l_ssl is not None else 0.0)
                    )

                opt_st.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
                opt_st.step()
                with torch.no_grad():
                    ed = min(0.9996, (1.0 + step) / (10.0 + step))
                    for pe, pm in zip(ema_st.parameters(), student.parameters()):
                        pe.mul_(ed).add_(pm, alpha=1.0 - ed)
                step += 1

        kd_exports = {}
        val_f = predict_split_fp32(
            ema_st, va, tables, dom_val=1.0, pop_arr=pop_va_f, x2_arr=x2_va_f, cf_arr=cf_va, device=dev
        )
        val_k4 = predict_split_fp32(
            ema_st, va, tables, dom_val=1.0, pop_arr=pop_va_k4, x2_arr=x2_va_k4, cf_arr=cf_va, device=dev
        )
        val_k7 = predict_split_fp32(
            ema_st, va, tables, dom_val=1.0, pop_arr=pop_va_k7, x2_arr=x2_va_k7, cf_arr=cf_va, device=dev
        )
        val_k7_off = predict_split_fp32(
            ema_st,
            va,
            tables,
            dom_val=1.0,
            pop_arr=pop_va_k7,
            x2_arr=x2_va_k7,
            cf_arr=cf_va,
            device=dev,
            x2_off_mode='full',
        )
        te_p = predict_split_fp32(
            ema_st, te, tables, dom_val=1.0, pop_arr=pop_te, x2_arr=x2_te, cf_arr=cf_te, device=dev
        )
        for suf, df in (
            ('val', val_f),
            ('val_k4', val_k4),
            ('val_k7', val_k7),
            ('val_k7_x2off', val_k7_off),
            ('test', te_p),
        ):
            p = out_dir / f'{args.tag}_kd_{suf}.parquet'
            df.write_parquet(p)
            kd_exports[suf] = str(p)
        out_summary['oof_kd'] = {
            'steps': step,
            'val_fresh': round(eval_scored_ndcg(va, val_f), 6),
            'val_k4_pub': round(eval_scored_ndcg(va, val_k4), 6),
            'val_k7_priv': round(eval_scored_ndcg(va, val_k7), 6),
            'val_k7_x2off': round(eval_scored_ndcg(va, val_k7_off), 6),
            'exports': kd_exports,
        }

    out_summary['elapsed_sec'] = round(time.time() - t0, 2)
    (out_dir / f'result_{args.tag}.json').write_text(json.dumps(out_summary, indent=2))
    print(json.dumps(out_summary, indent=2), flush=True)
    return out_summary


if __name__ == '__main__':
    run_recipe5()
