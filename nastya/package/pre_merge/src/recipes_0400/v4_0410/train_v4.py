from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from ln import data as LN_D
from recipes_0400.common.constants import CUT_DAYS, scored_feed_mask
from recipes_0400.common.metrics import break_ties_fp32, ndcg_pessimistic_per_feed, zfeed
from recipes_0400.r1_unified_fusion.agepop_12d import CausalAgePopTable
from recipes_0400.r1_unified_fusion.hist_restore import apply_hist_restore, build_hist_restore_maps
from recipes_0400.r1_unified_fusion.losses_fusion import (
    apply_private_block_dropout,
    click_vs_negatives_loss,
    order_cat_loss,
    order_prefix_loss,
    within_category_loss,
)
from recipes_0400.r1_unified_fusion.train_r1 import _user_oof_mask
from recipes_0400.v2_0406.train_v2 import (
    ensure_fusion_features,
    N_V3_FEATURES,
    PairConcatView,
    SplitMmapConcat,
    _eval_scored,
    _gather_batch_v2,
    apply_v2_moda_dropout,
    inject_berkson_deep_negatives,
    predict_split_v2_fp32,
)
from recipes_0400.v4_0410.apex_ranker_v4 import (
    gain_list_loss,
    ApexRankerV4,
    exact_lambdarank_loss,
    ncl_correlation_penalty,
)


def wsd_lr_and_aux(
    step: int, total: int, peak_lr: float, warmup: int = 1000, cool_share: float = 0.20, floor: float = 0.03
) -> tuple[float, float]:
    """Warmup-Stable-Decay (1 - sqrt cooldown) LR AND smooth aux_scale decay (1.0 -> 0.15 during cooldown)."""
    cool_start = int(total * (1.0 - cool_share))
    if step < warmup:
        return peak_lr * float(step + 1) / float(max(1, warmup)), 1.0
    if step < cool_start:
        return peak_lr, 1.0
    prog = min(1.0, float(step - cool_start) / float(max(1, total - cool_start)))
    left = 1.0 - math.sqrt(prog)
    lr_now = peak_lr * (floor + (1.0 - floor) * left)
    aux_scale = 0.15 + 0.85 * left
    return lr_now, aux_scale


def apply_test_shift_augmentation(
    b: dict,
    cand_drop: float = 0.0,
    hist_cut: float = 0.0,
    gen: torch.Generator | None = None,
) -> dict:
    """Simulate test-domain colder history & sparser candidate pools (never drops clicked candidates!)."""
    if cand_drop <= 0.0 and hist_cut <= 0.0:
        return b
    b2 = dict(b)
    if cand_drop > 0.0:
        cm = b['cm']
        B, M = cm.shape

        feed_sel = (torch.rand(B, device=cm.device, generator=gen) < 0.50).unsqueeze(1)
        drop_c = feed_sel & cm & (b['tgt'] < 0.5) & (torch.rand((B, M), device=cm.device, generator=gen) < cand_drop)
        new_cm = cm & (~drop_c)

        keep_safe = new_cm.sum(dim=1, keepdim=True) >= 2
        b2['cm'] = torch.where(keep_safe, new_cm, cm)
        b2['c_has'] = b['c_has'] & b2['cm']
    if hist_cut > 0.0 and b['hm'].shape[1] > 4:
        hm = b['hm']
        B, K = hm.shape

        sel_h = torch.rand(B, device=hm.device, generator=gen) < hist_cut
        if sel_h.any():
            keep_frac = 0.20 + 0.60 * torch.rand(B, device=hm.device, generator=gen)
            h_len = hm.sum(dim=1).float()
            cut_k = (h_len * keep_frac).long().clamp_min(1)
            ar = torch.arange(K, device=hm.device).unsqueeze(0)
            cut_mask = (~sel_h.unsqueeze(1)) | (ar < cut_k.unsqueeze(1))
            b2['hm'] = hm & cut_mask
            b2['h_has'] = b['h_has'] & b2['hm']
    return b2


def _load_ref_oof_and_boost_weights(
    tr: LN_D.Split,
    ref_paths: list[Path],
    boost_alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Align 2-fold OOF reference scores onto train and compute per-feed error-boosting weights."""
    dfs = [pl.read_parquet(p, columns=['feed_id', 'item_id', 'score']) for p in ref_paths]
    assert dfs, f'No valid --ref-oof parquet found in {ref_paths}'
    src = pl.concat(dfs, how='vertical').cast({'feed_id': pl.Int64, 'item_id': pl.Int64})
    fids_row = np.repeat(tr.feed_id.astype(np.int64), tr.M_np.astype(np.int64))
    key = pl.DataFrame({'feed_id': fids_row, 'item_id': tr.item.astype(np.int64)}).with_row_index('_r')
    j = key.join(src, on=['feed_id', 'item_id'], how='left').sort('_r')
    has_ref = j['score'].is_not_null().to_numpy()
    if j.height != key.height or has_ref.sum() != src.height or not src['score'].is_finite().all():
        raise ValueError('Invalid or duplicate OOF reference keys/scores')
    counts = np.add.reduceat(has_ref.astype(np.int32), tr.c_off_np[:-1])
    if ((counts > 0) & (counts != tr.M_np)).any():
        raise ValueError('OOF scores must cover complete feeds')
    sc = j['score'].fill_null(0.0).to_numpy().astype(np.float64)
    code = np.repeat(np.arange(tr.nf, dtype=np.int64), tr.M_np.astype(np.int64))
    ref_z = zfeed(code, sc).astype(np.float32)

    feed_w = np.ones(tr.nf, dtype=np.float32)
    if boost_alpha > 0.0:
        tgt_np = tr.c_tgt.cpu().numpy().astype(np.float64)
        nd = ndcg_pessimistic_per_feed(code, tgt_np, ref_z.astype(np.float64))
        has_clk = np.add.reduceat((tgt_np > 0.5).astype(np.int32), tr.c_off_np[:-1]) > 0
        has_ref_f = np.add.reduceat(has_ref.astype(np.int32), tr.c_off_np[:-1]) > 0
        m = has_clk & has_ref_f
        feed_w[m] = (1.0 + boost_alpha * np.clip(1.0 - nd[m], 0.0, 1.0)).astype(np.float32)
        feed_w = feed_w / float(np.mean(feed_w))
    return ref_z, feed_w


def _early_score(sp, pred_df):
    from recipes_0400.common.metrics import ndcg_pessimistic_per_feed

    keep = scored_feed_mask(sp.feed_id, sp.user_id, sp.ts) & (sp.ts < 1790197200)
    if not keep.any() or not (sp.ts >= 1790197200).any():
        raise ValueError('Expected both early and late validation feeds')
    rows = np.repeat(keep, sp.M_np)
    codes = np.repeat(np.arange(keep.sum()), sp.M_np[keep])
    return float(
        ndcg_pessimistic_per_feed(codes, sp.c_tgt.cpu().numpy()[rows], pred_df['score'].to_numpy()[rows]).mean()
    )


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--store', required=True)
    ap.add_argument('--dom-table', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--d', type=int, default=384)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--n-hist', type=int, default=2)
    ap.add_argument('--n-main', type=int, default=4)
    ap.add_argument('--retr-k', type=int, default=16)
    ap.add_argument('--dropout', type=float, default=0.05)
    ap.add_argument('--v3-features', action='store_true')
    ap.add_argument('--sfr', action='store_true', help='Stats-Free Cold-Specialist mode (zeroes all train item stats!)')
    ap.add_argument(
        '--diff-head',
        action='store_true',
        help='I515 training-only DreamRec diffusion auxiliary head on history encoder',
    )
    ap.add_argument('--diff-w', type=float, default=1.0, help='Weight multiplier for I515 diffusion auxiliary loss')
    ap.add_argument('--draws', type=int, choices=(1, 2), default=1)
    ap.add_argument('--pal-prod-gate', action='store_true')
    ap.add_argument('--pal-pos-bias', action='store_true')
    ap.add_argument('--seed', type=int, default=91)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--batch-feeds', type=int, default=64)
    ap.add_argument('--lr', type=float, default=2.5e-4)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--ema', type=float, default=0.9996)
    ap.add_argument('--pop-drop', type=float, default=0.60)
    ap.add_argument('--x2-drop', type=float, default=0.35)
    ap.add_argument('--cf-drop', type=float, default=0.25)
    ap.add_argument('--h-emb-drop', type=float, default=0.15)
    ap.add_argument('--moda-fut-drop', type=float, default=0.40)
    ap.add_argument('--cand-drop', type=float, default=0.15)
    ap.add_argument('--hist-cut', type=float, default=0.25)
    ap.add_argument('--berkson-inj-prob', type=float, default=0.35)
    ap.add_argument('--berkson-inj-k', type=int, default=20)
    ap.add_argument('--within-cat-w', type=float, default=0.60)
    ap.add_argument('--gain-loss', action='store_true', help='Full-list y/IDCG softmax on real candidates')
    ap.add_argument('--lambda-w', type=float, default=0.50)
    ap.add_argument('--aux-w', type=float, default=5.0)
    ap.add_argument('--aux-cat-w', type=float, default=5.0)
    ap.add_argument('--ssl-w', type=float, default=0.50)
    ap.add_argument('--ssl-vt', type=int, default=8)
    ap.add_argument('--future-x2-vt-w', type=float, default=0.25)
    ap.add_argument('--cool-share', type=float, default=0.20)
    ap.add_argument('--cool-dose', type=float, default=0.03)
    ap.add_argument(
        '--ref-oof', default='', help='Optional comma-separated 2-fold OOF reference parquets for NCL / Boosting'
    )
    ap.add_argument('--ncl-w', type=float, default=0.0, help='Negative Correlation Learning penalty weight')
    ap.add_argument('--ncl-floor', type=float, default=0.82, help='Target max feed correlation with --ref-oof')
    ap.add_argument(
        '--boost-alpha', type=float, default=0.0, help='Error-targeted per-feed boosting strength (e.g. 1.0)'
    )
    ap.add_argument('--val-every', type=int, default=10000)
    ap.add_argument('--early-stop-patience', type=int, default=4)
    ap.add_argument('--collapse-drop', type=float, default=0.004)
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--oof-fold', type=int, default=-1)
    ap.add_argument(
        '--train-tail', type=int, default=0, help='If >0, load only last N train splits into RAM (e.g. 10 for 58GB L4)'
    )
    ap.add_argument('--gdrive-dir', default='')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument(
        '--early-selection',
        action='store_true',
        help='Select checkpoints before Sep 24 MSK; isolate outputs with _early suffix.',
    )
    return ap.parse_args(argv)


def train_v4(argv=None) -> dict:
    args = parse_args(argv)
    if args.early_selection:
        args.tag += '_early'
    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    use_bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()

    data_dir = Path(args.data)
    store = Path(args.store)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_tr_tags = LN_D.train_tags()
    tr_tags = all_tr_tags[-args.train_tail :] if args.train_tail > 0 else all_tr_tags

    if args.pal_prod_gate and not args.pal_pos_bias:
        raise ValueError('--pal-prod-gate requires --pal-pos-bias')
    if (args.ncl_w or args.boost_alpha) and not args.ref_oof:
        raise ValueError('NCL and boosting require --ref-oof')
    restore_dir = ensure_fusion_features(store, all_tr_tags, args)

    data_dev = (
        device
        if (device.type == 'cuda' and torch.cuda.get_device_properties(device).total_memory >= 70 * (1024**3))
        else torch.device('cpu')
    )
    tables = LN_D.Tables(data_dir, ['train', 'val', 'test'], device=data_dev)
    tr = LN_D.Split(store, tr_tags, tables.off['train'], data_dev, with_items=True, with_hitem=False)
    va = LN_D.Split(store, ['val'], tables.off['val'], data_dev, with_items=True, with_hitem=False)
    te = LN_D.Split(store, ['test'], tables.off['test'], data_dev, with_items=True, with_hitem=False)
    for sp, name in ((va, 'val'), (te, 'test')):
        h_np = sp.h_eidx.cpu().numpy()
        restored = apply_hist_restore(h_np, restore_dir / f'{name}.npz', tables.off['train'])
        sp.h_eidx.copy_(torch.from_numpy(restored).to(data_dev))

    tr_dom = np.concatenate([np.load(store / t / 'dom_e11.npy') for t in tr_tags]).astype(np.float32)
    tr_ow = np.concatenate([np.load(store / t / 'order_w_e11.npy') for t in tr_tags]).astype(np.float32)
    hold_tr = np.concatenate([np.load(store / t / 'hold_e11.npy') for t in tr_tags]).astype(np.bool_)

    if args.sfr:
        pop_tbl = None
        va_pop_f = va_pop_k4 = va_pop_k7 = te_pop = None
    else:
        pop_tbl = CausalAgePopTable(store, all_tr_tags)
        va_pop_f = pop_tbl.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['fresh'])
        va_pop_k4 = pop_tbl.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['k4'])
        va_pop_k7 = pop_tbl.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['k7'])
        te_pop = pop_tbl.lookup(te.item, te.day_np, te.c_off_np, max_cut_day=CUT_DAYS['fresh'])

    va_x2_f = np.asarray(np.load(store / 'val/xcand_x2ext.npy'), dtype=np.float16)
    va_x2_k4 = np.asarray(np.load(store / 'val/xcand_x2ext_k4.npy'), dtype=np.float16)
    va_x2_k7 = np.asarray(np.load(store / 'val/xcand_x2ext_k7.npy'), dtype=np.float16)
    te_x2 = np.asarray(np.load(store / 'test/xcand_x2ext.npy'), dtype=np.float16)
    va_cf = np.asarray(np.load(store / 'val/xcand_cf18.npy'), dtype=np.float16)
    te_cf = np.asarray(np.load(store / 'test/xcand_cf18.npy'), dtype=np.float16)
    va_moda = np.asarray(np.load(store / 'val/modA_v2.npy'), dtype=np.float16)
    te_moda = np.asarray(np.load(store / 'test/modA_v2.npy'), dtype=np.float16)

    tr_x2 = SplitMmapConcat([store / t / 'xcand_x2ext_e0.npy' for t in tr_tags])
    tr_moda = SplitMmapConcat([store / t / 'modA_v2_e0.npy' for t in tr_tags])
    tr_cf = SplitMmapConcat([store / t / 'xcand_cf18.npy' for t in tr_tags])

    if args.v3_features:
        va_v3_f = PairConcatView(
            np.asarray(np.load(store / 'val/f5_hawkes_28d.npy'), dtype=np.float16),
            np.asarray(np.load(store / 'val/svd64_16d.npy'), dtype=np.float16),
        )
        va_v3_k4 = PairConcatView(
            np.asarray(np.load(store / 'val/f5_hawkes_28d_k4.npy'), dtype=np.float16),
            np.asarray(np.load(store / 'val/svd64_16d_k4.npy'), dtype=np.float16),
        )
        va_v3_k7 = PairConcatView(
            np.asarray(np.load(store / 'val/f5_hawkes_28d_k7.npy'), dtype=np.float16),
            np.asarray(np.load(store / 'val/svd64_16d_k7.npy'), dtype=np.float16),
        )
        te_v3 = PairConcatView(
            np.asarray(np.load(store / 'test/f5_hawkes_28d.npy'), dtype=np.float16),
            np.asarray(np.load(store / 'test/svd64_16d.npy'), dtype=np.float16),
        )
        tr_v3 = PairConcatView(
            SplitMmapConcat([store / t / 'f5_hawkes_28d_e0.npy' for t in tr_tags]),
            SplitMmapConcat([store / t / 'svd64_16d.npy' for t in tr_tags]),
        )
    else:
        va_v3_f = va_v3_k4 = va_v3_k7 = te_v3 = tr_v3 = None

    ref_oof_arr = None
    feed_w_arr = None
    if args.ref_oof:
        ref_paths = [Path(p.strip()) for p in args.ref_oof.split(',') if p.strip()]
        ref_oof_arr, feed_w_arr = _load_ref_oof_and_boost_weights(tr, ref_paths, args.boost_alpha)
        print(
            f'[v4:{args.tag}] Loaded OOF ref ({len(ref_paths)} files) | ncl_w={args.ncl_w} floor={args.ncl_floor} boost_alpha={args.boost_alpha}',
            flush=True,
        )

    v3_dim = N_V3_FEATURES if args.v3_features else 0
    model = ApexRankerV4(
        d=args.d,
        heads=args.heads,
        n_hist_layers=args.n_hist,
        n_main_layers=args.n_main,
        retr_k=args.retr_k,
        dropout=args.dropout,
        v3_dim=v3_dim,
        pal_pos_bias=args.pal_pos_bias,
        sfr=args.sfr,
        diff_head=args.diff_head,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=args.wd)
    n_params = sum(p.numel() for p in model.parameters())

    fit_mask = ~hold_tr
    if args.oof_fold in (0, 1):
        oof_m = _user_oof_mask(tr.user_id, tr.feed_id, args.oof_fold)
        train_feeds = np.flatnonzero(fit_mask & ~oof_m)
        hold_feeds = np.flatnonzero(oof_m)
    else:
        train_feeds = np.flatnonzero(fit_mask)
        hold_feeds = None

    rand_pool = train_feeds[tr_dom[train_feeds] > 0.5]
    steps_per_ep = max(1, len(train_feeds) // args.batch_feeds)
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_ep * args.epochs
    warmup = min(1000, max(50, total_steps // 20))

    ckpt_p = out_dir / f'ckpt_{args.tag}.pt'
    best_p = out_dir / f'best_{args.tag}.pt'
    metrics_p = out_dir / f'metrics_{args.tag}.jsonl'

    start_step, best_j, best_step, no_improve = 0, -1.0, 0, 0
    if ckpt_p.exists():
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        model.load_state_dict(ck['model'])
        ema_model.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt'])
        start_step = int(ck['step'])
        best_j = float(ck.get('best_j', -1.0))
        best_step = int(ck.get('best_step', 0))
        no_improve = int(ck.get('no_improve', 0))
        print(f'[v4] Resumed {args.tag} from step {start_step}/{total_steps} (best_j={best_j:.6f})', flush=True)

    rng = np.random.default_rng(args.seed + start_step)
    gen = torch.Generator(device=device).manual_seed(args.seed + 1000 + start_step)
    step = start_step
    stop_early = False
    if start_step and 'rng' in ck:
        rng.bit_generator.state = ck['rng']
        gen.set_state(ck['generator'].cpu())
        torch.set_rng_state(ck['torch_rng'].cpu())
        if device.type == 'cuda':
            torch.cuda.set_rng_state(ck['cuda_rng'].cpu(), device)
        stop_early = ck['stop_early']
    tr_pop = None

    print(
        f'[v4] Starting {args.tag} (ApexRankerV4 d={args.d} n_main={args.n_main} params={n_params / 1e6:.2f}M total_steps={total_steps} v3={args.v3_features} pal={args.pal_pos_bias} ncl={args.ncl_w} boost={args.boost_alpha})',
        flush=True,
    )
    for ep in range(args.epochs):
        if stop_early:
            break
        ep_start_step = ep * steps_per_ep
        if ep_start_step + steps_per_ep <= start_step:
            continue
        tr_pop = None
        gc.collect()
        if args.draws > 1:
            draw = ep % args.draws
            tr_x2 = SplitMmapConcat([store / t / f'xcand_x2ext_e{draw}.npy' for t in tr_tags])
            tr_moda = SplitMmapConcat([store / t / f'modA_v2_e{draw}.npy' for t in tr_tags])
        epoch_rng = np.random.default_rng([args.seed, ep, 41])
        tr_pop = None if pop_tbl is None else pop_tbl.lookup(tr.item, tr.day_np, tr.c_off_np, sample_lag_rng=epoch_rng)
        perm = epoch_rng.permutation(train_feeds)

        for bi in range(0, len(perm) - args.batch_feeds + 1, args.batch_feeds):
            cur_global = ep_start_step + (bi // args.batch_feeds)
            if cur_global < start_step:
                continue
            if step >= total_steps:
                break

            fi = perm[bi : bi + args.batch_feeds]
            lr_now, aux_scale = wsd_lr_and_aux(step, total_steps, args.lr, warmup=warmup, cool_share=args.cool_share)
            if aux_scale < 1.0 and args.cool_dose > 0 and len(rand_pool) >= args.batch_feeds:
                if rng.random() < args.cool_dose:
                    fi = rng.choice(rand_pool, size=args.batch_feeds, replace=False)

            for pg in opt.param_groups:
                pg['lr'] = lr_now

            b = _gather_batch_v2(
                tr,
                tables,
                fi,
                dom=tr_dom,
                order_w=tr_ow,
                pop_arr=tr_pop,
                x2_arr=tr_x2,
                cf_arr=tr_cf,
                moda_arr=tr_moda,
                v3_arr=tr_v3,
                device=device,
            )

            ref_b = None
            fw_b = None
            if ref_oof_arr is not None:
                raw_M = b['cm'].shape[1]
                ref_np = np.zeros((len(fi), raw_M), dtype=np.float32)
                for ii, fidx in enumerate(fi):
                    a0, b0 = int(tr.c_off_np[fidx]), int(tr.c_off_np[fidx + 1])
                    ref_np[ii, : b0 - a0] = ref_oof_arr[a0:b0]
                ref_b = torch.from_numpy(ref_np).to(device)
                fw_b = torch.from_numpy(feed_w_arr[fi]).to(device)

            b = apply_test_shift_augmentation(b, cand_drop=args.cand_drop, hist_cut=args.hist_cut, gen=gen)
            orig_M = b['cm'].shape[1]
            b = inject_berkson_deep_negatives(b, inj_prob=args.berkson_inj_prob, inj_k=args.berkson_inj_k, gen=gen)
            b = apply_private_block_dropout(
                b,
                pop_drop=args.pop_drop,
                x2_drop=args.x2_drop,
                cf_drop=args.cf_drop,
                h_emb_drop=args.h_emb_drop,
                gen=gen,
            )
            apply_v2_moda_dropout(b, args.moda_fut_drop, v3_svd_drop=args.cf_drop, gen=gen)

            model.train()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                score, order = model(b, return_aux=True)
                if args.pal_pos_bias:
                    exam_b = model.pal_exam_bias(b)
                    if args.pal_prod_gate:
                        exam_b = exam_b * b['order_w'].clamp(0, 1)[:, None]
                    score_clk = score + exam_b
                else:
                    exam_b = None
                    score_clk = score

                if args.gain_loss:
                    loss = gain_list_loss(score_clk[:, :orig_M], b['tgt'][:, :orig_M], b['cm'][:, :orig_M])
                else:
                    loss = click_vs_negatives_loss(score_clk, b['tgt'], b['cm'])
                if args.within_cat_w > 0:
                    loss = loss + args.within_cat_w * within_category_loss(score_clk, b['c_cat'], b['tgt'], b['cm'])
                if args.lambda_w > 0:
                    loss = loss + args.lambda_w * exact_lambdarank_loss(score_clk, b['tgt'], b['cm'], feed_weight=fw_b)
                if exam_b is not None:
                    loss = loss + 0.005 * exam_b.pow(2).mean()
                if args.ncl_w > 0 and ref_b is not None:
                    loss = loss + args.ncl_w * ncl_correlation_penalty(
                        score[:, :orig_M], ref_b, b['cm'][:, :orig_M], corr_floor=args.ncl_floor
                    )
                if args.aux_w > 0:
                    loss = loss + (aux_scale * args.aux_w) * order_prefix_loss(
                        order, b['pos'], b['cm'], tau=10.0, order_weight=b['order_w']
                    )
                if args.aux_cat_w > 0:
                    loss = loss + (aux_scale * args.aux_cat_w) * order_cat_loss(
                        order, b['pos'], b['c_cat'], b['cm'], tau=3.0, order_weight=b['order_w']
                    )
                if args.diff_head and args.diff_w > 0:
                    loss = loss + (aux_scale * args.diff_w) * model.diff_aux_loss(b, gen=gen)
                if args.ssl_w > 0:
                    if args.ssl_vt > 0 and (step % args.ssl_vt == 0):
                        sp_u = te if (step // args.ssl_vt) % 2 == 0 else va
                        fi_u = rng.integers(0, sp_u.nf, size=min(args.batch_feeds, sp_u.nf))
                        bu = _gather_batch_v2(
                            sp_u,
                            tables,
                            fi_u,
                            dom=np.ones(sp_u.nf, dtype=np.float32),
                            order_w=None,
                            pop_arr=None,
                            x2_arr=(te_x2 if sp_u is te else va_x2_f) if args.future_x2_vt_w > 0 else None,
                            cf_arr=None,
                            moda_arr=(te_moda if sp_u is te else va_moda) if args.future_x2_vt_w > 0 else None,
                            v3_arr=(te_v3 if sp_u is te else va_v3_f)
                            if (args.v3_features and args.future_x2_vt_w > 0)
                            else None,
                            device=device,
                        )
                        loss = loss + args.ssl_w * model.ssl_loss(bu, gen=gen)
                        if args.future_x2_vt_w > 0:
                            loss = loss + args.future_x2_vt_w * model.future_x2_loss(bu)
                    else:
                        loss = loss + args.ssl_w * model.ssl_loss(b, gen=gen)

            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                step += 1
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                dec = min(args.ema, (1.0 + step) / (10.0 + step))
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(dec).add_(pm, alpha=1.0 - dec)

            step += 1
            if step % 500 == 0 or step == total_steps:
                print(
                    f'[v4:{args.tag}] step {step}/{total_steps} (ep {ep + 1}) loss={float(loss.item()):.4f} lr={lr_now:.2e} aux={aux_scale:.2f} elapsed={time.time() - t0:.0f}s',
                    flush=True,
                )

            if step % args.val_every == 0 or step == total_steps:
                p4 = predict_split_v2_fp32(
                    ema_model,
                    va,
                    tables,
                    dom_val=1.0,
                    pop_arr=va_pop_k4,
                    x2_arr=va_x2_k4,
                    cf_arr=va_cf,
                    moda_arr=va_moda,
                    v3_arr=va_v3_k4,
                    device=device,
                )
                p7 = predict_split_v2_fp32(
                    ema_model,
                    va,
                    tables,
                    dom_val=1.0,
                    pop_arr=va_pop_k7,
                    x2_arr=va_x2_k7,
                    cf_arr=va_cf,
                    moda_arr=va_moda,
                    v3_arr=va_v3_k7,
                    device=device,
                )
                poff = predict_split_v2_fp32(
                    ema_model,
                    va,
                    tables,
                    dom_val=1.0,
                    pop_arr=va_pop_k7,
                    x2_arr=va_x2_k7,
                    cf_arr=va_cf,
                    moda_arr=va_moda,
                    v3_arr=va_v3_k7,
                    device=device,
                    x2_off_mode='full',
                )
                evaluate = _early_score if args.early_selection else _eval_scored
                m4, m7, moff = (evaluate(va, df) for df in (p4, p7, poff))
                j_sc = 0.25 * m4 + 0.55 * m7 + 0.20 * moff
                if np.isfinite(j_sc) and j_sc > best_j + 1e-6:
                    best_j, best_step, no_improve = j_sc, step, 0
                    torch.save(ema_model.state_dict(), best_p.with_suffix('.tmp'))
                    best_p.with_suffix('.tmp').replace(best_p)
                else:
                    no_improve += 1
                rec = {
                    'step': step,
                    'ep': ep + 1,
                    'val_k4_pub': round(m4, 6),
                    'val_k7_priv': round(m7, 6),
                    'val_k7_x2off': round(moff, 6),
                    'J': round(j_sc, 6),
                    'best_step': best_step,
                    'no_improve': no_improve,
                    'elapsed_sec': round(time.time() - t0, 1),
                }
                with metrics_p.open('a') as mf:
                    mf.write(json.dumps(rec) + '\n')
                print(
                    f'[v4-val:{args.tag}] step={step} pub_k4={m4:.6f} priv_k7={m7:.6f} x2off={moff:.6f} J={j_sc:.6f} (best={best_step}, no_imp={no_improve})',
                    flush=True,
                )
                if best_j > 0 and (
                    not np.isfinite(j_sc) or (args.collapse_drop > 0 and j_sc < best_j - args.collapse_drop)
                ):
                    stop_early = True
                elif args.early_stop_patience > 0 and no_improve >= args.early_stop_patience:
                    stop_early = True
                state = {
                    'model': model.state_dict(),
                    'ema': ema_model.state_dict(),
                    'opt': opt.state_dict(),
                    'step': step,
                    'best_j': best_j,
                    'best_step': best_step,
                    'no_improve': no_improve,
                    'stop_early': stop_early,
                    'rng': rng.bit_generator.state,
                    'generator': gen.get_state(),
                    'torch_rng': torch.get_rng_state(),
                    'cuda_rng': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                }
                torch.save(state, ckpt_p.with_suffix('.tmp'))
                ckpt_p.with_suffix('.tmp').replace(ckpt_p)
                if args.gdrive_dir:
                    try:
                        subprocess.run(
                            ['rclone', 'copy', str(out_dir), args.gdrive_dir, '--transfers', '4', '--quiet'],
                            timeout=120,
                            check=False,
                        )
                    except Exception as exc:
                        print(f'[v4-sync:{args.tag}] warn: {exc}', flush=True)
                if stop_early:
                    break

    if best_p.exists():
        ema_model.load_state_dict(torch.load(best_p, map_location=device, weights_only=True))

    metrics = {}
    exports = {}
    for rname, sp_r, pop_r, x2_r, cf_r, moda_r, v3_r, xoff in (
        ('val', va, va_pop_f, va_x2_f, va_cf, va_moda, va_v3_f, None),
        ('val_k4', va, va_pop_k4, va_x2_k4, va_cf, va_moda, va_v3_k4, None),
        ('val_k7', va, va_pop_k7, va_x2_k7, va_cf, va_moda, va_v3_k7, None),
        ('val_k7_x2off', va, va_pop_k7, va_x2_k7, va_cf, va_moda, va_v3_k7, 'full'),
        ('test', te, te_pop, te_x2, te_cf, te_moda, te_v3, None),
        ('test_x2off', te, te_pop, te_x2, te_cf, te_moda, te_v3, 'full'),
    ):
        df = predict_split_v2_fp32(
            ema_model,
            sp_r,
            tables,
            dom_val=1.0,
            pop_arr=pop_r,
            x2_arr=x2_r,
            cf_arr=cf_r,
            moda_arr=moda_r,
            v3_arr=v3_r,
            device=device,
            x2_off_mode=xoff,
        )
        p_out = out_dir / f'{args.tag}_{rname}.parquet'
        df.write_parquet(p_out)
        exports[rname] = str(p_out)
        if rname.startswith('val'):
            metrics[rname] = round(_eval_scored(va, df), 6)

    if hold_feeds is not None and len(hold_feeds) > 0:
        df_oof = predict_split_v2_fp32(
            ema_model,
            tr,
            tables,
            dom_val=1.0,
            pop_arr=tr_pop,
            x2_arr=tr_x2,
            cf_arr=tr_cf,
            moda_arr=tr_moda,
            v3_arr=tr_v3,
            device=device,
            feed_indices=hold_feeds,
        )
        p_oof = out_dir / f'{args.tag}_train_oof_f{args.oof_fold}.parquet'
        df_oof.write_parquet(p_oof)
        exports[f'train_oof_f{args.oof_fold}'] = str(p_oof)

    res = {
        'tag': args.tag,
        'arch': 'apex_v4',
        'd': args.d,
        'n_main': args.n_main,
        'seed': args.seed,
        'v3_features': bool(args.v3_features),
        'pal_pos_bias': bool(args.pal_pos_bias),
        'gain_loss': args.gain_loss,
        'draws': args.draws,
        'pal_prod_gate': args.pal_prod_gate,
        'ncl_w': args.ncl_w,
        'boost_alpha': args.boost_alpha,
        'steps': step,
        'best_step': best_step,
        'metrics': metrics,
        'elapsed_sec': round(time.time() - t0, 1),
        'exports': exports,
    }
    (out_dir / f'result_{args.tag}.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)
    if args.gdrive_dir:
        try:
            subprocess.run(
                ['rclone', 'copy', str(out_dir), args.gdrive_dir, '--transfers', '4', '--quiet'],
                timeout=300,
                check=False,
            )
        except Exception as exc:
            print(f'[v4-sync:{args.tag}] warn: {exc}', flush=True)
    return res


if __name__ == '__main__':
    train_v4()
