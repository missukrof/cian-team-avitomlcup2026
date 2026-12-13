from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from ln import data as LN_D
from recipes_0400.common.constants import CUT_DAYS
from recipes_0400.r1_unified_fusion.agepop_12d import CausalAgePopTable
from recipes_0400.r1_unified_fusion.hist_restore import apply_hist_restore, build_hist_restore_maps
from recipes_0400.r1_unified_fusion.losses_fusion import (
    apply_private_block_dropout,
    click_vs_negatives_loss,
    ndcg_lambda_loss,
    within_category_loss,
)
from recipes_0400.v2_0406.module_b_hstu_rankformer import build_v2_model
from recipes_0400.v2_0406.train_v2 import (
    N_V3_FEATURES,
    PairConcatView,
    SplitMmapConcat,
    _eval_scored,
    _gather_batch_v2,
    apply_v2_moda_dropout,
    inject_berkson_deep_negatives,
    predict_split_v2_fp32,
)


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--store', required=True)
    ap.add_argument('--ckpt', required=True, help='Trained EMA checkpoint best_<tag>.pt')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--arch', choices=['xdec_v2', 'joint_v2'], required=True)
    ap.add_argument('--d', type=int, default=384)
    ap.add_argument('--v3-features', action='store_true')
    ap.add_argument('--pal-pos-bias', action='store_true')
    ap.add_argument(
        '--min-m', type=int, default=0, help='Optional min feed length M (e.g. 100 for Long-Feed Specialist)'
    )
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--batch-feeds', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3.5e-5)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--ema', type=float, default=0.998)
    ap.add_argument('--x2-drop', type=float, default=0.50)
    ap.add_argument('--moda-fut-drop', type=float, default=0.55)
    ap.add_argument('--within-cat-w', type=float, default=0.60)
    ap.add_argument('--ndcg-w', type=float, default=0.50)
    ap.add_argument('--berkson-inj-prob', type=float, default=0.25)
    ap.add_argument('--berkson-inj-k', type=int, default=16)
    ap.add_argument('--val-every', type=int, default=1500)
    ap.add_argument('--early-stop-patience', type=int, default=4)
    ap.add_argument('--seed', type=int, default=91)
    ap.add_argument('--gdrive-dir', default='')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return ap.parse_args(argv)


def run_rand_long_ft(argv=None) -> dict:
    args = parse_args(argv)
    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    use_bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()

    data_dir = Path(args.data)
    store = Path(args.store)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_tags = LN_D.train_tags()

    restore_dir = store / 'hist_restore_r1'
    if not (restore_dir / 'restore_meta.json').exists():
        build_hist_restore_maps(store, tr_tags, restore_dir)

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
    hold_tr = np.concatenate([np.load(store / t / 'hold_e11.npy') for t in tr_tags]).astype(np.bool_)
    tr_tgt_np = tr.c_tgt.cpu().numpy()
    has_clk = np.add.reduceat((tr_tgt_np > 0.5).astype(np.int32), tr.c_off_np[:-1]) > 0

    sel_mask = (tr_dom > 0.5) & (~hold_tr) & has_clk & (tr.M_np >= args.min_m)
    train_feeds = np.flatnonzero(sel_mask)
    print(f'[rand_ft:{args.tag}] Selected {len(train_feeds)} pure-random train feeds (min_m={args.min_m})', flush=True)

    pop_tbl = CausalAgePopTable(store, tr_tags)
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

    v3_dim = N_V3_FEATURES if args.v3_features else 0
    model = build_v2_model(args.arch, d=args.d, v3_dim=v3_dim, pal_pos_bias=args.pal_pos_bias).to(device)
    ck = torch.load(args.ckpt, map_location=device, weights_only=True)
    res_l = model.load_state_dict(ck, strict=False)
    assert all('future_x2_head' in k or 'pal_' in k for k in res_l.missing_keys) and not res_l.unexpected_keys, res_l

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=args.wd)

    best_p = out_dir / f'best_{args.tag}.pt'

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
    b4, b7, boff = _eval_scored(va, p4), _eval_scored(va, p7), _eval_scored(va, poff)
    best_j = 0.25 * b4 + 0.55 * b7 + 0.20 * boff
    best_step = 0
    torch.save(ema_model.state_dict(), best_p)
    print(f'[rand_ft:{args.tag}] step=0 BASE k4={b4:.6f} k7={b7:.6f} x2off={boff:.6f} J={best_j:.6f}', flush=True)

    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed + 1000)
    steps_per_ep = max(1, len(train_feeds) // args.batch_feeds)
    total_steps = steps_per_ep * args.epochs
    warmup = max(50, total_steps // 15)

    step = 0
    no_imp = 0
    stop_early = False
    for ep in range(args.epochs):
        if stop_early:
            break
        tr_pop = pop_tbl.lookup(tr.item, tr.day_np, tr.c_off_np, sample_lag_rng=rng)
        perm = rng.permutation(train_feeds)
        for bi in range(0, len(perm) - args.batch_feeds + 1, args.batch_feeds):
            fi = perm[bi : bi + args.batch_feeds]
            lr_now = args.lr * (
                (step + 1) / warmup
                if step < warmup
                else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))
            )
            for pg in opt.param_groups:
                pg['lr'] = lr_now

            b = _gather_batch_v2(
                tr,
                tables,
                fi,
                dom=tr_dom,
                order_w=None,
                pop_arr=tr_pop,
                x2_arr=tr_x2,
                cf_arr=tr_cf,
                moda_arr=tr_moda,
                v3_arr=tr_v3,
                device=device,
            )
            b = inject_berkson_deep_negatives(b, inj_prob=args.berkson_inj_prob, inj_k=args.berkson_inj_k, gen=gen)
            b = apply_private_block_dropout(
                b, pop_drop=0.60, x2_drop=args.x2_drop, cf_drop=0.25, h_emb_drop=0.15, gen=gen
            )
            apply_v2_moda_dropout(b, args.moda_fut_drop, v3_svd_drop=0.25, gen=gen)

            model.train()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                score = model(b, return_aux=False)

                if args.pal_pos_bias and hasattr(model, 'pal_exam_bias'):
                    exam_b = model.pal_exam_bias(b)
                    score_clk = score + exam_b
                else:
                    exam_b = None
                    score_clk = score
                loss = click_vs_negatives_loss(score_clk, b['tgt'], b['cm'])
                if args.within_cat_w > 0:
                    loss = loss + args.within_cat_w * within_category_loss(score_clk, b['c_cat'], b['tgt'], b['cm'])
                if args.ndcg_w > 0:
                    loss = loss + args.ndcg_w * ndcg_lambda_loss(score_clk, b['tgt'], b['cm'])
                if exam_b is not None:
                    loss = loss + 0.005 * exam_b.pow(2).mean()
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                step += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            with torch.no_grad():
                dec = min(args.ema, (1.0 + step) / (10.0 + step))
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(dec).add_(pm, alpha=1.0 - dec)
            step += 1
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
                m4, m7, moff = _eval_scored(va, p4), _eval_scored(va, p7), _eval_scored(va, poff)
                j = 0.25 * m4 + 0.55 * m7 + 0.20 * moff
                if np.isfinite(j) and j > best_j + 1e-6:
                    best_j = j
                    best_step = step
                    no_imp = 0
                    torch.save(ema_model.state_dict(), best_p)
                else:
                    no_imp += 1
                print(
                    f'[rand_ft:{args.tag}] step={step}/{total_steps} k4={m4:.6f} k7={m7:.6f} x2off={moff:.6f} J={j:.6f} (best={best_step}, no_imp={no_imp})',
                    flush=True,
                )
                if args.early_stop_patience > 0 and no_imp >= args.early_stop_patience:
                    stop_early = True
                    break

    ema_model.load_state_dict(torch.load(best_p, map_location=device, weights_only=True), strict=False)
    metrics = {}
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
        df.write_parquet(out_dir / f'{args.tag}_{rname}.parquet')
        if rname.startswith('val'):
            metrics[rname] = round(_eval_scored(va, df), 6)

    res = {
        'tag': args.tag,
        'best_step': best_step,
        'base': {'k4': round(b4, 6), 'k7': round(b7, 6), 'x2off': round(boff, 6)},
        'metrics': metrics,
        'elapsed_sec': round(time.time() - t0, 1),
    }
    (out_dir / f'result_{args.tag}.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)
    if args.gdrive_dir:
        subprocess.run(
            ['rclone', 'copy', str(out_dir), args.gdrive_dir, '--transfers', '4', '--quiet'], timeout=300, check=False
        )
    return res


if __name__ == '__main__':
    run_rand_long_ft()
