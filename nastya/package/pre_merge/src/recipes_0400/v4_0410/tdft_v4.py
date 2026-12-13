from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from ln import data as LN_D
from recipes_0400.common.constants import CUT_DAYS
from recipes_0400.common.metrics import break_ties_fp32
from recipes_0400.r1_unified_fusion.agepop_12d import CausalAgePopTable
from recipes_0400.r1_unified_fusion.hist_restore import apply_hist_restore, build_hist_restore_maps
from recipes_0400.v2_0406.module_b_hstu_rankformer import build_v2_model
from recipes_0400.v2_0406.train_v2 import (
    N_V3_FEATURES,
    PairConcatView,
    _gather_batch_v2,
    apply_v2_moda_dropout,
    predict_split_v2_fp32,
)
from recipes_0400.v3_0410.tdft_v3 import _eval_scored_arr, align_teacher_parquet, soft_listnet_kl
from recipes_0400.v4_0410.apex_ranker_v4 import ApexRankerV4


def dual_temp_listnet_kl(
    scores: torch.Tensor, teacher: torch.Tensor, cm: torch.Tensor, t_sharp: float = 0.85, t_smooth: float = 1.50
) -> torch.Tensor:
    return 0.65 * soft_listnet_kl(scores, teacher, cm, temp=t_sharp) + 0.35 * soft_listnet_kl(
        scores, teacher, cm, temp=t_smooth
    )


def _build_any_model(args) -> torch.nn.Module:
    v3_dim = N_V3_FEATURES if args.v3_features else 0
    if args.arch == 'apex_v4':
        return ApexRankerV4(
            d=args.d, heads=args.heads, n_main_layers=args.n_main, v3_dim=v3_dim, pal_pos_bias=args.pal_pos_bias
        )
    return build_v2_model(args.arch, d=args.d, v3_dim=v3_dim, pal_pos_bias=args.pal_pos_bias)


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--store', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--teacher-val', required=True)
    ap.add_argument('--teacher-test', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--arch', choices=['apex_v4', 'xdec_v2', 'joint_v2'], required=True)
    ap.add_argument('--d', type=int, default=384)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--n-main', type=int, default=4)
    ap.add_argument('--v3-features', action='store_true')
    ap.add_argument('--pal-pos-bias', action='store_true')
    ap.add_argument('--k-folds', type=int, default=4)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--batch-feeds', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3.5e-5)
    ap.add_argument('--wd', type=float, default=0.02)
    ap.add_argument('--ema', type=float, default=0.995)
    ap.add_argument('--x2off-kd-prob', type=float, default=0.35)
    ap.add_argument('--seed', type=int, default=95)
    ap.add_argument('--gdrive-dir', default='')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return ap.parse_args(argv)


def run_tdft_v4(argv=None) -> dict:
    args = parse_args(argv)
    t0 = time.time()
    device = torch.device(args.device)
    use_bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    data_dir, store, out_dir = Path(args.data), Path(args.store), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_tags = LN_D.train_tags()

    restore_dir = store / 'hist_restore_r1'
    if not (restore_dir / 'restore_meta.json').exists():
        build_hist_restore_maps(store, tr_tags, restore_dir)

    data_dev = (
        device
        if (device.type == 'cuda' and torch.cuda.get_device_properties(device).total_memory >= 40 * (1024**3))
        else torch.device('cpu')
    )
    tables = LN_D.Tables(data_dir, ['train', 'val', 'test'], device=data_dev)
    va = LN_D.Split(store, ['val'], tables.off['val'], data_dev, with_items=True, with_hitem=False)
    te = LN_D.Split(store, ['test'], tables.off['test'], data_dev, with_items=True, with_hitem=False)
    for sp, name in ((va, 'val'), (te, 'test')):
        h_np = sp.h_eidx.cpu().numpy()
        sp.h_eidx.copy_(
            torch.from_numpy(apply_hist_restore(h_np, restore_dir / f'{name}.npz', tables.off['train'])).to(data_dev)
        )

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
    else:
        va_v3_f = va_v3_k4 = va_v3_k7 = te_v3 = None

    t_va = align_teacher_parquet(va, Path(args.teacher_val))
    t_te = align_teacher_parquet(te, Path(args.teacher_test))

    base_model = _build_any_model(args).to(device)
    base_model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True), strict=False)

    b_m4 = _eval_scored_arr(
        va,
        predict_split_v2_fp32(
            base_model,
            va,
            tables,
            dom_val=1.0,
            pop_arr=va_pop_k4,
            x2_arr=va_x2_k4,
            cf_arr=va_cf,
            moda_arr=va_moda,
            v3_arr=va_v3_k4,
            device=device,
        )['score'].to_numpy(),
    )
    b_m7 = _eval_scored_arr(
        va,
        predict_split_v2_fp32(
            base_model,
            va,
            tables,
            dom_val=1.0,
            pop_arr=va_pop_k7,
            x2_arr=va_x2_k7,
            cf_arr=va_cf,
            moda_arr=va_moda,
            v3_arr=va_v3_k7,
            device=device,
        )['score'].to_numpy(),
    )
    b_moff = _eval_scored_arr(
        va,
        predict_split_v2_fp32(
            base_model,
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
        )['score'].to_numpy(),
    )
    print(f'[TDFT_v4:{args.tag}] BASE: k4={b_m4:.6f} k7={b_m7:.6f} x2off={b_moff:.6f}', flush=True)

    va_u_fold = (
        np.abs(va.user_id.astype(np.int64)) * np.int64(2654435761) + va.feed_id.astype(np.int64) * (va.user_id == 0)
    ) % args.k_folds
    va_dom1, te_dom1 = np.ones(va.nf, dtype=np.float32), np.ones(te.nf, dtype=np.float32)
    oof_val = {r: np.zeros(len(va.item), dtype=np.float64) for r in ('val', 'val_k4', 'val_k7', 'val_k7_x2off')}
    te_acc = {r: np.zeros(len(te.item), dtype=np.float64) for r in ('test', 'test_x2off')}

    def _gather_t(sp: LN_D.Split, t_arr: np.ndarray, fi: np.ndarray, M_max: int) -> torch.Tensor:
        out = np.zeros((len(fi), M_max), dtype=np.float32)
        for i, fidx in enumerate(fi):
            a, b = int(sp.c_off_np[fidx]), int(sp.c_off_np[fidx + 1])
            out[i, : b - a] = t_arr[a:b]
        return torch.from_numpy(out).to(device)

    for fk in range(args.k_folds):
        tf0 = time.time()
        model = copy.deepcopy(base_model).to(device).train()
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=args.wd)

        va_tr_f = np.flatnonzero(va_u_fold != fk)
        va_ho_f = np.flatnonzero(va_u_fold == fk)
        te_all_f = np.arange(te.nf, dtype=np.int64)
        rng = np.random.default_rng(args.seed + 100 * fk)
        gen = torch.Generator(device=device).manual_seed(args.seed + 1000 + fk)

        plan = []
        for _ in range(args.epochs):
            vp, tp = rng.permutation(va_tr_f), rng.permutation(te_all_f)
            eb = [
                ('val', vp[a : a + args.batch_feeds])
                for a in range(0, len(vp), args.batch_feeds)
                if len(vp[a : a + args.batch_feeds]) >= 4
            ]
            eb += [
                ('test', tp[a : a + args.batch_feeds])
                for a in range(0, len(tp), args.batch_feeds)
                if len(tp[a : a + args.batch_feeds]) >= 4
            ]
            plan.extend(eb[i] for i in rng.permutation(len(eb)))

        total_steps = len(plan)
        warmup = max(20, total_steps // 15)
        for st_idx, (src, fi) in enumerate(plan):
            lr_now = args.lr * (
                (st_idx + 1) / warmup
                if st_idx < warmup
                else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (st_idx - warmup) / max(1, total_steps - warmup)))
            )
            for pg in opt.param_groups:
                pg['lr'] = lr_now
            xoff = 'full' if (args.x2off_kd_prob > 0 and rng.random() < args.x2off_kd_prob) else None
            if src == 'val':
                b = _gather_batch_v2(
                    va,
                    tables,
                    fi,
                    dom=va_dom1,
                    order_w=None,
                    pop_arr=va_pop_k4,
                    x2_arr=va_x2_k4,
                    cf_arr=va_cf,
                    moda_arr=va_moda,
                    v3_arr=va_v3_k4,
                    device=device,
                    x2_off_mode=xoff,
                )
                t_b = _gather_t(va, t_va, fi, b['cm'].shape[1])
            else:
                b = _gather_batch_v2(
                    te,
                    tables,
                    fi,
                    dom=te_dom1,
                    order_w=None,
                    pop_arr=te_pop,
                    x2_arr=te_x2,
                    cf_arr=te_cf,
                    moda_arr=te_moda,
                    v3_arr=te_v3,
                    device=device,
                    x2_off_mode=xoff,
                )
                t_b = _gather_t(te, t_te, fi, b['cm'].shape[1])
            apply_v2_moda_dropout(b, 0.20, v3_svd_drop=0.15, gen=gen)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = dual_temp_listnet_kl(model(b, return_aux=False), t_b, b['cm'])
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    dec = min(args.ema, (1.0 + st_idx) / (10.0 + st_idx))
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.mul_(dec).add_(pm, alpha=1.0 - dec)

        ho_rows = va.rows_of(va_ho_f)
        for rname, pop_r, x2_r, v3_r, xoff in (
            ('val', va_pop_f, va_x2_f, va_v3_f, None),
            ('val_k4', va_pop_k4, va_x2_k4, va_v3_k4, None),
            ('val_k7', va_pop_k7, va_x2_k7, va_v3_k7, None),
            ('val_k7_x2off', va_pop_k7, va_x2_k7, va_v3_k7, 'full'),
        ):
            oof_val[rname][ho_rows] = predict_split_v2_fp32(
                ema_model,
                va,
                tables,
                dom_val=1.0,
                pop_arr=pop_r,
                x2_arr=x2_r,
                cf_arr=va_cf,
                moda_arr=va_moda,
                v3_arr=v3_r,
                device=device,
                x2_off_mode=xoff,
                feed_indices=va_ho_f,
            )['score'].to_numpy()
        for rname, xoff in (('test', None), ('test_x2off', 'full')):
            te_acc[rname] += predict_split_v2_fp32(
                ema_model,
                te,
                tables,
                dom_val=1.0,
                pop_arr=te_pop,
                x2_arr=te_x2,
                cf_arr=te_cf,
                moda_arr=te_moda,
                v3_arr=te_v3,
                device=device,
                x2_off_mode=xoff,
            )['score'].to_numpy() / float(args.k_folds)
        print(f'[TDFT_v4:{args.tag}] fold {fk}/{args.k_folds} done in {time.time() - tf0:.1f}s', flush=True)

    va_fids, te_fids = np.repeat(va.feed_id, va.M_np), np.repeat(te.feed_id, te.M_np)
    metrics = {}
    for rname, arr in oof_val.items():
        clean = break_ties_fp32(va_fids, va.item, arr)
        pl.DataFrame({'feed_id': va_fids, 'item_id': va.item, 'score': clean}).write_parquet(
            out_dir / f'{args.tag}_{rname}.parquet'
        )
        metrics[rname] = round(_eval_scored_arr(va, clean), 6)
    for rname, arr in te_acc.items():
        clean = break_ties_fp32(te_fids, te.item, arr)
        pl.DataFrame({'feed_id': te_fids, 'item_id': te.item, 'score': clean}).write_parquet(
            out_dir / f'{args.tag}_{rname}.parquet'
        )

    res = {
        'tag': args.tag,
        'arch': args.arch,
        'd': args.d,
        'base_metrics': {'val_k4': round(b_m4, 6), 'val_k7': round(b_m7, 6), 'val_k7_x2off': round(b_moff, 6)},
        'tdft_metrics': metrics,
        'delta': {
            'val_k4': round(metrics['val_k4'] - b_m4, 6),
            'val_k7': round(metrics['val_k7'] - b_m7, 6),
            'val_k7_x2off': round(metrics['val_k7_x2off'] - b_moff, 6),
        },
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
    run_tdft_v4()
