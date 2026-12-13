from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from ln import data as LN_D

from recipes_0400.common.constants import CUT_DAYS, scored_feed_mask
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
from recipes_0400.r1_unified_fusion.model_fusion import FusionXDec
from recipes_0400.r1_unified_fusion.train_r1 import (
    _gather_batch,
    _load_extra_concat,
    _user_oof_mask,
    eval_scored_ndcg,
    predict_split_fp32,
)
from recipes_0400.r1_unified_fusion.x2_hist_ext import N_X2_EXT_FEATURES, build_x2_extended_for_store
from recipes_0400.r3_debiased_top3.audit_f4 import f4_calibration_report
from recipes_0400.r3_debiased_top3.detector_v2 import compute_feed_order_features, estimate_p_rand, kish_ess_share
from recipes_0400.r3_debiased_top3.nuisance import (
    DBNExaminationHead,
    ExtendedPositionNuisance,
    click_domain_weights_rd05,
)


def _apply_dom_cdrop(
    b: dict, p_rand: torch.Tensor, prod_keep_rate: float = 0.80, gen: torch.Generator | None = None
) -> dict:
    if prod_keep_rate >= 1.0:
        return b
    out = dict(b)
    cm = b['cm']
    is_pos = b['tgt'] > 0.5
    is_rand_feed = (p_rand > 0.5).unsqueeze(-1)
    keep_neg = torch.rand(cm.shape, device=cm.device, generator=gen) < prod_keep_rate
    out['cm'] = cm & (is_pos | is_rand_feed | keep_neg)
    return out


def run_recipe3(argv=None) -> dict:
    ap = argparse.ArgumentParser(description='Recipe 3: Counterfactual Debiased Ranker (top3 v2)')
    ap.add_argument('--data', required=True)
    ap.add_argument('--store', required=True)
    ap.add_argument('--dom-table', required=True)
    ap.add_argument('--train-tags', default='')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tag', default='r3_debiased_s82')
    ap.add_argument('--mode', choices=('control', 'debiased', 'dbn_debiased'), default='debiased')
    ap.add_argument('--seed', type=int, default=82)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')

    ap.add_argument('--d', type=int, default=320)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--enc-layers', type=int, default=2)
    ap.add_argument('--dec-layers', type=int, default=4)
    ap.add_argument('--use-x2', type=int, default=1)
    ap.add_argument('--use-cf', type=int, default=1)
    ap.add_argument('--x2-draws', type=int, default=4)
    ap.add_argument('--rd-power', type=float, default=0.5)
    ap.add_argument('--rd-floor', type=float, default=0.02)
    ap.add_argument('--dbn-w', type=float, default=0.4)
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--batch-feeds', type=int, default=64)
    ap.add_argument('--lr', type=float, default=4.5e-4)
    ap.add_argument('--warmup', type=int, default=1000)
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--val-every', type=int, default=10000)
    ap.add_argument('--early-stop-drops', type=int, default=3)
    ap.add_argument('--oof-fold', type=int, default=-1)
    args = ap.parse_args(argv)

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device=args.device).manual_seed(args.seed + 55001)

    dev = torch.device(args.device)
    data_dir, store_dir, out_dir = Path(args.data), Path(args.store), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_tags = args.train_tags.split(',') if args.train_tags else LN_D.train_tags()

    restore_dir = store_dir / 'hist_restore_r1'
    if not (restore_dir / 'restore_meta.json').exists():
        build_hist_restore_maps(store_dir, train_tags, restore_dir)
    if args.use_x2 and not (store_dir / 'x2cand_x2ext.json').exists():
        build_x2_extended_for_store(
            store_dir, train_tags, Path(args.dom_table), out_name='x2ext', draws=args.x2_draws, device=args.device
        )
    if args.use_cf and not (store_dir / 'cfcand_cf18.json').exists():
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

    dom_base = np.concatenate([np.load(store_dir / t / 'dom_e11.npy') for t in train_tags]).astype(np.float32)
    hold_tr = np.concatenate([np.load(store_dir / t / 'hold_e11.npy') for t in train_tags]).astype(np.bool_)
    det_feats = compute_feed_order_features(tr.c_off_np, tr.c_pos.cpu().numpy(), tr.c_f.cpu().numpy())
    p_rand_tr = estimate_p_rand(det_feats, existing_p=dom_base)
    ow_tr = (1.0 - p_rand_tr).astype(np.float32)

    rd_w_np = (args.rd_floor + p_rand_tr) ** args.rd_power
    ess = kish_ess_share(rd_w_np)

    agepop = CausalAgePopTable(store_dir, train_tags)
    pop_val_fresh = agepop.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['fresh'])
    pop_val_k4 = agepop.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['k4'])
    pop_val_k7 = agepop.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['k7'])
    pop_test = agepop.lookup(te.item, te.day_np, te.c_off_np, max_cut_day=CUT_DAYS['fresh'])

    x2_val_f = np.asarray(np.load(store_dir / 'val' / 'xcand_x2ext.npy'), np.float16) if args.use_x2 else None
    x2_val_k4 = np.asarray(np.load(store_dir / 'val' / 'xcand_x2ext_k4.npy'), np.float16) if args.use_x2 else None
    x2_val_k7 = np.asarray(np.load(store_dir / 'val' / 'xcand_x2ext_k7.npy'), np.float16) if args.use_x2 else None
    x2_test = np.asarray(np.load(store_dir / 'test' / 'xcand_x2ext.npy'), np.float16) if args.use_x2 else None

    cf_tr = _load_extra_concat(store_dir, train_tags, 'xcand_cf18.npy') if args.use_cf else None
    cf_val = np.asarray(np.load(store_dir / 'val' / 'xcand_cf18.npy'), np.float16) if args.use_cf else None
    cf_test = np.asarray(np.load(store_dir / 'test' / 'xcand_cf18.npy'), np.float16) if args.use_cf else None

    fit_mask = ~hold_tr
    oof_pred_feeds = None
    if args.oof_fold in (0, 1):
        is_vf = _user_oof_mask(tr.user_id, tr.feed_id, args.oof_fold)
        oof_pred_feeds = np.flatnonzero(is_vf)
        fit_mask = fit_mask & ~is_vf
    fit_feeds = np.flatnonzero(fit_mask)

    model = FusionXDec(
        d=args.d,
        heads=args.heads,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        pop_dim=N_POP_FEATURES,
        x2_dim=N_X2_EXT_FEATURES if args.use_x2 else 0,
        cf_dim=N_CF_FEATURES if args.use_cf else 0,
    ).to(dev)
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)

    nuisance = ExtendedPositionNuisance(hidden=48).to(dev) if args.mode in ('debiased', 'dbn_debiased') else None
    dbn_head = DBNExaminationHead(hidden=32).to(dev) if args.mode == 'dbn_debiased' else None

    params = list(model.parameters())
    if nuisance is not None:
        params += list(nuisance.parameters())
    if dbn_head is not None:
        params += list(dbn_head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05, betas=(0.9, 0.98))

    steps_per_ep = max(1, math.ceil(len(fit_feeds) / args.batch_feeds))
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_ep * args.epochs
    use_amp = dev.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)

    ckpt_path = out_dir / f'ckpt_{args.tag}.pt'
    best_ckpt_path = out_dir / f'best_{args.tag}.pt'
    step = 0
    best_score = -1.0
    best_step = 0
    drops_since_best = 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        ok_m = all(torch.isfinite(v).all().item() for v in ck.get('model', {}).values() if torch.is_floating_point(v))
        ok_e = all(torch.isfinite(v).all().item() for v in ck.get('ema', {}).values() if torch.is_floating_point(v))
        if ok_m and ok_e:
            if 'model' in ck:
                model.load_state_dict(ck['model'])
            ema.load_state_dict(ck['ema'])
            if 'opt' in ck:
                opt.load_state_dict(ck['opt'])
            step = int(ck.get('step', 0))
            print(f'[r3] resumed {args.tag} from step {step}/{total_steps}', flush=True)
        else:
            print(
                f'[r3] IGNORING corrupted non-finite checkpoint {ckpt_path}; restarting fresh from step 0', flush=True
            )
    if best_ckpt_path.exists():
        bk = torch.load(best_ckpt_path, map_location='cpu', weights_only=False)
        best_score = float(bk.get('best_score', -1.0))
        best_step = int(bk.get('step', 0))

    print(
        f'[r3] starting {args.tag} (mode={args.mode}, total_steps={total_steps}, ess={ess:.3f}, data_dev={data_dev}, amp={amp_dtype})',
        flush=True,
    )
    model.train()
    pop_tr = None
    x2_tr = None
    stop_early = False
    for ep in range(args.epochs):
        if step >= total_steps or stop_early:
            break
        pop_tr = None
        x2_tr = None
        gc.collect()
        pop_tr = agepop.lookup(tr.item, tr.day_np, tr.c_off_np, sample_lag_rng=rng)
        if args.use_x2:
            draw_idx = ep % max(args.x2_draws, 1)
            x2_tr = _load_extra_concat(store_dir, train_tags, f'xcand_x2ext_e{draw_idx}.npy')
        perm = rng.permutation(fit_feeds)
        for a in range(0, len(perm), args.batch_feeds):
            if step >= total_steps or stop_early:
                break
            fi = perm[a : a + args.batch_feeds]
            if len(fi) < 2:
                continue
            if step < args.warmup:
                lr_mult = float(step + 1) / float(max(args.warmup, 1))
            else:
                prog = float(step - args.warmup) / float(max(total_steps - args.warmup, 1))
                lr_mult = 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
            for pg in opt.param_groups:
                pg['lr'] = args.lr * lr_mult
            b = _gather_batch(
                tr, tables, fi, dom=p_rand_tr, order_w=ow_tr, pop_arr=pop_tr, x2_arr=x2_tr, cf_arr=cf_tr, device=dev
            )
            b = apply_private_block_dropout(b, pop_drop=0.60, x2_drop=0.35, cf_drop=0.25, h_emb_drop=0.15, gen=gen)
            b = _apply_dom_cdrop(b, b['dom'], prod_keep_rate=0.85, gen=gen)

            fw = (
                click_domain_weights_rd05(b['dom'], power=args.rd_power, floor=args.rd_floor)
                if args.mode != 'control'
                else None
            )

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                s_rel, ord_sc = model(b, return_aux=True)
                if nuisance is not None:
                    s_obs, _ = nuisance(s_rel, b['pos'], b['f'][..., 3], b['cm'], b['dom'])
                else:
                    s_obs = s_rel
                loss = (
                    click_vs_negatives_loss(s_obs, b['tgt'], b['cm'], feed_weights=fw)
                    + 0.5 * within_category_loss(s_obs, b['c_cat'], b['tgt'], b['cm'], feed_weights=fw)
                    + 0.3 * ndcg_lambda_loss(s_obs, b['tgt'], b['cm'], feed_weights=fw)
                    + 5.0 * order_prefix_loss(ord_sc, b['pos'], b['cm'], tau=10.0, order_weight=b['order_w'])
                    + 5.0 * order_cat_loss(ord_sc, b['pos'], b['c_cat'], b['cm'], tau=3.0, order_weight=b['order_w'])
                )
                if dbn_head is not None:
                    loss = loss + args.dbn_w * dbn_head.dbn_bce_loss(
                        s_rel,
                        b['pos'],
                        b['f'][..., 3],
                        b['tgt'],
                        b['cm'],
                        b['dom'],
                        feed_weights=fw,
                    )
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                step += 1
                continue
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                gn = torch.nn.utils.clip_grad_norm_(params, 2.0)
                if torch.isfinite(gn):
                    scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(params, 2.0)
                if not torch.isfinite(gn):
                    opt.zero_grad(set_to_none=True)
                    step += 1
                    continue
                opt.step()

            with torch.no_grad():
                ed = min(0.9996, (1.0 + step) / (10.0 + step))
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(ed).add_(pm, alpha=1.0 - ed)
            step += 1
            if step % 500 == 0 or step == 1:
                print(
                    f'[r3] step {step}/{total_steps} (ep {ep + 1}) loss={float(loss.detach()):.4f} elapsed={time.time() - t0:.0f}s',
                    flush=True,
                )
            if step % 2000 == 0:
                torch.save(
                    {
                        'model': model.state_dict(),
                        'ema': ema.state_dict(),
                        'opt': opt.state_dict(),
                        'step': step,
                        'args': vars(args),
                    },
                    ckpt_path,
                )
            if args.val_every > 0 and total_steps >= 5000 and (step == 2000 or (step % args.val_every == 0)):
                vk4_live = eval_scored_ndcg(
                    va,
                    predict_split_fp32(
                        ema, va, tables, dom_val=1.0, pop_arr=pop_val_k4, x2_arr=x2_val_k4, cf_arr=cf_val, device=dev
                    ),
                )
                vk7_live = eval_scored_ndcg(
                    va,
                    predict_split_fp32(
                        ema, va, tables, dom_val=1.0, pop_arr=pop_val_k7, x2_arr=x2_val_k7, cf_arr=cf_val, device=dev
                    ),
                )
                model.train()
                cur_score = 0.35 * vk4_live + 0.65 * vk7_live
                if cur_score > best_score:
                    best_score = cur_score
                    best_step = step
                    drops_since_best = 0
                    torch.save({'ema': ema.state_dict(), 'step': step, 'best_score': best_score}, best_ckpt_path)
                elif step >= int(0.5 * total_steps) and cur_score < best_score - 0.0020:
                    drops_since_best += 1
                m_rec = {
                    'step': step,
                    'ep': ep + 1,
                    'loss': round(float(loss.detach()), 4),
                    'val_k4_pub': round(vk4_live, 6),
                    'val_k7_priv': round(vk7_live, 6),
                    'best_step': best_step,
                    'elapsed_sec': round(time.time() - t0, 1),
                }
                with open(out_dir / f'metrics_{args.tag}.jsonl', 'a') as mf:
                    mf.write(json.dumps(m_rec) + '\n')
                print(
                    f'[r3-val] step {step}/{total_steps} val_k4_pub={vk4_live:.6f} val_k7_priv={vk7_live:.6f} (best_step={best_step})',
                    flush=True,
                )
                if args.early_stop_drops > 0 and drops_since_best >= args.early_stop_drops:
                    print(
                        f'[r3] early stopping at step {step}: {drops_since_best} drops >0.0020 below best_step={best_step}',
                        flush=True,
                    )
                    stop_early = True
                    break

    torch.save(
        {
            'model': model.state_dict(),
            'ema': ema.state_dict(),
            'opt': opt.state_dict(),
            'step': step,
            'args': vars(args),
        },
        ckpt_path,
    )
    if best_ckpt_path.exists():
        bk = torch.load(best_ckpt_path, map_location=dev, weights_only=False)
        ema.load_state_dict(bk['ema'])
        print(
            f'[r3] restored best EMA from step {bk.get("step")} (score={bk.get("best_score"):.6f}) for export',
            flush=True,
        )

    val_fresh = predict_split_fp32(
        ema, va, tables, dom_val=1.0, pop_arr=pop_val_fresh, x2_arr=x2_val_f, cf_arr=cf_val, device=dev
    )
    val_k4 = predict_split_fp32(
        ema, va, tables, dom_val=1.0, pop_arr=pop_val_k4, x2_arr=x2_val_k4, cf_arr=cf_val, device=dev
    )
    val_k7 = predict_split_fp32(
        ema, va, tables, dom_val=1.0, pop_arr=pop_val_k7, x2_arr=x2_val_k7, cf_arr=cf_val, device=dev
    )
    val_k7_x2off = predict_split_fp32(
        ema,
        va,
        tables,
        dom_val=1.0,
        pop_arr=pop_val_k7,
        x2_arr=x2_val_k7,
        cf_arr=cf_val,
        device=dev,
        x2_off_mode='full',
    )
    test_df = predict_split_fp32(
        ema, te, tables, dom_val=1.0, pop_arr=pop_test, x2_arr=x2_test, cf_arr=cf_test, device=dev
    )

    exports = {}
    for suf, df in (
        ('val', val_fresh),
        ('val_k4', val_k4),
        ('val_k7', val_k7),
        ('val_k7_x2off', val_k7_x2off),
        ('test', test_df),
    ):
        p = out_dir / f'{args.tag}_{suf}.parquet'
        df.write_parquet(p)
        exports[suf] = str(p)

    if oof_pred_feeds is not None and len(oof_pred_feeds):
        pop_tr = None
        x2_tr = None
        gc.collect()
        pop_oof = agepop.lookup(tr.item, tr.day_np, tr.c_off_np, sample_lag_rng=np.random.default_rng(args.seed + 19))
        x2_oof = _load_extra_concat(store_dir, train_tags, 'xcand_x2ext_e0.npy') if args.use_x2 else None
        oof_df = predict_split_fp32(
            ema,
            tr,
            tables,
            dom_val=1.0,
            pop_arr=pop_oof,
            x2_arr=x2_oof,
            cf_arr=cf_tr,
            device=dev,
            feed_indices=oof_pred_feeds,
        )
        p_oof = out_dir / f'{args.tag}_train_oof_f{args.oof_fold}.parquet'
        oof_df.write_parquet(p_oof)
        exports['train_oof'] = str(p_oof)

    keep_v = scored_feed_mask(va.feed_id, va.user_id, va.ts)
    code_v = np.repeat(np.arange(va.nf, dtype=np.int64), va.M_np)
    f4_audit = f4_calibration_report(
        code_v, va.c_f[:, 3].cpu().numpy(), va.c_tgt.cpu().numpy(), val_fresh['score'].to_numpy(), keep_v
    )

    res = {
        'tag': args.tag,
        'mode': args.mode,
        'rd05_kish_ess': round(ess, 4),
        'steps': step,
        'val_fresh': round(eval_scored_ndcg(va, val_fresh), 6),
        'val_k4_pub': round(eval_scored_ndcg(va, val_k4), 6),
        'val_k7_priv': round(eval_scored_ndcg(va, val_k7), 6),
        'val_k7_x2off': round(eval_scored_ndcg(va, val_k7_x2off), 6),
        'f4_calibration': f4_audit,
        'elapsed_sec': round(time.time() - t0, 2),
        'exports': exports,
    }
    (out_dir / f'result_{args.tag}.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)
    return res


if __name__ == '__main__':
    run_recipe3()
