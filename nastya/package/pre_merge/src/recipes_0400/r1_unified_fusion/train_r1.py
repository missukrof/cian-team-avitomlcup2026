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

from recipes_0400.common.constants import CUT_DAYS, scored_feed_mask, user_group_key
from recipes_0400.common.metrics import break_ties_fp32, ndcg_pessimistic_per_feed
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
from recipes_0400.r1_unified_fusion.x2_hist_ext import N_OBS_COLS, N_X2_EXT_FEATURES, build_x2_extended_for_store


def _user_oof_mask(user_id: np.ndarray, feed_id: np.ndarray, fold: int) -> np.ndarray:
    """Deterministic 2-fold user-OOF split (bug B4 safe: anonymous user_id==0 split by feed_id)."""
    gk = user_group_key(user_id, feed_id).astype(np.uint64)

    h = gk + np.uint64(0x9E3779B97F4A7C15)
    h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    h = h ^ (h >> np.uint64(31))
    return (h & np.uint64(1)) == np.uint64(fold)


def _load_extra_concat(store: Path, tags: list[str], fname: str) -> np.ndarray:
    arrs = [np.load(store / t / fname, mmap_mode='r') for t in tags]
    return np.concatenate([np.asarray(a, dtype=np.float16) for a in arrs], axis=0)


def _gather_batch(
    sp: LN_D.Split,
    tables: LN_D.Tables,
    fi: np.ndarray,
    *,
    dom: np.ndarray,
    order_w: np.ndarray | None,
    pop_arr: np.ndarray | None,
    x2_arr: np.ndarray | None,
    cf_arr: np.ndarray | None,
    device: torch.device,
    x2_off_mode: str | None = None,
) -> dict:
    fi_t = torch.from_numpy(fi.astype(np.int64)).to(sp.device)
    raw = sp.gather(fi_t)
    cm = raw['cm'].to(device)
    hm = raw['hm'].to(device)
    c_emb, c_has = tables.unit(raw['ceidx'])
    h_emb, h_has = tables.unit(raw['heidx'])

    ci_np = raw['ci'].cpu().numpy()
    cm_np = raw['cm'].cpu().numpy()

    def _gather_row_feat(arr: np.ndarray | None) -> torch.Tensor | None:
        if arr is None:
            return None
        v = np.asarray(arr[ci_np], dtype=np.float32)
        v[~cm_np] = 0.0
        return torch.from_numpy(v).to(device)

    x2_t = _gather_row_feat(x2_arr)
    if x2_t is not None and x2_off_mode == 'evidence':
        x2_t[..., N_OBS_COLS:] = 0.0
    elif x2_t is not None and x2_off_mode == 'full':
        x2_t.zero_()

    return {
        'cm': cm,
        'hm': hm,
        'c_emb': c_emb.to(device),
        'c_has': c_has.to(device) & cm,
        'h_emb': h_emb.to(device),
        'h_has': h_has.to(device) & hm,
        'u_emb': raw['uemb'].to(device),
        'c_cat': raw['ccat'].to(device),
        'h_cat': raw['hcat'].to(device),
        'h_typ': raw['htyp'].to(device),
        'h_src': raw['hsrc'].to(device),
        'f': raw['f'].to(device),
        'tgt': raw['tgt'].to(device),
        'pos': raw['pos'].to(device),
        'is_user0': raw['anon'].to(device),
        'dom': torch.from_numpy(dom[fi].astype(np.float32)).to(device),
        'order_w': None if order_w is None else torch.from_numpy(order_w[fi].astype(np.float32)).to(device),
        'pop': _gather_row_feat(pop_arr),
        'x2': x2_t,
        'cf': _gather_row_feat(cf_arr),
    }


@torch.no_grad()
def predict_split_fp32(
    model: torch.nn.Module,
    sp: LN_D.Split,
    tables: LN_D.Tables,
    *,
    dom_val: float,
    pop_arr: np.ndarray | None,
    x2_arr: np.ndarray | None,
    cf_arr: np.ndarray | None,
    device: torch.device,
    batch_feeds: int = 128,
    x2_off_mode: str | None = None,
    feed_indices: np.ndarray | None = None,
) -> pl.DataFrame:
    """Strict FP32 inference (no bf16 quantization loss!) with exact deterministic FP32 tie-breaking."""
    model.eval()
    feeds = np.arange(sp.nf, dtype=np.int64) if feed_indices is None else np.asarray(feed_indices, dtype=np.int64)
    dom_arr = np.full(sp.nf, float(dom_val), dtype=np.float32)

    all_fids, all_iids, all_scores = [], [], []
    for a in range(0, len(feeds), batch_feeds):
        fi = feeds[a : a + batch_feeds]
        b = _gather_batch(
            sp,
            tables,
            fi,
            dom=dom_arr,
            order_w=None,
            pop_arr=pop_arr,
            x2_arr=x2_arr,
            cf_arr=cf_arr,
            device=device,
            x2_off_mode=x2_off_mode,
        )
        with torch.autocast(device_type=device.type, enabled=False):
            sc = model(b, return_aux=False).float()
        cm_np = b['cm'].cpu().numpy()
        sc_np = sc.cpu().numpy()[cm_np]
        rows = sp.rows_of(fi)
        all_fids.append(np.repeat(sp.feed_id[fi], sp.M_np[fi]))
        all_iids.append(sp.item[rows])
        all_scores.append(sc_np.astype(np.float64))

    fids = np.concatenate(all_fids) if all_fids else np.zeros(0, np.int64)
    iids = np.concatenate(all_iids) if all_iids else np.zeros(0, np.int64)
    raw_sc = np.concatenate(all_scores) if all_scores else np.zeros(0, np.float64)
    clean_sc = break_ties_fp32(fids, iids, raw_sc)
    return pl.DataFrame({'feed_id': fids, 'item_id': iids, 'score': clean_sc})


def eval_scored_ndcg(sp: LN_D.Split, pred_df: pl.DataFrame) -> float:
    keep = scored_feed_mask(sp.feed_id, sp.user_id, sp.ts)
    code = np.repeat(np.arange(sp.nf, dtype=np.int64), sp.M_np)
    tgt = sp.c_tgt.cpu().numpy().astype(np.float64)
    ndcg = ndcg_pessimistic_per_feed(code, tgt, pred_df['score'].to_numpy())
    return float(ndcg[keep].mean())


def build_model(args: argparse.Namespace) -> torch.nn.Module:
    kw = dict(
        d=args.d,
        heads=args.heads,
        dropout=args.dropout,
        n_metrics=args.metrics,
        metric_dim=args.metric_dim,
        pop_dim=N_POP_FEATURES,
        x2_dim=N_X2_EXT_FEATURES if args.use_x2 else 0,
        cf_dim=N_CF_FEATURES if args.use_cf else 0,
    )
    if args.arch == 'xdec':
        return FusionXDec(enc_layers=args.enc_layers, dec_layers=args.dec_layers, **kw)
    if args.arch == 'joint':
        return FusionJoint(layers=args.joint_layers, **kw)
    raise ValueError(f'Unknown arch: {args.arch}')


def run_recipe1(argv=None) -> dict:
    ap = argparse.ArgumentParser(description='Recipe 1: Unified Fusion Trainer & Multi-Regime Exporter')
    ap.add_argument('--data', required=True)
    ap.add_argument('--store', required=True)
    ap.add_argument('--dom-table', required=True)
    ap.add_argument('--train-tags', default='')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tag', default='r1_xdec_s82')
    ap.add_argument('--arch', choices=('xdec', 'joint'), default='xdec')
    ap.add_argument('--seed', type=int, default=82)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')

    ap.add_argument('--d', type=int, default=320)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--enc-layers', type=int, default=2)
    ap.add_argument('--dec-layers', type=int, default=4)
    ap.add_argument('--joint-layers', type=int, default=6)
    ap.add_argument('--metrics', type=int, default=4)
    ap.add_argument('--metric-dim', type=int, default=32)
    ap.add_argument('--dropout', type=float, default=0.0)

    ap.add_argument('--use-x2', type=int, default=1)
    ap.add_argument('--use-cf', type=int, default=1)
    ap.add_argument('--x2-draws', type=int, default=4)
    ap.add_argument('--x2-name', default='x2ext')
    ap.add_argument('--cf-name', default='cf18')
    ap.add_argument('--pop-drop', type=float, default=0.60)
    ap.add_argument('--x2-drop', type=float, default=0.35)
    ap.add_argument('--cf-drop', type=float, default=0.25)
    ap.add_argument('--h-emb-drop', type=float, default=0.15)

    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--batch-feeds', type=int, default=64)
    ap.add_argument('--lr', type=float, default=4.5e-4)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--warmup', type=int, default=1000)
    ap.add_argument('--ema', type=float, default=0.9996)
    ap.add_argument('--ssl-w', type=float, default=0.5)
    ap.add_argument('--ssl-vt', type=int, default=8)
    ap.add_argument('--aux-w', type=float, default=5.0)
    ap.add_argument('--aux-cat-w', type=float, default=5.0)
    ap.add_argument('--within-cat-w', type=float, default=0.5)
    ap.add_argument('--ndcg-w', type=float, default=0.3)
    ap.add_argument('--cool-share', type=float, default=0.18)
    ap.add_argument('--cool-dose', type=float, default=0.02)
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--ckpt-every', type=int, default=2000)
    ap.add_argument('--val-every', type=int, default=10000)
    ap.add_argument('--early-stop-drops', type=int, default=3)
    ap.add_argument(
        '--oof-fold', type=int, default=-1, help='-1 = full train; 0 or 1 = train on ~fold, export OOF train scores'
    )
    args = ap.parse_args(argv)

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device=args.device).manual_seed(args.seed + 7919)

    data_dir = Path(args.data)
    store_dir = Path(args.store)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    train_tags = args.train_tags.split(',') if args.train_tags else LN_D.train_tags()

    restore_dir = store_dir / 'hist_restore_r1'
    if not (restore_dir / 'restore_meta.json').exists():
        build_hist_restore_maps(store_dir, train_tags, restore_dir)

    if args.use_x2 and not (store_dir / f'x2cand_{args.x2_name}.json').exists():
        build_x2_extended_for_store(
            store_dir,
            train_tags,
            Path(args.dom_table),
            out_name=args.x2_name,
            draws=args.x2_draws,
            device=args.device,
        )
    if args.use_cf and not (store_dir / f'cfcand_{args.cf_name}.json').exists():
        build_causal_cf_for_store(store_dir, train_tags, out_name=args.cf_name, device=args.device)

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
        h_np = sp.h_eidx.cpu().numpy()
        restored = apply_hist_restore(h_np, restore_dir / f'{name}.npz', tables.off['train'])
        sp.h_eidx.copy_(torch.from_numpy(restored).to(data_dev))

    dom_tr = np.concatenate([np.load(store_dir / t / 'dom_e11.npy') for t in train_tags]).astype(np.float32)
    ow_tr = np.concatenate([np.load(store_dir / t / 'order_w_e11.npy') for t in train_tags]).astype(np.float32)
    hold_tr = np.concatenate([np.load(store_dir / t / 'hold_e11.npy') for t in train_tags]).astype(np.bool_)

    agepop = CausalAgePopTable(store_dir, train_tags)
    pop_val_fresh = agepop.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['fresh'])
    pop_val_k4 = agepop.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['k4'])
    pop_val_k7 = agepop.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['k7'])
    pop_test = agepop.lookup(te.item, te.day_np, te.c_off_np, max_cut_day=CUT_DAYS['fresh'])

    x2_val_fresh = (
        np.asarray(np.load(store_dir / 'val' / f'xcand_{args.x2_name}.npy'), np.float16) if args.use_x2 else None
    )
    x2_val_k4 = (
        np.asarray(np.load(store_dir / 'val' / f'xcand_{args.x2_name}_k4.npy'), np.float16) if args.use_x2 else None
    )
    x2_val_k7 = (
        np.asarray(np.load(store_dir / 'val' / f'xcand_{args.x2_name}_k7.npy'), np.float16) if args.use_x2 else None
    )
    x2_test = np.asarray(np.load(store_dir / 'test' / f'xcand_{args.x2_name}.npy'), np.float16) if args.use_x2 else None

    cf_tr = _load_extra_concat(store_dir, train_tags, f'xcand_{args.cf_name}.npy') if args.use_cf else None
    cf_val = np.asarray(np.load(store_dir / 'val' / f'xcand_{args.cf_name}.npy'), np.float16) if args.use_cf else None
    cf_test = np.asarray(np.load(store_dir / 'test' / f'xcand_{args.cf_name}.npy'), np.float16) if args.use_cf else None

    fit_mask = ~hold_tr
    oof_pred_feeds = None
    if args.oof_fold in (0, 1):
        is_val_fold = _user_oof_mask(tr.user_id, tr.feed_id, args.oof_fold)
        oof_pred_feeds = np.flatnonzero(is_val_fold)
        fit_mask = fit_mask & ~is_val_fold
    fit_feeds = np.flatnonzero(fit_mask)
    rand_pool = fit_feeds[dom_tr[fit_feeds] > 0.5]
    if len(rand_pool) == 0:
        rand_pool = fit_feeds

    model = build_model(args).to(dev)
    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    decay_p, no_decay_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or 'norm' in name or 'bias' in name:
            no_decay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [{'params': decay_p, 'weight_decay': args.wd}, {'params': no_decay_p, 'weight_decay': 0.0}],
        lr=args.lr,
        betas=(0.9, 0.98),
        eps=1e-8,
    )

    steps_per_epoch = max(1, math.ceil(len(fit_feeds) / args.batch_feeds))
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    cool_start = int(round(total_steps * (1.0 - args.cool_share)))

    ckpt_path = out_dir / f'ckpt_{args.tag}.pt'
    best_ckpt_path = out_dir / f'best_{args.tag}.pt'
    start_step = 0
    best_score = -1.0
    best_step = 0
    drops_since_best = 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck['model'])
        ema_model.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt'])
        start_step = int(ck['step'])
    if best_ckpt_path.exists():
        bk = torch.load(best_ckpt_path, map_location='cpu', weights_only=False)
        best_score = float(bk.get('best_score', -1.0))
        best_step = int(bk.get('step', 0))

    use_amp = dev.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)

    model.train()
    step = start_step
    pop_tr = None
    x2_tr = None
    stop_early = False
    print(
        f'[r1] starting {args.tag} (arch={args.arch} d={args.d} total_steps={total_steps} data_dev={data_dev} amp={amp_dtype})',
        flush=True,
    )
    for ep in range(args.epochs):
        if step >= total_steps or stop_early:
            break

        pop_tr = None
        x2_tr = None
        gc.collect()
        pop_tr = agepop.lookup(tr.item, tr.day_np, tr.c_off_np, sample_lag_rng=rng)
        if args.use_x2:
            draw_idx = ep % max(args.x2_draws, 1)
            x2_tr = _load_extra_concat(store_dir, train_tags, f'xcand_{args.x2_name}_e{draw_idx}.npy')
        perm = rng.permutation(fit_feeds)

        for a in range(0, len(perm), args.batch_feeds):
            if step >= total_steps or stop_early:
                break
            in_cool = step >= cool_start
            if in_cool and rng.random() < args.cool_dose:
                fi = rng.choice(rand_pool, size=min(args.batch_feeds, len(rand_pool)), replace=False)
            else:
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
                b,
                pop_drop=args.pop_drop,
                x2_drop=args.x2_drop,
                cf_drop=args.cf_drop,
                h_emb_drop=args.h_emb_drop,
                gen=gen,
            )

            opt.zero_grad(set_to_none=True)
            aux_scale = 0.2 if in_cool else 1.0
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                sc, ord_sc = model(b, return_aux=True)
                l_clk = click_vs_negatives_loss(sc, b['tgt'], b['cm'])
                l_wcat = within_category_loss(sc, b['c_cat'], b['tgt'], b['cm'])
                l_ndcg = ndcg_lambda_loss(sc, b['tgt'], b['cm'])
                l_ord = order_prefix_loss(ord_sc, b['pos'], b['cm'], tau=10.0, order_weight=b['order_w'])
                l_ocat = order_cat_loss(ord_sc, b['pos'], b['c_cat'], b['cm'], tau=3.0, order_weight=b['order_w'])
                loss = (
                    l_clk
                    + args.within_cat_w * l_wcat
                    + args.ndcg_w * l_ndcg
                    + aux_scale * (args.aux_w * l_ord + args.aux_cat_w * l_ocat)
                )
                if args.ssl_w > 0:
                    if args.ssl_vt > 0 and (step % args.ssl_vt == 0):
                        vt_sp = va if ((step // args.ssl_vt) % 2 == 0) else te
                        vt_fi = rng.choice(vt_sp.nf, size=min(args.batch_feeds, vt_sp.nf), replace=False)
                        b_ssl = _gather_batch(
                            vt_sp,
                            tables,
                            vt_fi,
                            dom=np.ones(vt_sp.nf, np.float32),
                            order_w=None,
                            pop_arr=None,
                            x2_arr=None,
                            cf_arr=None,
                            device=dev,
                        )
                    else:
                        b_ssl = b
                    l_ssl = model.ssl_loss(b_ssl, gen=gen)
                    if l_ssl is not None:
                        loss = loss + args.ssl_w * l_ssl

            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                step += 1
                continue

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                if torch.isfinite(grad_norm):
                    scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                if not torch.isfinite(grad_norm):
                    opt.zero_grad(set_to_none=True)
                    step += 1
                    continue
                opt.step()

            with torch.no_grad():
                ema_d = min(args.ema, (1.0 + step) / (10.0 + step))
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(ema_d).add_(pm, alpha=1.0 - ema_d)

            step += 1
            if step % 500 == 0 or step == 1:
                print(
                    f'[r1] step {step}/{total_steps} (ep {ep + 1}) loss={float(loss.detach()):.4f} elapsed={time.time() - t0:.0f}s',
                    flush=True,
                )
            if args.ckpt_every > 0 and (step % args.ckpt_every == 0):
                torch.save(
                    {
                        'model': model.state_dict(),
                        'ema': ema_model.state_dict(),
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
                        ema_model,
                        va,
                        tables,
                        dom_val=1.0,
                        pop_arr=pop_val_k4,
                        x2_arr=x2_val_k4,
                        cf_arr=cf_val,
                        device=dev,
                    ),
                )
                vk7_live = eval_scored_ndcg(
                    va,
                    predict_split_fp32(
                        ema_model,
                        va,
                        tables,
                        dom_val=1.0,
                        pop_arr=pop_val_k7,
                        x2_arr=x2_val_k7,
                        cf_arr=cf_val,
                        device=dev,
                    ),
                )
                model.train()
                cur_score = 0.35 * vk4_live + 0.65 * vk7_live
                if cur_score > best_score:
                    best_score = cur_score
                    best_step = step
                    drops_since_best = 0
                    torch.save({'ema': ema_model.state_dict(), 'step': step, 'best_score': best_score}, best_ckpt_path)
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
                    f'[r1-val] step {step}/{total_steps} val_k4_pub={vk4_live:.6f} val_k7_priv={vk7_live:.6f} (best_step={best_step})',
                    flush=True,
                )
                if args.early_stop_drops > 0 and drops_since_best >= args.early_stop_drops:
                    print(
                        f'[r1] early stopping at step {step}: {drops_since_best} drops >0.0020 below best_step={best_step}',
                        flush=True,
                    )
                    stop_early = True
                    break

    torch.save(
        {
            'model': model.state_dict(),
            'ema': ema_model.state_dict(),
            'opt': opt.state_dict(),
            'step': step,
            'args': vars(args),
        },
        ckpt_path,
    )
    if best_ckpt_path.exists():
        bk = torch.load(best_ckpt_path, map_location=dev, weights_only=False)
        ema_model.load_state_dict(bk['ema'])
        print(
            f'[r1] restored best EMA from step {bk.get("step")} (score={bk.get("best_score"):.6f}) for export',
            flush=True,
        )

    exports = {}
    val_fresh = predict_split_fp32(
        ema_model, va, tables, dom_val=1.0, pop_arr=pop_val_fresh, x2_arr=x2_val_fresh, cf_arr=cf_val, device=dev
    )
    val_k4 = predict_split_fp32(
        ema_model, va, tables, dom_val=1.0, pop_arr=pop_val_k4, x2_arr=x2_val_k4, cf_arr=cf_val, device=dev
    )
    val_k7 = predict_split_fp32(
        ema_model, va, tables, dom_val=1.0, pop_arr=pop_val_k7, x2_arr=x2_val_k7, cf_arr=cf_val, device=dev
    )
    val_k7_x2off = predict_split_fp32(
        ema_model,
        va,
        tables,
        dom_val=1.0,
        pop_arr=pop_val_k7,
        x2_arr=x2_val_k7,
        cf_arr=cf_val,
        device=dev,
        x2_off_mode='full',
    )
    test_pred = predict_split_fp32(
        ema_model, te, tables, dom_val=1.0, pop_arr=pop_test, x2_arr=x2_test, cf_arr=cf_test, device=dev
    )
    test_x2off = predict_split_fp32(
        ema_model,
        te,
        tables,
        dom_val=1.0,
        pop_arr=pop_test,
        x2_arr=x2_test,
        cf_arr=cf_test,
        device=dev,
        x2_off_mode='full',
    )

    for suf, df in (
        ('val', val_fresh),
        ('val_k4', val_k4),
        ('val_k7', val_k7),
        ('val_k7_x2off', val_k7_x2off),
        ('test', test_pred),
        ('test_x2off', test_x2off),
    ):
        p = out_dir / f'{args.tag}_{suf}.parquet'
        df.write_parquet(p)
        exports[suf] = str(p)

    if oof_pred_feeds is not None and len(oof_pred_feeds):
        pop_tr = None
        x2_tr = None
        gc.collect()
        pop_oof = agepop.lookup(tr.item, tr.day_np, tr.c_off_np, sample_lag_rng=np.random.default_rng(args.seed + 999))
        x2_oof = _load_extra_concat(store_dir, train_tags, f'xcand_{args.x2_name}_e0.npy') if args.use_x2 else None
        tr_oof_df = predict_split_fp32(
            ema_model,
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
        tr_oof_df.write_parquet(p_oof)
        exports['train_oof'] = str(p_oof)

    result = {
        'tag': args.tag,
        'arch': args.arch,
        'seed': args.seed,
        'steps': step,
        'val_fresh': round(eval_scored_ndcg(va, val_fresh), 6),
        'val_k4_pub': round(eval_scored_ndcg(va, val_k4), 6),
        'val_k7_priv': round(eval_scored_ndcg(va, val_k7), 6),
        'val_k7_x2off': round(eval_scored_ndcg(va, val_k7_x2off), 6),
        'elapsed_sec': round(time.time() - t0, 2),
        'exports': exports,
    }
    (out_dir / f'result_{args.tag}.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == '__main__':
    run_recipe1()
