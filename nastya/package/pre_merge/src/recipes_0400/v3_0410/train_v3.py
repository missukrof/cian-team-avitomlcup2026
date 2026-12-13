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
from recipes_0400.common.constants import CUT_DAYS
from recipes_0400.common.metrics import break_ties_fp32
from recipes_0400.r1_unified_fusion.agepop_12d import CausalAgePopTable
from recipes_0400.r1_unified_fusion.causal_cfcand import build_causal_cf_for_store
from recipes_0400.r1_unified_fusion.hist_restore import apply_hist_restore, build_hist_restore_maps
from recipes_0400.r1_unified_fusion.train_r1 import _load_extra_concat, _user_oof_mask
from recipes_0400.r1_unified_fusion.x2_hist_ext import build_x2_extended_for_store
from recipes_0400.v2_0406.module_a_features import build_module_a_for_store
from recipes_0400.v2_0406.train_v2 import _eval_scored, _gather_batch_v2
from recipes_0400.v3_0410.edge_dr_transformer import EdgeDRRankFormer, doubly_robust_ips_listnet_loss


def _gather_batch_v3(
    sp: LN_D.Split,
    tables: LN_D.Tables,
    fi: np.ndarray,
    *,
    dom: np.ndarray,
    pop_arr: np.ndarray,
    x2_arr: np.ndarray,
    cf_arr: np.ndarray,
    moda_arr: np.ndarray,
    hk_arr: np.ndarray,
    svd_arr: np.ndarray,
    pos_arr: np.ndarray | None,
    device: torch.device,
    x2_off_mode: str | None = None,
    drop_cfg: dict[str, float] | None = None,
    rng: np.random.Generator | None = None,
) -> dict:
    b = _gather_batch_v2(
        sp,
        tables,
        fi,
        dom=dom,
        order_w=None,
        pop_arr=pop_arr,
        x2_arr=x2_arr,
        cf_arr=cf_arr,
        moda_arr=moda_arr,
        device=device,
        x2_off_mode=x2_off_mode,
    )
    fi_t = torch.from_numpy(fi.astype(np.int64)).to(sp.device)
    raw = sp.gather(fi_t)
    ci_np = raw['ci'].cpu().numpy()
    cm_np = raw['cm'].cpu().numpy()

    hk = np.asarray(hk_arr[ci_np], dtype=np.float32)
    hk[~cm_np] = 0.0
    svd = np.asarray(svd_arr[ci_np], dtype=np.float32)
    svd[~cm_np] = 0.0
    if x2_off_mode in ('evidence', 'full'):
        hk[..., 8:] = 0.0

    c_pos = None
    if pos_arr is not None:
        pos_v = np.asarray(pos_arr[ci_np], dtype=np.int64)
        pos_v[~cm_np] = -1
        c_pos = torch.from_numpy(pos_v).to(device)
    elif raw.get('pos') is not None and x2_off_mode is None and drop_cfg is not None:
        pos_t = raw['pos'].long().to(device)
        pos_t = torch.where(b['cm'], pos_t, torch.full_like(pos_t, -1))
        c_pos = pos_t

    if drop_cfg and rng is not None:
        if rng.random() < drop_cfg.get('pop', 0.55) and b['pop'] is not None:
            b['pop'].zero_()
        if rng.random() < drop_cfg.get('x2', 0.35):
            if b['x2'] is not None:
                b['x2'][..., 6:] = 0.0
            hk[..., 8:] = 0.0
        if rng.random() < drop_cfg.get('cf', 0.25) and b['cf'] is not None:
            b['cf'].zero_()
        if rng.random() < drop_cfg.get('svd', 0.20):
            svd[:] = 0.0
        if rng.random() < drop_cfg.get('moda_fut', 0.40) and b['moda'] is not None:
            b['moda'][..., 22:] = 0.0

    b['hawkes'] = torch.from_numpy(hk).to(device)
    b['svd64'] = torch.from_numpy(svd).to(device)
    b['c_pos'] = c_pos

    H = b['hm'].shape[1]
    h_dt = torch.linspace(0.0, 1.0, H, device=device, dtype=torch.float32).unsqueeze(0).expand(len(fi), -1)
    b['h_dt'] = h_dt * b['hm'].float()
    return b


@torch.no_grad()
def predict_split_v3_fp32(
    model: EdgeDRRankFormer,
    sp: LN_D.Split,
    tables: LN_D.Tables,
    pop_arr: np.ndarray,
    x2_arr: np.ndarray,
    cf_arr: np.ndarray,
    moda_arr: np.ndarray,
    hk_arr: np.ndarray,
    svd_arr: np.ndarray,
    device: torch.device,
    *,
    batch_feeds: int = 64,
    x2_off_mode: str | None = None,
    feed_indices: np.ndarray | None = None,
) -> pl.DataFrame:
    model.eval()
    fis = np.arange(sp.nf, dtype=np.int64) if feed_indices is None else np.asarray(feed_indices, dtype=np.int64)
    dom_ones = np.ones(sp.nf, dtype=np.float32)
    fids_l, iids_l, sc_l = [], [], []
    for bi in range(0, len(fis), batch_feeds):
        fi = fis[bi : bi + batch_feeds]
        b = _gather_batch_v3(
            sp,
            tables,
            fi,
            dom=dom_ones,
            pop_arr=pop_arr,
            x2_arr=x2_arr,
            cf_arr=cf_arr,
            moda_arr=moda_arr,
            hk_arr=hk_arr,
            svd_arr=svd_arr,
            pos_arr=None,
            device=device,
            x2_off_mode=x2_off_mode,
        )

        with torch.autocast(device_type=device.type, enabled=False):
            out = (
                model(
                    c_emb=b['c_emb'].float(),
                    c_cat=b['c_cat'],
                    c_f=b['f'].float(),
                    c_mask=b['cm'],
                    h_emb=b['h_emb'].float(),
                    h_cat=b['h_cat'],
                    h_et=b['h_typ'],
                    h_dt=b['h_dt'],
                    h_mask=b['hm'],
                    u_emb=b['u_emb'].float(),
                    dom_val=b['dom'].float(),
                    c_pop=b['pop'].float(),
                    c_moda=b['moda'].float(),
                    c_x2=b['x2'].float(),
                    c_cf=b['cf'].float(),
                    c_hawkes=b['hawkes'].float(),
                    c_svd64=b['svd64'].float(),
                    c_pos=None,
                )['scores']
                .float()
                .cpu()
                .numpy()
            )
        cm_np = b['cm'].cpu().numpy()
        rows = sp.rows_of(fi)
        fids_l.append(np.repeat(sp.feed_id[fi], sp.M_np[fi]))
        iids_l.append(sp.item[rows].astype(np.int64))
        sc_l.append(out[cm_np].astype(np.float64))
    fids = np.concatenate(fids_l) if fids_l else np.zeros(0, np.int64)
    iids = np.concatenate(iids_l) if iids_l else np.zeros(0, np.int64)
    raw = np.concatenate(sc_l) if sc_l else np.zeros(0, np.float64)
    clean = break_ties_fp32(fids, iids, raw)
    return pl.DataFrame({'feed_id': fids, 'item_id': iids, 'score': clean})


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--store', required=True)
    ap.add_argument('--dom-table', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tag', default='edge_dr_v3_s82')
    ap.add_argument('--d', type=int, default=384)
    ap.add_argument('--seed', type=int, default=82)
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--batch-feeds', type=int, default=48)
    ap.add_argument('--lr', type=float, default=2.5e-4)
    ap.add_argument('--wd', type=float, default=1e-2)
    ap.add_argument('--ema', type=float, default=0.999)
    ap.add_argument('--val-every', type=int, default=10000)
    ap.add_argument('--early-stop-patience', type=int, default=4)
    ap.add_argument('--collapse-drop', type=float, default=0.004)
    ap.add_argument('--oof-fold', type=int, default=-1)
    ap.add_argument('--gdrive-dir', default='')
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return ap.parse_args(argv)


def train_v3(argv=None) -> dict:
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

    restore_dir = store / 'hist_restore_cache'
    if not (restore_dir / 'test.npz').exists():
        build_hist_restore_maps(store, tr_tags, restore_dir)
    if not (store / 'x2cand_x2ext.json').exists():
        build_x2_extended_for_store(store, tr_tags, Path(args.dom_table), out_name='x2ext', draws=1, device=args.device)
    if not (store / 'cfcand_cf18.json').exists():
        build_causal_cf_for_store(store, tr_tags, out_name='cf18', device=args.device)
    if not (store / 'modA_v2_meta.json').exists():
        build_module_a_for_store(store, draws=1)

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

    tr_pos = np.concatenate([np.load(store / t / 'cand.npz')['pos'] for t in tr_tags]).astype(np.int16)

    pop_tbl = CausalAgePopTable(store, tr_tags)
    va_pop_f = pop_tbl.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['fresh'])
    va_pop_k4 = pop_tbl.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['k4'])
    va_pop_k7 = pop_tbl.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['k7'])
    te_pop = pop_tbl.lookup(te.item, te.day_np, te.c_off_np, max_cut_day=CUT_DAYS['fresh'])

    va_x2_f = np.asarray(np.load(store / 'val/xcand_x2ext.npy'), dtype=np.float16)
    va_x2_k4 = np.asarray(np.load(store / 'val/xcand_x2ext_k4.npy'), dtype=np.float16)
    va_x2_k7 = np.asarray(np.load(store / 'val/xcand_x2ext_k7.npy'), dtype=np.float16)
    te_x2 = np.asarray(np.load(store / 'test/xcand_x2ext.npy'), dtype=np.float16)

    va_cf_f = np.asarray(np.load(store / 'val/xcand_cf18.npy'), dtype=np.float16)
    te_cf = np.asarray(np.load(store / 'test/xcand_cf18.npy'), dtype=np.float16)
    va_moda = np.asarray(np.load(store / 'val/modA_v2.npy'), dtype=np.float16)
    te_moda = np.asarray(np.load(store / 'test/modA_v2.npy'), dtype=np.float16)

    va_hk_f = np.asarray(np.load(store / 'val/f5_hawkes_28d.npy'), dtype=np.float16)
    va_hk_k4 = np.asarray(np.load(store / 'val/f5_hawkes_28d_k4.npy'), dtype=np.float16)
    va_hk_k7 = np.asarray(np.load(store / 'val/f5_hawkes_28d_k7.npy'), dtype=np.float16)
    te_hk = np.asarray(np.load(store / 'test/f5_hawkes_28d.npy'), dtype=np.float16)

    va_svd_f = np.asarray(np.load(store / 'val/svd64_16d.npy'), dtype=np.float16)
    va_svd_k4 = np.asarray(np.load(store / 'val/svd64_16d_k4.npy'), dtype=np.float16)
    va_svd_k7 = np.asarray(np.load(store / 'val/svd64_16d_k7.npy'), dtype=np.float16)
    te_svd = np.asarray(np.load(store / 'test/svd64_16d.npy'), dtype=np.float16)

    tr_cf = _load_extra_concat(store, tr_tags, 'xcand_cf18.npy')
    tr_x2 = _load_extra_concat(store, tr_tags, 'xcand_x2ext_e0.npy')
    tr_moda = _load_extra_concat(store, tr_tags, 'modA_v2_e0.npy')
    tr_hk = _load_extra_concat(store, tr_tags, 'f5_hawkes_28d_e0.npy')
    tr_svd = _load_extra_concat(store, tr_tags, 'svd64_16d.npy')

    tgt_np = tr.c_tgt.cpu().numpy()
    has_clk = np.add.reduceat((tgt_np > 0.5).astype(np.int32), tr.c_off_np[:-1]) > 0
    elig = (~hold_tr) & has_clk
    hold_feeds = None
    if args.oof_fold in (0, 1):
        oof_m = _user_oof_mask(tr.user_id, tr.feed_id, args.oof_fold)
        hold_feeds = np.flatnonzero(oof_m & (tr_dom > 0.5) & (~hold_tr))
        elig = elig & (~oof_m)
    train_feeds = np.flatnonzero(elig)
    steps_per_ep = len(train_feeds) // args.batch_feeds
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_ep * args.epochs

    emb_dim = int(tables.E.shape[1])
    model = EdgeDRRankFormer(emb_dim=emb_dim, d=args.d).to(device)
    ema_model = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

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
        print(f'[v3] Resumed {args.tag} at step {start_step}/{total_steps} (best_j={best_j:.6f})', flush=True)

    rng = np.random.default_rng(args.seed + start_step)
    drop_cfg = {'pop': 0.55, 'x2': 0.35, 'cf': 0.25, 'svd': 0.20, 'moda_fut': 0.40}
    step = start_step
    stop_early = False

    def _lr_scale(s: int) -> float:
        warm = max(1, int(0.05 * total_steps))
        if s < warm:
            return float(s + 1) / float(warm)
        prog = min(1.0, float(s - warm) / max(1.0, float(total_steps - warm)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    print(
        f'[v3] Starting {args.tag} (EdgeDRRankFormer+PAL d={args.d} steps={total_steps} bf16={use_bf16} lr={args.lr})',
        flush=True,
    )
    for ep in range(args.epochs):
        if stop_early:
            break
        ep_start = ep * steps_per_ep
        if ep_start + steps_per_ep <= start_step:
            continue
        tr_pop = pop_tbl.lookup(tr.item, tr.day_np, tr.c_off_np, sample_lag_rng=rng)
        perm = rng.permutation(train_feeds)
        for bi in range(0, len(perm) - args.batch_feeds + 1, args.batch_feeds):
            if ep_start + (bi // args.batch_feeds) < start_step:
                continue
            if step >= total_steps:
                break
            fi = perm[bi : bi + args.batch_feeds]
            lr_now = args.lr * _lr_scale(step)
            for pg in opt.param_groups:
                pg['lr'] = lr_now

            b = _gather_batch_v3(
                tr,
                tables,
                fi,
                dom=tr_dom,
                pop_arr=tr_pop,
                x2_arr=tr_x2,
                cf_arr=tr_cf,
                moda_arr=tr_moda,
                hk_arr=tr_hk,
                svd_arr=tr_svd,
                pos_arr=tr_pos,
                device=device,
                drop_cfg=drop_cfg,
                rng=rng,
            )
            model.train()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    c_emb=b['c_emb'],
                    c_cat=b['c_cat'],
                    c_f=b['f'],
                    c_mask=b['cm'],
                    h_emb=b['h_emb'],
                    h_cat=b['h_cat'],
                    h_et=b['h_typ'],
                    h_dt=b['h_dt'],
                    h_mask=b['hm'],
                    u_emb=b['u_emb'],
                    dom_val=b['dom'],
                    c_pop=b['pop'],
                    c_moda=b['moda'],
                    c_x2=b['x2'],
                    c_cf=b['cf'],
                    c_hawkes=b['hawkes'],
                    c_svd64=b['svd64'],
                    c_pos=b['c_pos'],
                )
                loss, _ = doubly_robust_ips_listnet_loss(
                    out['train_scores'],
                    b['tgt'],
                    b['cm'],
                    b['dom'],
                    out['prop_logit'],
                    b['c_cat'],
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                dec = min(args.ema, (1.0 + step) / (10.0 + step))
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(dec).add_(pm, alpha=1.0 - dec)

            step += 1
            if step % 500 == 0 or step == total_steps:
                print(
                    f'[v3:{args.tag}] step {step}/{total_steps} (ep {ep + 1}) loss={float(loss.item()):.4f} lr={lr_now:.2e} elapsed={time.time() - t0:.0f}s',
                    flush=True,
                )

            if step % args.val_every == 0 or step == total_steps:
                p_k4 = predict_split_v3_fp32(
                    ema_model, va, tables, va_pop_k4, va_x2_k4, va_cf_f, va_moda, va_hk_k4, va_svd_k4, device
                )
                p_k7 = predict_split_v3_fp32(
                    ema_model, va, tables, va_pop_k7, va_x2_k7, va_cf_f, va_moda, va_hk_k7, va_svd_k7, device
                )
                p_off = predict_split_v3_fp32(
                    ema_model,
                    va,
                    tables,
                    va_pop_k7,
                    va_x2_k7,
                    va_cf_f,
                    va_moda,
                    va_hk_k7,
                    va_svd_k7,
                    device,
                    x2_off_mode='full',
                )
                m4, m7, moff = _eval_scored(va, p_k4), _eval_scored(va, p_k7), _eval_scored(va, p_off)
                j_sc = 0.25 * m4 + 0.55 * m7 + 0.20 * moff
                if np.isfinite(j_sc) and j_sc > best_j + 1e-6:
                    best_j, best_step, no_improve = j_sc, step, 0
                    torch.save(ema_model.state_dict(), best_p)
                else:
                    no_improve += 1
                torch.save(
                    {
                        'model': model.state_dict(),
                        'ema': ema_model.state_dict(),
                        'opt': opt.state_dict(),
                        'step': step,
                        'best_j': best_j,
                        'best_step': best_step,
                        'no_improve': no_improve,
                    },
                    ckpt_p,
                )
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
                    f'[v3-val:{args.tag}] step={step} pub_k4={m4:.6f} priv_k7={m7:.6f} x2off={moff:.6f} J={j_sc:.6f} (best={best_step}, no_imp={no_improve})',
                    flush=True,
                )
                if best_j > 0 and (
                    not np.isfinite(j_sc) or (args.collapse_drop > 0 and j_sc < best_j - args.collapse_drop)
                ):
                    print(f'[v3-early-stop:{args.tag}] COLLAPSE GUARD triggered -> exporting best_p!', flush=True)
                    stop_early = True
                elif args.early_stop_patience > 0 and no_improve >= args.early_stop_patience:
                    print(f'[v3-early-stop:{args.tag}] PATIENCE reached -> exporting best_p!', flush=True)
                    stop_early = True
                if args.gdrive_dir:
                    subprocess.run(
                        ['rclone', 'copy', str(out_dir), args.gdrive_dir, '--transfers', '4', '--quiet'],
                        timeout=180,
                        check=False,
                    )
                if stop_early:
                    break
        gc.collect()

    if best_p.exists():
        ema_model.load_state_dict(torch.load(best_p, map_location=device, weights_only=True))

    exports, metrics = {}, {}
    for rname, sp_r, pr, x2r, cfr, mr, hkr, svdr, xoff in (
        ('val', va, va_pop_f, va_x2_f, va_cf_f, va_moda, va_hk_f, va_svd_f, None),
        ('val_k4', va, va_pop_k4, va_x2_k4, va_cf_f, va_moda, va_hk_k4, va_svd_k4, None),
        ('val_k7', va, va_pop_k7, va_x2_k7, va_cf_f, va_moda, va_hk_k7, va_svd_k7, None),
        ('val_k7_x2off', va, va_pop_k7, va_x2_k7, va_cf_f, va_moda, va_hk_k7, va_svd_k7, 'full'),
        ('test', te, te_pop, te_x2, te_cf, te_moda, te_hk, te_svd, None),
        ('test_x2off', te, te_pop, te_x2, te_cf, te_moda, te_hk, te_svd, 'full'),
    ):
        df = predict_split_v3_fp32(ema_model, sp_r, tables, pr, x2r, cfr, mr, hkr, svdr, device, x2_off_mode=xoff)
        p_out = out_dir / f'{args.tag}_{rname}.parquet'
        df.write_parquet(p_out)
        exports[rname] = str(p_out)
        if rname.startswith('val'):
            metrics[rname] = round(_eval_scored(va, df), 6)

    if hold_feeds is not None and len(hold_feeds) > 0:
        tr_pop_oof = pop_tbl.lookup(tr.item, tr.day_np, tr.c_off_np, max_cut_day=CUT_DAYS['fresh'])
        df_oof = predict_split_v3_fp32(
            ema_model, tr, tables, tr_pop_oof, tr_x2, tr_cf, tr_moda, tr_hk, tr_svd, device, feed_indices=hold_feeds
        )
        p_oof = out_dir / f'{args.tag}_train_oof_f{args.oof_fold}.parquet'
        df_oof.write_parquet(p_oof)
        exports[f'train_oof_f{args.oof_fold}'] = str(p_oof)

    res = {
        'tag': args.tag,
        'arch': 'edge_dr_pal_v3',
        'd': args.d,
        'seed': args.seed,
        'steps': step,
        'best_step': best_step,
        'metrics': metrics,
        'elapsed_sec': round(time.time() - t0, 1),
        'exports': exports,
    }
    (out_dir / f'result_{args.tag}.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)
    if args.gdrive_dir:
        subprocess.run(
            ['rclone', 'copy', str(out_dir), args.gdrive_dir, '--transfers', '4', '--quiet'], timeout=300, check=False
        )
    return res


if __name__ == '__main__':
    train_v3()
