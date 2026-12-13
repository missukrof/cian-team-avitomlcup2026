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

from recipes_0400.common.constants import CUT_DAYS, EMB_DIM, scored_feed_mask
from recipes_0400.common.metrics import break_ties_fp32, ndcg_pessimistic_per_feed
from recipes_0400.r1_unified_fusion.agepop_12d import CausalAgePopTable, N_POP_FEATURES
from recipes_0400.r1_unified_fusion.losses_fusion import (
    click_vs_negatives_loss,
    ndcg_lambda_loss,
    order_cat_loss,
    order_prefix_loss,
    within_category_loss,
)
from recipes_0400.r1_unified_fusion.train_r1 import _user_oof_mask
from recipes_0400.r2_deep_cf.behavioral_tables import (
    AudienceProfileTable,
    CompactItemContentIndex,
    ExactCoVisTable,
    SimHashColdTwins,
    TEMPORAL_CUTS,
    train_behavioral_table,
    user_loo_fold,
)
from recipes_0400.r2_deep_cf.deep_cf_model import DeepCFRanker


def _assemble_r2_batch(
    sp: LN_D.Split,
    tables: LN_D.Tables,
    fi: np.ndarray,
    *,
    dom: np.ndarray,
    order_w: np.ndarray | None,
    pop_arr: np.ndarray | None,
    beh_tables: list,
    twin_maps: list,
    covis: ExactCoVisTable,
    audience: AudienceProfileTable,
    device: torch.device,
    cf_drop_prob: float = 0.0,
    pop_drop_prob: float = 0.0,
    gen: torch.Generator | None = None,
) -> dict:
    fi_t = torch.from_numpy(fi.astype(np.int64)).to(sp.device)
    raw = sp.gather(fi_t)
    cm = raw['cm'].to(device)
    hm = raw['hm'].to(device)
    c_emb, c_has = tables.unit(raw['ceidx'])
    h_emb, h_has = tables.unit(raw['heidx'])
    c_emb, c_has = c_emb.to(device), (c_has.to(device) & cm)
    h_emb, h_has = h_emb.to(device), (h_has.to(device) & hm)
    citem = raw['citem'].to(device)
    hitem = raw['hitem'].to(device)
    ccat = raw['ccat'].to(device)
    hcat = raw['hcat'].to(device)
    htyp = raw['htyp'].to(device)
    hsrc = raw['hsrc'].to(device)

    drop_warm = (torch.rand(cm.shape, device=device, generator=gen) < cf_drop_prob) if cf_drop_prob > 0 else None
    cf_list = []
    for tbl, tw in zip(beh_tables, twin_maps):
        vc = tbl.lookup_vectors(citem, c_emb, c_has, ccat, side='V', drop_warm=drop_warm, twin_map=tw)
        vh = tbl.lookup_vectors(hitem, h_emb, h_has, hcat, side='U', typ=htyp, src=hsrc)
        cf_list.append(
            {
                'zc': vc['v'],
                'zh': vh['v'],
                'okc': vc['ok'] & cm,
                'okh': vh['ok'] & hm,
                'warm': vc['warm'],
                'twin': vc['twin'],
                'logc': vc['logc'],
            }
        )

    cv = covis.batch_matrices(citem, hitem, cm, hm)
    aud = audience.batch_features(citem, raw['uemb'].to(device), cm)

    pop_t = None
    if pop_arr is not None:
        ci_np = raw['ci'].cpu().numpy()
        cm_np = raw['cm'].cpu().numpy()
        pv = np.asarray(pop_arr[ci_np], dtype=np.float32)
        pv[~cm_np] = 0.0
        pop_t = torch.from_numpy(pv).to(device)
        if pop_drop_prob > 0:
            dp = torch.rand(cm.shape, device=device, generator=gen) < pop_drop_prob
            pop_t[dp] = 0.0
            if pop_t.shape[-1] > 5:
                pop_t[..., 5] = torch.where(dp & cm, torch.ones_like(pop_t[..., 5]), pop_t[..., 5])

    return {
        'cm': cm,
        'hm': hm,
        'c_emb': c_emb,
        'c_has': c_has,
        'h_emb': h_emb,
        'h_has': h_has,
        'u_emb': raw['uemb'].to(device),
        'c_cat': ccat,
        'h_cat': hcat,
        'h_typ': htyp,
        'h_src': hsrc,
        'f': raw['f'].to(device),
        'tgt': raw['tgt'].to(device),
        'pos': raw['pos'].to(device),
        'is_user0': raw['anon'].to(device),
        'dom': torch.from_numpy(dom[fi].astype(np.float32)).to(device),
        'order_w': None if order_w is None else torch.from_numpy(order_w[fi].astype(np.float32)).to(device),
        'pop': pop_t,
        'cf_tables': cf_list,
        'covis_ch': cv['ch'],
        'covis_S': cv['S'],
        'covis_X': cv['X'],
        'aud_X': aud,
    }


@torch.no_grad()
def predict_r2_fp32(
    model: DeepCFRanker,
    sp: LN_D.Split,
    tables: LN_D.Tables,
    *,
    pop_arr: np.ndarray | None,
    beh_tables: list,
    twin_maps: list,
    covis: ExactCoVisTable,
    audience: AudienceProfileTable,
    device: torch.device,
    batch_feeds: int = 128,
    feed_indices: np.ndarray | None = None,
) -> pl.DataFrame:
    model.eval()
    feeds = np.arange(sp.nf, dtype=np.int64) if feed_indices is None else np.asarray(feed_indices, dtype=np.int64)
    dom_arr = np.ones(sp.nf, dtype=np.float32)
    fids, iids, scores = [], [], []
    for a in range(0, len(feeds), batch_feeds):
        fi = feeds[a : a + batch_feeds]
        b = _assemble_r2_batch(
            sp,
            tables,
            fi,
            dom=dom_arr,
            order_w=None,
            pop_arr=pop_arr,
            beh_tables=beh_tables,
            twin_maps=twin_maps,
            covis=covis,
            audience=audience,
            device=device,
            cf_drop_prob=0.0,
            pop_drop_prob=0.0,
        )
        with torch.autocast(device_type=device.type, enabled=False):
            sc = model(b, return_aux=False).float()
        cm_np = b['cm'].cpu().numpy()
        rows = sp.rows_of(fi)
        fids.append(np.repeat(sp.feed_id[fi], sp.M_np[fi]))
        iids.append(sp.item[rows])
        scores.append(sc.cpu().numpy()[cm_np].astype(np.float64))
    f_arr = np.concatenate(fids)
    i_arr = np.concatenate(iids)
    s_clean = break_ties_fp32(f_arr, i_arr, np.concatenate(scores))
    return pl.DataFrame({'feed_id': f_arr, 'item_id': i_arr, 'score': s_clean})


def run_recipe2(argv=None) -> dict:
    ap = argparse.ArgumentParser(description='Recipe 2: Deep Behavioral CF-Ranker')
    ap.add_argument('--data', required=True)
    ap.add_argument('--store', required=True)
    ap.add_argument('--train-tags', default='')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tag', default='r2_cf_full_s82')
    ap.add_argument('--mode', choices=('cf_full', 'cf_primary'), default='cf_full')
    ap.add_argument('--seed', type=int, default=82)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')

    ap.add_argument('--d', type=int, default=320)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--enc-layers', type=int, default=2)
    ap.add_argument('--dec-layers', type=int, default=4)
    ap.add_argument('--cf-dim', type=int, default=32)
    ap.add_argument('--cf-min-count', type=int, default=5)
    ap.add_argument('--cf-embed-steps', type=int, default=150)
    ap.add_argument('--use-user-loo', type=int, default=1)
    ap.add_argument('--use-period-slice', type=int, default=1)
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--batch-feeds', type=int, default=64)
    ap.add_argument('--lr', type=float, default=4.0e-4)
    ap.add_argument('--warmup', type=int, default=1000)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--pop-drop', type=float, default=0.60)
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--val-every', type=int, default=20000)
    ap.add_argument('--early-stop-drops', type=int, default=3)
    ap.add_argument('--oof-fold', type=int, default=-1)
    args = ap.parse_args(argv)

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device=args.device).manual_seed(args.seed + 31337)

    dev = torch.device(args.device)
    data_dir, store_dir, out_dir = Path(args.data), Path(args.store), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_tags = args.train_tags.split(',') if args.train_tags else LN_D.train_tags()

    data_dev = (
        dev
        if (dev.type == 'cuda' and torch.cuda.get_device_properties(dev).total_memory >= 70 * (1024**3))
        else torch.device('cpu')
    )
    tables = LN_D.Tables(data_dir, ['train', 'val', 'test'], device=data_dev)
    tr = LN_D.Split(store_dir, train_tags, tables.off['train'], data_dev, with_items=True, with_hitem=True)
    va = LN_D.Split(store_dir, ['val'], tables.off['val'], data_dev, with_items=True, with_hitem=True)
    te = LN_D.Split(store_dir, ['test'], tables.off['test'], data_dev, with_items=True, with_hitem=True)

    dom_tr = np.concatenate([np.load(store_dir / t / 'dom_e11.npy') for t in train_tags]).astype(np.float32)
    ow_tr = np.concatenate([np.load(store_dir / t / 'order_w_e11.npy') for t in train_tags]).astype(np.float32)
    hold_tr = np.concatenate([np.load(store_dir / t / 'hold_e11.npy') for t in train_tags]).astype(np.bool_)

    print(f'[r2] loaded splits: train={tr.nf} feeds, val={va.nf}, test={te.nf} (data_dev={data_dev})', flush=True)
    content_index = CompactItemContentIndex.from_split(tr, tables)
    h_items_tr = tr.h_item.cpu().numpy().astype(np.int64)
    h_off_tr = np.r_[0, np.cumsum(tr.H_np)]
    h_cat_tr = tr.h_cat.cpu().numpy().astype(np.int64)
    h_typ_tr = tr.h_typ.cpu().numpy().astype(np.int64)
    h_src_tr = tr.h_src.cpu().numpy().astype(np.int64)

    full_mask = np.ones(tr.nf, dtype=np.bool_)
    k4_mask = tr.day_np < CUT_DAYS['k4']
    k7_mask = tr.day_np < CUT_DAYS['k7']
    if not k7_mask.any():
        k7_mask = full_mask
    if not k4_mask.any():
        k4_mask = full_mask

    dir_full = train_behavioral_table(
        name='dir_full',
        mode='dir',
        h_items=h_items_tr,
        h_off=h_off_tr,
        h_cat=h_cat_tr,
        h_typ=h_typ_tr,
        h_src=h_src_tr,
        content_index=content_index,
        feed_mask=full_mask,
        dim=args.cf_dim,
        min_count=args.cf_min_count,
        steps=args.cf_embed_steps,
        device=args.device,
        seed=args.seed,
    )
    sym_full = train_behavioral_table(
        name='sym_full',
        mode='sym',
        h_items=h_items_tr,
        h_off=h_off_tr,
        h_cat=h_cat_tr,
        h_typ=h_typ_tr,
        h_src=h_src_tr,
        content_index=content_index,
        feed_mask=full_mask,
        dim=args.cf_dim,
        min_count=args.cf_min_count,
        steps=args.cf_embed_steps,
        device=args.device,
        seed=args.seed + 1,
    )
    dir_k4 = train_behavioral_table(
        name='dir_k4',
        mode='dir',
        h_items=h_items_tr,
        h_off=h_off_tr,
        h_cat=h_cat_tr,
        h_typ=h_typ_tr,
        h_src=h_src_tr,
        content_index=content_index,
        feed_mask=k4_mask,
        dim=args.cf_dim,
        min_count=args.cf_min_count,
        steps=args.cf_embed_steps,
        device=args.device,
        seed=args.seed + 2,
        Q_align_ref=dir_full,
    )
    sym_k4 = train_behavioral_table(
        name='sym_k4',
        mode='sym',
        h_items=h_items_tr,
        h_off=h_off_tr,
        h_cat=h_cat_tr,
        h_typ=h_typ_tr,
        h_src=h_src_tr,
        content_index=content_index,
        feed_mask=k4_mask,
        dim=args.cf_dim,
        min_count=args.cf_min_count,
        steps=args.cf_embed_steps,
        device=args.device,
        seed=args.seed + 3,
        Q_align_ref=sym_full,
    )
    dir_k7 = train_behavioral_table(
        name='dir_k7',
        mode='dir',
        h_items=h_items_tr,
        h_off=h_off_tr,
        h_cat=h_cat_tr,
        h_typ=h_typ_tr,
        h_src=h_src_tr,
        content_index=content_index,
        feed_mask=k7_mask,
        dim=args.cf_dim,
        min_count=args.cf_min_count,
        steps=args.cf_embed_steps,
        device=args.device,
        seed=args.seed + 4,
        Q_align_ref=dir_full,
    )
    sym_k7 = train_behavioral_table(
        name='sym_k7',
        mode='sym',
        h_items=h_items_tr,
        h_off=h_off_tr,
        h_cat=h_cat_tr,
        h_typ=h_typ_tr,
        h_src=h_src_tr,
        content_index=content_index,
        feed_mask=k7_mask,
        dim=args.cf_dim,
        min_count=args.cf_min_count,
        steps=args.cf_embed_steps,
        device=args.device,
        seed=args.seed + 5,
        Q_align_ref=sym_full,
    )

    n_loo = 2
    loo_folds = user_loo_fold(tr.user_id, tr.feed_id, n_folds=n_loo) if args.use_user_loo else None
    loo_dir, loo_sym = [], []
    if args.use_user_loo:
        for fk in range(n_loo):
            m_fk = loo_folds != fk
            loo_dir.append(
                train_behavioral_table(
                    name=f'dir_loo{fk}',
                    mode='dir',
                    h_items=h_items_tr,
                    h_off=h_off_tr,
                    h_cat=h_cat_tr,
                    h_typ=h_typ_tr,
                    h_src=h_src_tr,
                    content_index=content_index,
                    feed_mask=m_fk,
                    dim=args.cf_dim,
                    min_count=args.cf_min_count,
                    steps=max(40, args.cf_embed_steps // 2),
                    device=args.device,
                    seed=args.seed + 10 + fk,
                    Q_align_ref=dir_full,
                )
            )
            loo_sym.append(
                train_behavioral_table(
                    name=f'sym_loo{fk}',
                    mode='sym',
                    h_items=h_items_tr,
                    h_off=h_off_tr,
                    h_cat=h_cat_tr,
                    h_typ=h_typ_tr,
                    h_src=h_src_tr,
                    content_index=content_index,
                    feed_mask=m_fk,
                    dim=args.cf_dim,
                    min_count=args.cf_min_count,
                    steps=max(40, args.cf_embed_steps // 2),
                    device=args.device,
                    seed=args.seed + 20 + fk,
                    Q_align_ref=sym_full,
                )
            )

    def _twin_idx(tbl):
        if len(tbl.warm_items) == 0:
            return SimHashColdTwins(
                np.zeros((0, EMB_DIM), np.float32), np.zeros(0, np.int32), warm_ids=np.zeros(0, np.int64)
            )
        embs, cats = content_index.gather(tbl.warm_items)
        return SimHashColdTwins(embs, cats.astype(np.int32), warm_ids=tbl.warm_items, cos_thr=0.97, seed=args.seed)

    tw_full = [_twin_idx(dir_full), _twin_idx(sym_full)]
    tw_k4 = [_twin_idx(dir_k4), _twin_idx(sym_k4)]
    tw_k7 = [_twin_idx(dir_k7), _twin_idx(sym_k7)]

    covis_full = ExactCoVisTable.build_from_histories(h_items_tr, h_off_tr, full_mask)
    covis_k4 = ExactCoVisTable.build_from_histories(h_items_tr, h_off_tr, k4_mask)
    covis_k7 = ExactCoVisTable.build_from_histories(h_items_tr, h_off_tr, k7_mask)

    aud_full = AudienceProfileTable.build(
        h_items_tr, h_off_tr, tr.uemb.cpu().numpy(), tr.user_id, tr.feed_id, full_mask
    )
    aud_k4 = AudienceProfileTable.build(h_items_tr, h_off_tr, tr.uemb.cpu().numpy(), tr.user_id, tr.feed_id, k4_mask)
    aud_k7 = AudienceProfileTable.build(h_items_tr, h_off_tr, tr.uemb.cpu().numpy(), tr.user_id, tr.feed_id, k7_mask)

    if args.use_period_slice:
        h_all = np.concatenate(
            [h_items_tr, va.h_item.cpu().numpy().astype(np.int64), te.h_item.cpu().numpy().astype(np.int64)]
        )
        off_all = np.r_[0, np.cumsum(np.concatenate([tr.H_np, va.H_np, te.H_np]))]
        u_all = np.concatenate([tr.uemb.cpu().numpy(), va.uemb.cpu().numpy(), te.uemb.cpu().numpy()], axis=0)
        uid_all = np.concatenate([tr.user_id, va.user_id, te.user_id])
        fid_all = np.concatenate([tr.feed_id, va.feed_id, te.feed_id])
        covis_test = ExactCoVisTable.build_from_histories(h_all, off_all, np.ones(len(fid_all), dtype=np.bool_))
        aud_test = AudienceProfileTable.build(
            h_all, off_all, u_all, uid_all, fid_all, np.ones(len(fid_all), dtype=np.bool_)
        )
    else:
        covis_test, aud_test = covis_full, aud_full

    tr_warm_rate = float(np.isin(tr.item, dir_full.warm_items).mean()) if len(dir_full.warm_items) else 0.0
    te_warm_rate = float(np.isin(te.item, dir_full.warm_items).mean()) if len(dir_full.warm_items) else 0.0
    cf_drop_auto = (
        float(np.clip(1.0 - (te_warm_rate / max(tr_warm_rate, 1e-6)), 0.15, 0.70)) if tr_warm_rate > 0 else 0.25
    )

    use_pop = args.mode == 'cf_full'
    agepop = CausalAgePopTable(store_dir, train_tags) if use_pop else None
    pop_val_fresh = agepop.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['fresh']) if use_pop else None
    pop_val_k4 = agepop.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['k4']) if use_pop else None
    pop_val_k7 = agepop.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['k7']) if use_pop else None
    pop_test = agepop.lookup(te.item, te.day_np, te.c_off_np, max_cut_day=CUT_DAYS['fresh']) if use_pop else None

    fit_mask = ~hold_tr
    oof_pred_feeds = None
    if args.oof_fold in (0, 1):
        is_vf = _user_oof_mask(tr.user_id, tr.feed_id, args.oof_fold)
        oof_pred_feeds = np.flatnonzero(is_vf)
        fit_mask = fit_mask & ~is_vf
    fit_feeds = np.flatnonzero(fit_mask)

    model = DeepCFRanker(
        mode=args.mode,
        d=args.d,
        heads=args.heads,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        cf_dim=args.cf_dim,
        n_cf_tables=2,
        pop_dim=N_POP_FEATURES if use_pop else 0,
    ).to(dev)
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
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
        model.load_state_dict(ck['model'])
        ema.load_state_dict(ck['ema'])
        if 'opt' in ck:
            opt.load_state_dict(ck['opt'])
        step = int(ck.get('step', 0))
        print(f'[r2] resumed {args.tag} from step {step}/{total_steps}', flush=True)
    if best_ckpt_path.exists():
        bk = torch.load(best_ckpt_path, map_location='cpu', weights_only=False)
        best_score = float(bk.get('best_score', -1.0))
        best_step = int(bk.get('step', 0))

    keep_v = scored_feed_mask(va.feed_id, va.user_id, va.ts)
    code_v = np.repeat(np.arange(va.nf, dtype=np.int64), va.M_np)
    tgt_v = va.c_tgt.cpu().numpy().astype(np.float64)
    eval_v = lambda df: round(float(ndcg_pessimistic_per_feed(code_v, tgt_v, df['score'].to_numpy())[keep_v].mean()), 6)

    print(
        f'[r2] tables ready ({time.time() - t0:.0f}s); starting training: total_steps={total_steps}, cf_drop_auto={cf_drop_auto:.3f}, amp={amp_dtype}',
        flush=True,
    )
    model.train()
    stop_early = False
    for ep in range(args.epochs):
        if step >= total_steps or stop_early:
            break
        pop_tr = agepop.lookup(tr.item, tr.day_np, tr.c_off_np, sample_lag_rng=rng) if use_pop else None
        fold_groups = (
            [fit_feeds[loo_folds[fit_feeds] == fk] for fk in range(n_loo)] if args.use_user_loo else [fit_feeds]
        )
        for fk, grp in enumerate(fold_groups):
            if len(grp) < 2 or step >= total_steps or stop_early:
                continue
            perm = rng.permutation(grp)
            cur_tbls = [loo_dir[fk], loo_sym[fk]] if args.use_user_loo else [dir_k7, sym_k7]

            cur_twins = [None, None]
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
                b = _assemble_r2_batch(
                    tr,
                    tables,
                    fi,
                    dom=dom_tr,
                    order_w=ow_tr,
                    pop_arr=pop_tr,
                    beh_tables=cur_tbls,
                    twin_maps=cur_twins,
                    covis=covis_k7,
                    audience=aud_k7,
                    device=dev,
                    cf_drop_prob=cf_drop_auto,
                    pop_drop_prob=args.pop_drop if use_pop else 0.0,
                    gen=gen,
                )
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    sc, ord_sc = model(b, return_aux=True)
                    loss = (
                        click_vs_negatives_loss(sc, b['tgt'], b['cm'])
                        + 0.5 * within_category_loss(sc, b['c_cat'], b['tgt'], b['cm'])
                        + 0.3 * ndcg_lambda_loss(sc, b['tgt'], b['cm'])
                        + 5.0 * order_prefix_loss(ord_sc, b['pos'], b['cm'], tau=10.0, order_weight=b['order_w'])
                        + 5.0
                        * order_cat_loss(ord_sc, b['pos'], b['c_cat'], b['cm'], tau=3.0, order_weight=b['order_w'])
                    )
                if not torch.isfinite(loss):
                    opt.zero_grad(set_to_none=True)
                    step += 1
                    continue
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    if torch.isfinite(gn):
                        scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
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
                        f'[r2] step {step}/{total_steps} (ep {ep + 1}) loss={float(loss.detach()):.4f} elapsed={time.time() - t0:.0f}s',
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
                if args.val_every > 0 and total_steps >= 5000 and (step % args.val_every == 0):
                    vk4_live = eval_v(
                        predict_r2_fp32(
                            ema,
                            va,
                            tables,
                            pop_arr=pop_val_k4,
                            beh_tables=[dir_k4, sym_k4],
                            twin_maps=tw_k4,
                            covis=covis_k4,
                            audience=aud_k4,
                            device=dev,
                        )
                    )
                    vk7_live = eval_v(
                        predict_r2_fp32(
                            ema,
                            va,
                            tables,
                            pop_arr=pop_val_k7,
                            beh_tables=[dir_k7, sym_k7],
                            twin_maps=tw_k7,
                            covis=covis_k7,
                            audience=aud_k7,
                            device=dev,
                        )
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
                        'val_k4_pub': vk4_live,
                        'val_k7_priv': vk7_live,
                        'best_step': best_step,
                        'elapsed_sec': round(time.time() - t0, 1),
                    }
                    with open(out_dir / f'metrics_{args.tag}.jsonl', 'a') as mf:
                        mf.write(json.dumps(m_rec) + '\n')
                    print(
                        f'[r2-val] step {step}/{total_steps} val_k4_pub={vk4_live:.6f} val_k7_priv={vk7_live:.6f} (best_step={best_step})',
                        flush=True,
                    )
                    if args.early_stop_drops > 0 and drops_since_best >= args.early_stop_drops:
                        print(
                            f'[r2] early stopping at step {step}: {drops_since_best} drops >0.0020 below best_step={best_step}',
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
            f'[r2] restored best EMA from step {bk.get("step")} (score={bk.get("best_score"):.6f}) for export',
            flush=True,
        )

    val_fresh = predict_r2_fp32(
        ema,
        va,
        tables,
        pop_arr=pop_val_fresh,
        beh_tables=[dir_full, sym_full],
        twin_maps=tw_full,
        covis=covis_full,
        audience=aud_full,
        device=dev,
    )
    val_k4 = predict_r2_fp32(
        ema,
        va,
        tables,
        pop_arr=pop_val_k4,
        beh_tables=[dir_k4, sym_k4],
        twin_maps=tw_k4,
        covis=covis_k4,
        audience=aud_k4,
        device=dev,
    )
    val_k7 = predict_r2_fp32(
        ema,
        va,
        tables,
        pop_arr=pop_val_k7,
        beh_tables=[dir_k7, sym_k7],
        twin_maps=tw_k7,
        covis=covis_k7,
        audience=aud_k7,
        device=dev,
    )
    test_df = predict_r2_fp32(
        ema,
        te,
        tables,
        pop_arr=pop_test,
        beh_tables=[dir_full, sym_full],
        twin_maps=tw_full,
        covis=covis_test,
        audience=aud_test,
        device=dev,
    )

    exports = {}
    for suf, df in (('val', val_fresh), ('val_k4', val_k4), ('val_k7', val_k7), ('test', test_df)):
        p = out_dir / f'{args.tag}_{suf}.parquet'
        df.write_parquet(p)
        exports[suf] = str(p)

    if oof_pred_feeds is not None and len(oof_pred_feeds):
        pop_oof = (
            agepop.lookup(tr.item, tr.day_np, tr.c_off_np, sample_lag_rng=np.random.default_rng(args.seed + 77))
            if use_pop
            else None
        )
        oof_df = predict_r2_fp32(
            ema,
            tr,
            tables,
            pop_arr=pop_oof,
            beh_tables=[dir_k7, sym_k7],
            twin_maps=tw_k7,
            covis=covis_k7,
            audience=aud_k7,
            device=dev,
            feed_indices=oof_pred_feeds,
        )
        p_oof = out_dir / f'{args.tag}_train_oof_f{args.oof_fold}.parquet'
        oof_df.write_parquet(p_oof)
        exports['train_oof'] = str(p_oof)

    res = {
        'tag': args.tag,
        'mode': args.mode,
        'cf_drop_auto': round(cf_drop_auto, 4),
        'warm_items_full': int(len(dir_full.warm_items)),
        'steps': step,
        'val_fresh': eval_v(val_fresh),
        'val_k4_pub': eval_v(val_k4),
        'val_k7_priv': eval_v(val_k7),
        'elapsed_sec': round(time.time() - t0, 2),
        'exports': exports,
    }
    (out_dir / f'result_{args.tag}.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)
    return res


if __name__ == '__main__':
    run_recipe2()
