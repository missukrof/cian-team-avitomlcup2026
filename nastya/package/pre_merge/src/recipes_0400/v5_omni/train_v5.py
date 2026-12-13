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
from recipes_0400.r1_unified_fusion.agepop_12d import CausalAgePopTable
from recipes_0400.r1_unified_fusion.hist_restore import apply_hist_restore
from recipes_0400.r1_unified_fusion.losses_fusion import (
    click_vs_negatives_loss,
    order_cat_loss,
    order_prefix_loss,
    within_category_loss,
)
from recipes_0400.v2_0406.train_v2 import (
    N_V3_FEATURES,
    PairConcatView,
    SplitMmapConcat,
    _eval_scored,
    ensure_fusion_features,
)
from recipes_0400.v4_0410.apex_ranker_v4 import exact_lambdarank_loss
from recipes_0400.v4_0410.train_v4 import wsd_lr_and_aux
from recipes_0400.v5_omni.omni_arch import OmniRankerV5
from recipes_0400.v5_omni.omni_features import (
    N_OMNI_CTX,
    N_OMNI_FUT,
    compute_omni_ctx_features,
    compute_omni_fut_features,
)


def ensure_omni_split_cache(
    sp_dir: Path,
    sp: LN_D.Split,
    tables: LN_D.Tables,
    split_key: str,
) -> tuple[Path, Path]:
    """Compute & cache omni_ctx_v5.npy and omni_fut_v5.npy inside store/<split> with <1.5 GiB peak RAM."""
    p_ctx = sp_dir / 'omni_ctx_v5.npy'
    p_fut = sp_dir / 'omni_fut_v5.npy'
    h_off_np = np.r_[0, np.cumsum(sp.H_np).astype(np.int64)]
    if not p_ctx.exists():
        nf = sp.nf
        nc = int(sp.c_off_np[-1])
        ctx_all = np.zeros((nc, N_OMNI_CTX), dtype=np.float16)
        ce_idx_all = sp.c_eidx.cpu().numpy()
        he_idx_all = sp.h_eidx.cpu().numpy()
        ccat_all = sp.c_cat.cpu().numpy()
        cf_all = sp.c_f.cpu().numpy()
        hcat_all = sp.h_cat.cpu().numpy()
        htyp_all = sp.h_typ.cpu().numpy()
        ue_all = sp.uemb.cpu().numpy().astype(np.float32) / 127.0
        chunk_f = 16384
        for f0 in range(0, nf, chunk_f):
            f1 = min(f0 + chunk_f, nf)
            ca, cb = int(sp.c_off_np[f0]), int(sp.c_off_np[f1])
            ha, hb = int(h_off_np[f0]), int(h_off_np[f1])
            ce_i = ce_idx_all[ca:cb]
            he_i = he_idx_all[ha:hb]
            ce = (
                tables.E[torch.from_numpy(np.maximum(ce_i, 0)).to(tables.E.device)].cpu().numpy().astype(np.float32)
                / 127.0
            )
            he = (
                (
                    tables.E[torch.from_numpy(np.maximum(he_i, 0)).to(tables.E.device)].cpu().numpy().astype(np.float32)
                    / 127.0
                )
                if hb > ha
                else np.zeros((0, 128), dtype=np.float32)
            )
            ctx_all[ca:cb] = compute_omni_ctx_features(
                ce,
                he,
                ue_all[f0:f1],
                sp.c_off_np[f0 : f1 + 1] - ca,
                h_off_np[f0 : f1 + 1] - ha,
                ccat_all[ca:cb],
                cf_all[ca:cb],
                hcat_all[ha:hb],
                htyp_all[ha:hb],
                c_has_emb=(ce_i >= 0),
                h_has_emb=(he_i >= 0),
            )
        np.save(p_ctx.with_suffix('.tmp.npy'), ctx_all)
        p_ctx.with_suffix('.tmp.npy').replace(p_ctx)
        print(f'[omni-cache] saved {p_ctx} {ctx_all.shape}', flush=True)
    if not p_fut.exists():
        c_ts = np.repeat(sp.ts, sp.M_np).astype(np.int64)
        c_uid = np.repeat(sp.user_id, sp.M_np).astype(np.int64)
        cf = sp.c_f.cpu().numpy()
        hitem_p = sp_dir / 'hitem.npy'
        if hitem_p.exists():
            h_item = np.load(hitem_p)
        elif sp.h_item is not None:
            h_item = sp.h_item.cpu().numpy()
        else:
            h_item = np.zeros(0, dtype=np.int64)
        if len(h_item) > 0:
            h_ts = np.repeat(sp.ts, sp.H_np).astype(np.int64)
            h_uid = np.repeat(sp.user_id, sp.H_np).astype(np.int64)
            h_pos = np.arange(len(h_item), dtype=np.int32) - np.repeat(h_off_np[:-1].astype(np.int32), sp.H_np)
        else:
            h_ts = h_uid = h_pos = np.zeros(0, dtype=np.int64)
        ue_f = sp.uemb.cpu().numpy().astype(np.float32) / 127.0
        c_uemb = np.repeat(ue_f, sp.M_np, axis=0)
        h_uemb = np.repeat(ue_f, sp.H_np, axis=0) if len(h_item) > 0 else None
        fut = compute_omni_fut_features(
            sp.item,
            c_ts,
            cf[:, 0],
            cf[:, 4],
            c_uid,
            h_item,
            h_ts,
            h_pos,
            h_uid,
            h_type=sp.h_typ.cpu().numpy() if len(h_item) > 0 else None,
            h_src=sp.h_src.cpu().numpy() if len(h_item) > 0 else None,
            c_uemb=c_uemb,
            h_uemb=h_uemb,
        )
        np.save(p_fut.with_suffix('.tmp.npy'), fut)
        p_fut.with_suffix('.tmp.npy').replace(p_fut)
        print(f'[omni-cache] saved {p_fut} {fut.shape}', flush=True)
    return p_ctx, p_fut


def _take_flat(arr, flat_idx: np.ndarray) -> np.ndarray:
    return np.asarray(arr[flat_idx], dtype=np.float32)


def gather_omni_batch(
    sp: LN_D.Split,
    tables: LN_D.Tables,
    fi: np.ndarray,
    *,
    pop_arr,
    x2_arr,
    cf_arr,
    moda_arr,
    v3_arr,
    ctx_arr,
    fut_arr,
    order_w: np.ndarray | None,
    device: torch.device,
    x2_off_mode: str | None = None,
    max_cand: int = 300,
    max_hist: int = 256,
) -> dict[str, torch.Tensor]:
    B = len(fi)
    m_arr = np.minimum(sp.M_np[fi], max_cand).astype(np.int64)
    h_arr = np.minimum(sp.H_np[fi], max_hist).astype(np.int64)
    M = max(1, int(m_arr.max()))
    K = max(1, int(h_arr.max()))

    h_off_np = getattr(sp, '_h_off_np', None)
    if h_off_np is None:
        h_off_np = np.r_[0, np.cumsum(sp.H_np).astype(np.int64)]
        sp._h_off_np = h_off_np

    ar_m = np.arange(M, dtype=np.int64)[None, :]
    cm_np = ar_m < m_arr[:, None]
    c_starts = sp.c_off_np[fi].astype(np.int64)
    c_idx_np = np.where(cm_np, c_starts[:, None] + ar_m, 0)
    flat_c_idx = c_idx_np[cm_np]

    ar_k = np.arange(K, dtype=np.int64)[None, :]
    hm_np = ar_k < h_arr[:, None]
    h_starts = h_off_np[fi].astype(np.int64)
    h_idx_np = np.where(hm_np, h_starts[:, None] + ar_k, 0)

    sdev = sp.c_eidx.device
    c_idx_t = torch.from_numpy(c_idx_np).to(sdev)
    h_idx_t = torch.from_numpy(h_idx_np).to(sdev)
    cm_t = torch.from_numpy(cm_np).to(device)
    hm_t = torch.from_numpy(hm_np).to(device)

    c_eidx = torch.where(
        cm_t, sp.c_eidx[c_idx_t].to(device, dtype=torch.long), torch.full((B, M), -1, device=device, dtype=torch.long)
    )
    h_eidx = torch.where(
        hm_t, sp.h_eidx[h_idx_t].to(device, dtype=torch.long), torch.full((B, K), -1, device=device, dtype=torch.long)
    )
    c_cat = torch.where(
        cm_t, sp.c_cat[c_idx_t].to(device, dtype=torch.long), torch.zeros((B, M), device=device, dtype=torch.long)
    )
    h_cat = torch.where(
        hm_t, sp.h_cat[h_idx_t].to(device, dtype=torch.long), torch.zeros((B, K), device=device, dtype=torch.long)
    )
    h_type = torch.where(
        hm_t, sp.h_typ[h_idx_t].to(device, dtype=torch.long), torch.zeros((B, K), device=device, dtype=torch.long)
    )
    h_src = torch.where(
        hm_t, sp.h_src[h_idx_t].to(device, dtype=torch.long), torch.zeros((B, K), device=device, dtype=torch.long)
    )
    c_f = sp.c_f[c_idx_t].to(device, dtype=torch.float32) * cm_t.unsqueeze(-1).float()
    tgt = (
        (sp.c_tgt[c_idx_t].to(device, dtype=torch.float32) * cm_t.float())
        if sp.c_tgt is not None
        else torch.zeros((B, M), device=device)
    )
    pos = (
        (sp.c_pos[c_idx_t].to(device, dtype=torch.float32) * cm_t.float())
        if sp.c_pos is not None
        else torch.zeros((B, M), device=device)
    )

    pop = np.zeros((B, M, 12), dtype=np.float32)
    x2 = np.zeros((B, M, 47), dtype=np.float32)
    cf = np.zeros((B, M, 18), dtype=np.float32)
    moda = np.zeros((B, M, 30), dtype=np.float32)
    v3 = np.zeros((B, M, N_V3_FEATURES), dtype=np.float32)
    ctx = np.zeros((B, M, N_OMNI_CTX), dtype=np.float32)
    fut = np.zeros((B, M, N_OMNI_FUT), dtype=np.float32)
    is_cold = np.zeros((B, M), dtype=np.float32)

    if len(flat_c_idx) > 0:
        if pop_arr is not None:
            p_f = _take_flat(pop_arr, flat_c_idx)
            pop[cm_np, : p_f.shape[1]] = p_f
            is_cold[cm_np] = (p_f[:, 0] <= 1e-6).astype(np.float32)
        else:
            is_cold_t = (c_f[:, :, 4] <= 1e-6).float() * cm_t.float()
            is_cold = is_cold_t.cpu().numpy()
        if x2_off_mode != 'full':
            if x2_arr is not None:
                x2[cm_np] = _take_flat(x2_arr, flat_c_idx)
            if moda_arr is not None:
                moda[cm_np] = _take_flat(moda_arr, flat_c_idx)
            if fut_arr is not None:
                fut[cm_np] = _take_flat(fut_arr, flat_c_idx)
        if cf_arr is not None:
            cf[cm_np] = _take_flat(cf_arr, flat_c_idx)
        if v3_arr is not None:
            v3_f = _take_flat(v3_arr, flat_c_idx)
            if x2_off_mode == 'full':
                v3_f[:, :28] = 0.0
            v3[cm_np] = v3_f
        if ctx_arr is not None:
            ctx[cm_np] = _take_flat(ctx_arr, flat_c_idx)

    c_has = (c_eidx >= 0) & cm_t
    h_has = (h_eidx >= 0) & hm_t
    c_eidx_e = c_eidx.clamp_min(0).to(tables.E.device)
    h_eidx_e = h_eidx.clamp_min(0).to(tables.E.device)
    c_emb = (tables.E[c_eidx_e].float() / 127.0).to(device) * c_has.unsqueeze(-1).float()
    h_emb = (tables.E[h_eidx_e].float() / 127.0).to(device) * h_has.unsqueeze(-1).float()
    fi_t = torch.from_numpy(np.asarray(fi, dtype=np.int64)).to(sp.uemb.device)
    u_emb = (sp.uemb[fi_t].float() / 127.0).to(device)

    return {
        'cm': cm_t,
        'hm': hm_t,
        'c_has': c_has,
        'h_has': h_has,
        'c_emb': c_emb,
        'h_emb': h_emb,
        'u_emb': u_emb,
        'c_cat': c_cat,
        'h_cat': h_cat,
        'h_type': h_type,
        'h_src': h_src,
        'c_f': c_f,
        'tgt': tgt,
        'pos': pos,
        'pop': torch.from_numpy(pop).to(device),
        'x2': torch.from_numpy(x2).to(device),
        'cf': torch.from_numpy(cf).to(device),
        'moda': torch.from_numpy(moda).to(device),
        'v3': torch.from_numpy(v3).to(device),
        'omni_ctx': torch.from_numpy(ctx).to(device),
        'omni_fut': torch.from_numpy(fut).to(device),
        'is_cold': torch.from_numpy(is_cold).to(device),
        'uid0': torch.from_numpy((sp.user_id[fi] == 0).astype(np.float32)).to(device),
        'order_w': torch.from_numpy(order_w[fi] if order_w is not None else np.zeros(B, dtype=np.float32)).to(device),
    }


@torch.no_grad()
def predict_omni_fp32(
    model: OmniRankerV5, sp: LN_D.Split, tables: LN_D.Tables, *, device: torch.device, batch_feeds: int = 32, **kw
) -> pl.DataFrame:
    model.eval()
    nf = sp.nf
    scores = np.zeros(int(sp.c_off_np[-1]), dtype=np.float32)
    for bi in range(0, nf, batch_feeds):
        fi = np.arange(bi, min(bi + batch_feeds, nf), dtype=np.int64)
        b = gather_omni_batch(sp, tables, fi, order_w=None, device=device, **kw)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=(device.type == 'cuda' and torch.cuda.is_bf16_supported()),
        ):
            sc = model(b, return_aux=False).float().cpu().numpy()
        for ii, fidx in enumerate(fi):
            a, b0 = int(sp.c_off_np[fidx]), int(sp.c_off_np[fidx + 1])
            m = min(b0 - a, sc.shape[1])
            scores[a : a + m] = sc[ii, :m]
    return pl.DataFrame(
        {
            'feed_id': np.repeat(sp.feed_id, sp.M_np).astype(np.int64),
            'item_id': sp.item.astype(np.int64),
            'score': scores,
        }
    )


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--store', required=True)
    ap.add_argument('--dom-table', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tag', default='omni_v5_d384_s96')
    ap.add_argument('--d', type=int, default=384)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--n-hist', type=int, default=2)
    ap.add_argument('--n-cand', type=int, default=4)
    ap.add_argument('--dropout', type=float, default=0.05)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--max-steps', type=int, default=120000)
    ap.add_argument('--batch-feeds', type=int, default=16)
    ap.add_argument('--grad-accum', type=int, default=2)
    ap.add_argument('--train-tail', type=int, default=8)
    ap.add_argument('--lr', type=float, default=2.5e-4)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--ema', type=float, default=0.9995)
    ap.add_argument('--fut-drop', type=float, default=0.35)
    ap.add_argument('--pop-drop', type=float, default=0.50)
    ap.add_argument('--cf-drop', type=float, default=0.25)
    ap.add_argument('--val-every', type=int, default=15000)
    ap.add_argument(
        '--val-cooldown-steps',
        type=int,
        default=0,
        help='Optional frozen train+val cooldown steps AFTER clean train-only export (e.g. 4000)',
    )
    ap.add_argument('--val-cooldown-lr', type=float, default=3e-5)
    ap.add_argument('--seed', type=int, default=96)
    ap.add_argument('--gdrive-dir', default='')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    use_bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()

    data_dir, store, out_dir = Path(args.data), Path(args.store), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_tr_tags = LN_D.train_tags()
    tr_tags = all_tr_tags[-args.train_tail :] if args.train_tail > 0 else all_tr_tags
    restore_dir = ensure_fusion_features(store, all_tr_tags, args)

    data_dev = (
        device
        if (device.type == 'cuda' and torch.cuda.get_device_properties(device).total_memory >= 70 * (1024**3))
        else torch.device('cpu')
    )
    tables = LN_D.Tables(data_dir, ['train', 'val', 'test'], device=data_dev)
    va = LN_D.Split(store, ['val'], tables.off['val'], data_dev, with_items=True, with_hitem=False)
    te = LN_D.Split(store, ['test'], tables.off['test'], data_dev, with_items=True, with_hitem=False)
    for sp, nm in ((va, 'val'), (te, 'test')):
        sp.h_eidx.copy_(
            torch.from_numpy(
                apply_hist_restore(sp.h_eidx.cpu().numpy(), restore_dir / f'{nm}.npz', tables.off['train'])
            ).to(data_dev)
        )

    va_ctx_p, va_fut_p = ensure_omni_split_cache(store / 'val', va, tables, 'val')
    te_ctx_p, te_fut_p = ensure_omni_split_cache(store / 'test', te, tables, 'test')
    va_ctx, va_fut = np.load(va_ctx_p), np.load(va_fut_p)
    te_ctx, te_fut = np.load(te_ctx_p), np.load(te_fut_p)

    tr_ctx_paths, tr_fut_paths = [], []
    for t in tr_tags:
        p1, p2 = store / t / 'omni_ctx_v5.npy', store / t / 'omni_fut_v5.npy'
        if not (p1.exists() and p2.exists()):
            sp1 = LN_D.Split(store, [t], tables.off['train'], torch.device('cpu'), with_items=True, with_hitem=False)
            p1, p2 = ensure_omni_split_cache(store / t, sp1, tables, 'train')
            del sp1
            gc.collect()
        tr_ctx_paths.append(p1)
        tr_fut_paths.append(p2)

    tr = LN_D.Split(store, tr_tags, tables.off['train'], data_dev, with_items=True, with_hitem=False)
    tr_ow = np.concatenate([np.load(store / t / 'order_w_e11.npy') for t in tr_tags]).astype(np.float32)
    hold_tr = np.concatenate([np.load(store / t / 'hold_e11.npy') for t in tr_tags]).astype(np.bool_)

    pop_tbl = CausalAgePopTable(store, all_tr_tags)
    va_pop_f = pop_tbl.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['fresh'])
    va_pop_k4 = pop_tbl.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['k4'])
    va_pop_k7 = pop_tbl.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['k7'])
    te_pop = pop_tbl.lookup(te.item, te.day_np, te.c_off_np, max_cut_day=CUT_DAYS['fresh'])

    va_x2_f, va_x2_k4, va_x2_k7 = [
        np.asarray(np.load(store / f'val/xcand_x2ext{s}.npy'), dtype=np.float16) for s in ('', '_k4', '_k7')
    ]
    te_x2 = np.asarray(np.load(store / 'test/xcand_x2ext.npy'), dtype=np.float16)
    va_cf, te_cf = (
        np.asarray(np.load(store / 'val/xcand_cf18.npy'), dtype=np.float16),
        np.asarray(np.load(store / 'test/xcand_cf18.npy'), dtype=np.float16),
    )
    va_moda, te_moda = (
        np.asarray(np.load(store / 'val/modA_v2.npy'), dtype=np.float16),
        np.asarray(np.load(store / 'test/modA_v2.npy'), dtype=np.float16),
    )
    va_v3_f = PairConcatView(np.load(store / 'val/f5_hawkes_28d.npy'), np.load(store / 'val/svd64_16d.npy'))
    va_v3_k4 = PairConcatView(np.load(store / 'val/f5_hawkes_28d_k4.npy'), np.load(store / 'val/svd64_16d_k4.npy'))
    va_v3_k7 = PairConcatView(np.load(store / 'val/f5_hawkes_28d_k7.npy'), np.load(store / 'val/svd64_16d_k7.npy'))
    te_v3 = PairConcatView(np.load(store / 'test/f5_hawkes_28d.npy'), np.load(store / 'test/svd64_16d.npy'))

    tr_x2 = SplitMmapConcat([store / t / 'xcand_x2ext_e0.npy' for t in tr_tags])
    tr_moda = SplitMmapConcat([store / t / 'modA_v2_e0.npy' for t in tr_tags])
    tr_cf = SplitMmapConcat([store / t / 'xcand_cf18.npy' for t in tr_tags])
    tr_v3 = PairConcatView(
        SplitMmapConcat([store / t / 'f5_hawkes_28d_e0.npy' for t in tr_tags]),
        SplitMmapConcat([store / t / 'svd64_16d.npy' for t in tr_tags]),
    )
    tr_ctx = SplitMmapConcat(tr_ctx_paths)
    tr_fut = SplitMmapConcat(tr_fut_paths)

    model = OmniRankerV5(
        d=args.d,
        heads=args.heads,
        n_hist_layers=args.n_hist,
        n_cand_layers=args.n_cand,
        dropout=args.dropout,
        v3_dim=N_V3_FEATURES,
        diff_head=True,
    ).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=args.wd)
    n_params = sum(p.numel() for p in model.parameters())

    train_feeds = np.flatnonzero(~hold_tr)
    eff_bs = args.batch_feeds * args.grad_accum
    total_steps = args.max_steps if args.max_steps > 0 else (len(train_feeds) // eff_bs) * args.epochs
    warmup = min(1000, max(50, total_steps // 20))
    best_p, ckpt_p, metrics_p = (
        out_dir / f'best_{args.tag}.pt',
        out_dir / f'ckpt_{args.tag}.pt',
        out_dir / f'metrics_{args.tag}.jsonl',
    )
    step, best_j, best_step = 0, -1.0, 0
    if ckpt_p.exists():
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        model.load_state_dict(ck['model'])
        ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt'])
        step = int(ck.get('step', 0))
        best_j = float(ck.get('best_j', -1.0))
        best_step = int(ck.get('best_step', 0))
        print(
            f'[v5_omni] Resumed {args.tag} from step={step}/{total_steps} (best_j={best_j:.6f} @ {best_step})',
            flush=True,
        )
    gen = torch.Generator(device=device).manual_seed(args.seed + 1000 + step)
    steps_per_ep = max(1, len(train_feeds) // eff_bs)

    print(
        f'[v5_omni] Starting {args.tag} (d={args.d} params={n_params / 1e6:.2f}M total_steps={total_steps} eff_bs={eff_bs})',
        flush=True,
    )
    for ep in range(args.epochs):
        ep_start_step = ep * steps_per_ep
        if ep_start_step + steps_per_ep <= step:
            continue
        ep_rng = np.random.default_rng([args.seed, ep, 77])
        tr_pop = pop_tbl.lookup(tr.item, tr.day_np, tr.c_off_np, sample_lag_rng=ep_rng)
        perm = ep_rng.permutation(train_feeds)
        opt.zero_grad(set_to_none=True)
        acc = 0
        for bi in range(0, len(perm) - args.batch_feeds + 1, args.batch_feeds):
            if step >= total_steps:
                break
            fi = perm[bi : bi + args.batch_feeds]
            lr_now, aux_scale = wsd_lr_and_aux(step, total_steps, args.lr, warmup=warmup)
            for pg in opt.param_groups:
                pg['lr'] = lr_now

            b = gather_omni_batch(
                tr,
                tables,
                fi,
                pop_arr=tr_pop,
                x2_arr=tr_x2,
                cf_arr=tr_cf,
                moda_arr=tr_moda,
                v3_arr=tr_v3,
                ctx_arr=tr_ctx,
                fut_arr=tr_fut,
                order_w=tr_ow,
                device=device,
            )

            B = b['cm'].shape[0]
            if args.fut_drop > 0:
                df = torch.rand(B, 1, 1, device=device, generator=gen) < args.fut_drop
                b['x2'] = b['x2'].masked_fill(df, 0.0)
                b['moda'] = b['moda'].masked_fill(df, 0.0)
                b['omni_fut'] = b['omni_fut'].masked_fill(df, 0.0)
                b['v3'][:, :, :28] = b['v3'][:, :, :28].masked_fill(df, 0.0)
            if args.pop_drop > 0:
                dp = torch.rand(B, 1, 1, device=device, generator=gen) < args.pop_drop
                b['pop'] = b['pop'].masked_fill(dp, 0.0)
                b['is_cold'] = torch.where(dp.squeeze(-1), torch.ones_like(b['is_cold']), b['is_cold'])
            if args.cf_drop > 0:
                dc = torch.rand(B, 1, 1, device=device, generator=gen) < args.cf_drop
                b['cf'] = b['cf'].masked_fill(dc, 0.0)

            model.train()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                score, order, u_tok = model(b, return_aux=True)
                exam_b = model.exposure_truncation_bias(b) * b['order_w'].clamp(0, 1)[:, None]
                score_clk = score + exam_b
                loss = (
                    click_vs_negatives_loss(score_clk, b['tgt'], b['cm'])
                    + 0.60 * within_category_loss(score_clk, b['c_cat'], b['tgt'], b['cm'])
                    + 0.50 * exact_lambdarank_loss(score_clk, b['tgt'], b['cm'])
                    + 0.005 * exam_b.pow(2).mean()
                    + (aux_scale * 4.0)
                    * order_prefix_loss(order, b['pos'], b['cm'], tau=10.0, order_weight=b['order_w'])
                    + (aux_scale * 4.0)
                    * order_cat_loss(order, b['pos'], b['c_cat'], b['cm'], tau=3.0, order_weight=b['order_w'])
                    + (aux_scale * 1.0) * model.diff_aux_loss(b, u_tok, gen=gen)
                ) / float(args.grad_accum)

            if torch.isfinite(loss):
                loss.backward()
            acc += 1
            if acc == args.grad_accum:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                acc = 0
                with torch.no_grad():
                    dec = min(args.ema, (1.0 + step) / (10.0 + step))
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.mul_(dec).add_(pm, alpha=1.0 - dec)
                step += 1
                if step % 500 == 0 or step == total_steps:
                    print(
                        f'[v5:{args.tag}] step {step}/{total_steps} (ep {ep + 1}) loss={float(loss.item()) * args.grad_accum:.4f} lr={lr_now:.2e} elapsed={time.time() - t0:.0f}s',
                        flush=True,
                    )
                if step % args.val_every == 0 or step == total_steps:
                    p4 = predict_omni_fp32(
                        ema,
                        va,
                        tables,
                        device=device,
                        pop_arr=va_pop_k4,
                        x2_arr=va_x2_k4,
                        cf_arr=va_cf,
                        moda_arr=va_moda,
                        v3_arr=va_v3_k4,
                        ctx_arr=va_ctx,
                        fut_arr=va_fut,
                    )
                    p7 = predict_omni_fp32(
                        ema,
                        va,
                        tables,
                        device=device,
                        pop_arr=va_pop_k7,
                        x2_arr=va_x2_k7,
                        cf_arr=va_cf,
                        moda_arr=va_moda,
                        v3_arr=va_v3_k7,
                        ctx_arr=va_ctx,
                        fut_arr=va_fut,
                    )
                    po = predict_omni_fp32(
                        ema,
                        va,
                        tables,
                        device=device,
                        pop_arr=va_pop_k7,
                        x2_arr=va_x2_k7,
                        cf_arr=va_cf,
                        moda_arr=va_moda,
                        v3_arr=va_v3_k7,
                        ctx_arr=va_ctx,
                        fut_arr=va_fut,
                        x2_off_mode='full',
                    )
                    m4, m7, mo = _eval_scored(va, p4), _eval_scored(va, p7), _eval_scored(va, po)
                    j = 0.25 * m4 + 0.55 * m7 + 0.20 * mo
                    if j > best_j + 1e-6:
                        best_j, best_step = j, step
                        torch.save(ema.state_dict(), best_p.with_suffix('.tmp'))
                        best_p.with_suffix('.tmp').replace(best_p)
                    rec = {
                        'step': step,
                        'ep': ep + 1,
                        'val_k4_pub': round(m4, 6),
                        'val_k7_priv': round(m7, 6),
                        'val_k7_x2off': round(mo, 6),
                        'J': round(j, 6),
                        'best_step': best_step,
                        'elapsed_sec': round(time.time() - t0, 1),
                    }
                    with metrics_p.open('a') as mf:
                        mf.write(json.dumps(rec) + '\n')
                    print(
                        f'[v5-val:{args.tag}] step={step} k4={m4:.6f} k7={m7:.6f} x2off={mo:.6f} J={j:.6f} (best={best_step})',
                        flush=True,
                    )
                    torch.save(
                        {
                            'model': model.state_dict(),
                            'ema': ema.state_dict(),
                            'opt': opt.state_dict(),
                            'step': step,
                            'best_j': best_j,
                            'best_step': best_step,
                        },
                        ckpt_p.with_suffix('.tmp'),
                    )
                    ckpt_p.with_suffix('.tmp').replace(ckpt_p)
                    if args.gdrive_dir:
                        try:
                            subprocess.run(
                                ['rclone', 'copy', str(out_dir), args.gdrive_dir, '--transfers', '4', '--quiet'],
                                timeout=180,
                                check=False,
                            )
                        except Exception as exc:
                            print(f'[v5-sync:{args.tag}] warn: {exc}', flush=True)

    if best_p.exists():
        ema.load_state_dict(torch.load(best_p, map_location=device, weights_only=True))
    metrics = {}
    for rn, sp_r, pr, xr, cfr, mr, v3r, cxr, ftr, xoff in (
        ('val', va, va_pop_f, va_x2_f, va_cf, va_moda, va_v3_f, va_ctx, va_fut, None),
        ('val_k4', va, va_pop_k4, va_x2_k4, va_cf, va_moda, va_v3_k4, va_ctx, va_fut, None),
        ('val_k7', va, va_pop_k7, va_x2_k7, va_cf, va_moda, va_v3_k7, va_ctx, va_fut, None),
        ('val_k7_x2off', va, va_pop_k7, va_x2_k7, va_cf, va_moda, va_v3_k7, va_ctx, va_fut, 'full'),
        ('test', te, te_pop, te_x2, te_cf, te_moda, te_v3, te_ctx, te_fut, None),
        ('test_x2off', te, te_pop, te_x2, te_cf, te_moda, te_v3, te_ctx, te_fut, 'full'),
    ):
        df = predict_omni_fp32(
            ema,
            sp_r,
            tables,
            device=device,
            pop_arr=pr,
            x2_arr=xr,
            cf_arr=cfr,
            moda_arr=mr,
            v3_arr=v3r,
            ctx_arr=cxr,
            fut_arr=ftr,
            x2_off_mode=xoff,
        )
        df.write_parquet(out_dir / f'{args.tag}_{rn}.parquet')
        if rn.startswith('val'):
            metrics[rn] = round(_eval_scored(va, df), 6)
    (out_dir / f'result_{args.tag}.json').write_text(
        json.dumps(
            {'tag': args.tag, 'best_step': best_step, 'metrics': metrics, 'elapsed_sec': round(time.time() - t0, 1)},
            indent=2,
        )
    )
    if args.gdrive_dir:
        subprocess.run(['rclone', 'copy', str(out_dir), args.gdrive_dir, '--transfers', '4'], check=False)

    if args.val_cooldown_steps > 0:
        print(
            f'\n[v5_omni] Starting frozen train+val freshness cooldown ({args.val_cooldown_steps} steps, lr={args.val_cooldown_lr:.1e})...',
            flush=True,
        )
        tv_model = copy.deepcopy(ema).train()
        for p in tv_model.parameters():
            p.requires_grad_(True)
        tv_ema = copy.deepcopy(ema).eval()
        for p in tv_ema.parameters():
            p.requires_grad_(False)
        tv_opt = torch.optim.AdamW(
            tv_model.parameters(), lr=args.val_cooldown_lr, betas=(0.9, 0.98), weight_decay=args.wd
        )
        va_has_clk = np.flatnonzero(
            np.add.reduceat((va.c_tgt.cpu().numpy() > 0.5).astype(np.int32), va.c_off_np[:-1]) > 0
        )
        tv_rng = np.random.default_rng(args.seed + 9999)
        tr_pop_tv = pop_tbl.lookup(tr.item, tr.day_np, tr.c_off_np, sample_lag_rng=tv_rng)
        va_ow_zero = np.zeros(va.nf, dtype=np.float32)

        for tv_s in range(1, args.val_cooldown_steps + 1):
            frac = float(tv_s) / float(args.val_cooldown_steps)
            lr_tv = args.val_cooldown_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for pg in tv_opt.param_groups:
                pg['lr'] = lr_tv
            tv_opt.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                use_val = tv_rng.random() < 0.15
                if use_val:
                    fi = tv_rng.choice(va_has_clk, size=args.batch_feeds, replace=False)
                    b = gather_omni_batch(
                        va,
                        tables,
                        fi,
                        pop_arr=va_pop_f,
                        x2_arr=va_x2_f,
                        cf_arr=va_cf,
                        moda_arr=va_moda,
                        v3_arr=va_v3_f,
                        ctx_arr=va_ctx,
                        fut_arr=va_fut,
                        order_w=va_ow_zero,
                        device=device,
                    )
                else:
                    fi = tv_rng.choice(train_feeds, size=args.batch_feeds, replace=False)
                    b = gather_omni_batch(
                        tr,
                        tables,
                        fi,
                        pop_arr=tr_pop_tv,
                        x2_arr=tr_x2,
                        cf_arr=tr_cf,
                        moda_arr=tr_moda,
                        v3_arr=tr_v3,
                        ctx_arr=tr_ctx,
                        fut_arr=tr_fut,
                        order_w=tr_ow,
                        device=device,
                    )
                B = b['cm'].shape[0]
                if args.fut_drop > 0:
                    df = torch.rand(B, 1, 1, device=device, generator=gen) < args.fut_drop
                    b['x2'] = b['x2'].masked_fill(df, 0.0)
                    b['moda'] = b['moda'].masked_fill(df, 0.0)
                    b['omni_fut'] = b['omni_fut'].masked_fill(df, 0.0)
                    b['v3'][:, :, :28] = b['v3'][:, :, :28].masked_fill(df, 0.0)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    score, _, _ = tv_model(b, return_aux=True)
                    exam_b = tv_model.exposure_truncation_bias(b) * b['order_w'].clamp(0, 1)[:, None]
                    sc_clk = score + exam_b
                    loss = (
                        click_vs_negatives_loss(sc_clk, b['tgt'], b['cm'])
                        + 0.60 * within_category_loss(sc_clk, b['c_cat'], b['tgt'], b['cm'])
                        + 0.50 * exact_lambdarank_loss(sc_clk, b['tgt'], b['cm'])
                        + 0.005 * exam_b.pow(2).mean()
                    ) / float(args.grad_accum)
                if torch.isfinite(loss):
                    loss.backward()
            torch.nn.utils.clip_grad_norm_(tv_model.parameters(), 2.0)
            tv_opt.step()
            with torch.no_grad():
                dec = min(0.999, (1.0 + tv_s) / (10.0 + tv_s))
                for pe, pm in zip(tv_ema.parameters(), tv_model.parameters()):
                    pe.mul_(dec).add_(pm, alpha=1.0 - dec)
            if tv_s % 500 == 0 or tv_s == args.val_cooldown_steps:
                print(
                    f'[v5-tv:{args.tag}] step {tv_s}/{args.val_cooldown_steps} lr={lr_tv:.2e} elapsed={time.time() - t0:.0f}s',
                    flush=True,
                )

        tv_best_p = out_dir / f'best_{args.tag}_tv.pt'
        torch.save(tv_ema.state_dict(), tv_best_p.with_suffix('.tmp'))
        tv_best_p.with_suffix('.tmp').replace(tv_best_p)
        for rn, xoff in (('tv_test', None), ('tv_test_x2off', 'full')):
            df = predict_omni_fp32(
                tv_ema,
                te,
                tables,
                device=device,
                pop_arr=te_pop,
                x2_arr=te_x2,
                cf_arr=te_cf,
                moda_arr=te_moda,
                v3_arr=te_v3,
                ctx_arr=te_ctx,
                fut_arr=te_fut,
                x2_off_mode=xoff,
            )
            df.write_parquet(out_dir / f'{args.tag}_{rn}.parquet')
        if args.gdrive_dir:
            subprocess.run(['rclone', 'copy', str(out_dir), args.gdrive_dir, '--transfers', '4'], check=False)
        print(f'[v5_omni] Frozen train+val cooldown DONE & synced!', flush=True)

    print(f'[v5_omni] ALL DONE! metrics={metrics}', flush=True)


if __name__ == '__main__':
    main()
