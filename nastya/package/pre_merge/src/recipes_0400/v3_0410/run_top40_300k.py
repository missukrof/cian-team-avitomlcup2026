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
import torch.nn.functional as F

from ln import data as LN_D
from recipes_0400.common.constants import CUT_DAYS, scored_feed_mask
from recipes_0400.common.metrics import break_ties_fp32, ndcg_pessimistic_per_feed, zfeed
from recipes_0400.r1_unified_fusion.losses_fusion import click_vs_negatives_loss, ndcg_lambda_loss
from recipes_0400.r1_unified_fusion.train_r1 import _user_oof_mask
from recipes_0400.v2_0406.module_c_top40_reranker import (
    Top40PairwiseRerankerV2,
    build_top40_edge_tensor,
    splice_top40_above_tail,
)
from recipes_0400.v2_0406.train_v2 import SplitMmapConcat


def _align_parquets(fids: np.ndarray, M: np.ndarray, items: np.ndarray, paths: list[Path]) -> np.ndarray:
    dfs = [pl.read_parquet(p, columns=['feed_id', 'item_id', 'score']) for p in paths if p.exists()]
    assert dfs, f'No parquet found in {paths}'
    src = pl.concat(dfs, how='vertical').unique(subset=['feed_id', 'item_id'], keep='last')
    fids_row = np.repeat(fids.astype(np.int64), M.astype(np.int64))
    key = pl.DataFrame({'feed_id': fids_row, 'item_id': items.astype(np.int64)}).with_row_index('_r')
    j = key.join(src, on=['feed_id', 'item_id'], how='left').sort('_r')
    sc = j['score'].fill_null(0.0).to_numpy().astype(np.float64)
    code = np.repeat(np.arange(len(fids), dtype=np.int64), M.astype(np.int64))
    return zfeed(code, sc).astype(np.float32)


def build_top40_batch(
    sp: LN_D.Split,
    tables: LN_D.Tables,
    fi: np.ndarray,
    s1_arr: np.ndarray,
    moda_arr,
    hawkes_arr,
    svd_arr,
    *,
    K: int = 40,
    device: torch.device,
    x2_off: bool = False,
) -> tuple[dict, list[np.ndarray]]:
    """Gather Top-K candidates per feed (by s1_arr) and build node + antisymmetric edge tensors."""
    B = len(fi)
    top_locs: list[np.ndarray] = []
    c_idx = np.zeros((B, K), dtype=np.int64)
    valid = np.zeros((B, K), dtype=bool)
    base_sc = np.zeros((B, K), dtype=np.float32)

    for bi, fidx in enumerate(fi):
        a, b = int(sp.c_off_np[fidx]), int(sp.c_off_np[fidx + 1])
        L = b - a
        kk = min(K, L)
        sc_f = s1_arr[a:b]
        order = np.argsort(-sc_f, kind='mergesort')[:kk]
        top_locs.append(order)
        c_idx[bi, :kk] = a + order
        valid[bi, :kk] = True
        base_sc[bi, :kk] = sc_f[order]

    ci_t = torch.from_numpy(c_idx).to(sp.device)
    eidx = sp.c_eidx[ci_t]
    c_emb, _ = tables.unit(eidx)
    c_emb = c_emb.to(device)
    c_cat = sp.c_cat[ci_t].to(device)
    c_f = sp.c_f[ci_t].to(device).float()
    c_tgt = sp.c_tgt[ci_t].to(device).float() if sp.c_tgt is not None else torch.zeros((B, K), device=device)

    valid_t = torch.from_numpy(valid).to(device)
    base_t = torch.from_numpy(base_sc).to(device)

    def _gather_np(arr, zero_slice=None):
        v = np.asarray(arr[c_idx], dtype=np.float32)
        v[~valid] = 0.0
        if zero_slice is not None:
            v[..., zero_slice] = 0.0
        np.nan_to_num(v, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return torch.from_numpy(v).to(device)

    moda_t = _gather_np(moda_arr, slice(10, 22) if x2_off else None)
    hw_t = _gather_np(hawkes_arr, slice(8, 28) if x2_off else None)
    svd_t = _gather_np(svd_arr)

    same_cat = c_cat.unsqueeze(2) == c_cat.unsqueeze(1)
    df4_abs = (c_f[..., 3].unsqueeze(2) - c_f[..., 3].unsqueeze(1)).abs()
    same_dup = same_cat & (df4_abs <= 0.003)
    upper_mask = torch.triu(torch.ones((K, K), device=device, dtype=torch.bool), diagonal=1).T
    has_higher_dup = (same_dup & upper_mask.unsqueeze(0) & valid_t.unsqueeze(1)).any(dim=-1).float().unsqueeze(-1)
    rank_pos = torch.arange(K, device=device, dtype=torch.float32).view(1, K, 1) / float(K)
    gap_top1 = (base_t - base_t[:, :1]).clamp(-10.0, 0.0).unsqueeze(-1)

    s1_t = base_t.unsqueeze(-1)
    edge = build_top40_edge_tensor(c_emb, c_cat, c_f, s1_t, moda_t, valid_t)

    edge = torch.cat([edge, same_dup.float().unsqueeze(-1)], dim=-1)

    node = torch.cat(
        [
            s1_t,
            gap_top1,
            rank_pos,
            has_higher_dup,
            c_f,
            moda_t,
            hw_t,
            svd_t,
        ],
        dim=-1,
    )

    return {
        'node': node,
        'edge': edge,
        'base': base_t,
        'valid': valid_t,
        'tgt': c_tgt,
    }, top_locs


@torch.no_grad()
def predict_top40_split(
    model: Top40PairwiseRerankerV2,
    sp: LN_D.Split,
    tables: LN_D.Tables,
    s1_arr: np.ndarray,
    moda_arr,
    hawkes_arr,
    svd_arr,
    *,
    K: int = 40,
    batch_feeds: int = 128,
    device: torch.device,
    x2_off: bool = False,
) -> np.ndarray:
    model.eval()
    all_locs: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    for a in range(0, sp.nf, batch_feeds):
        fi = np.arange(a, min(sp.nf, a + batch_feeds), dtype=np.int64)
        b, locs = build_top40_batch(
            sp, tables, fi, s1_arr, moda_arr, hawkes_arr, svd_arr, K=K, device=device, x2_off=x2_off
        )
        out = model(b['node'], b['edge'], b['base'], b['valid']).float().cpu().numpy()
        for bi, loc in enumerate(locs):
            all_locs.append(loc)
            all_scores.append(out[bi, : len(loc)].astype(np.float64))
    return splice_top40_above_tail(sp.c_off_np, s1_arr.astype(np.float64), all_locs, all_scores, margin=0.01)


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--store', required=True)
    ap.add_argument('--oof-spec', required=True, help='oof0,oof1|val|val_k4|val_k7|val_k7_x2off|test|test_x2off')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tag', default='top40_300k_s88')
    ap.add_argument('--k', type=int, default=40)
    ap.add_argument('--d', type=int, default=128)
    ap.add_argument('--layers', type=int, default=3)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--batch-feeds', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3.0e-4)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=88)
    ap.add_argument('--gdrive-dir', default='')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return ap.parse_args(argv)


def run_top40_300k(argv=None) -> dict:
    args = parse_args(argv)
    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    data_dir = Path(args.data)
    store = Path(args.store)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_tags = LN_D.train_tags()

    parts = args.oof_spec.split('|')
    assert len(parts) == 7, "oof-spec must have 7 '|'-separated fields"
    tr_oofs = [Path(p) for p in parts[0].split(',') if p]
    p_val, p_vk4, p_vk7, p_voff, p_te, p_toff = [Path(p) for p in parts[1:]]

    data_dev = (
        device
        if (device.type == 'cuda' and torch.cuda.get_device_properties(device).total_memory >= 70 * (1024**3))
        else torch.device('cpu')
    )
    tables = LN_D.Tables(data_dir, ['train', 'val', 'test'], device=data_dev)
    tr = LN_D.Split(store, tr_tags, tables.off['train'], data_dev, with_items=True, with_hitem=False)
    va = LN_D.Split(store, ['val'], tables.off['val'], data_dev, with_items=True, with_hitem=False)
    te = LN_D.Split(store, ['test'], tables.off['test'], data_dev, with_items=True, with_hitem=False)

    tr_dom = np.concatenate([np.load(store / t / 'dom_e11.npy') for t in tr_tags]).astype(np.float32)
    hold_tr = np.concatenate([np.load(store / t / 'hold_e11.npy') for t in tr_tags]).astype(np.bool_)
    tr_tgt_np = tr.c_tgt.cpu().numpy()
    has_clk = np.add.reduceat((tr_tgt_np > 0.5).astype(np.int32), tr.c_off_np[:-1]) > 0
    train_feeds = np.flatnonzero((tr_dom > 0.5) & (~hold_tr) & has_clk)
    print(f'[top40_300k] Randomized train feeds: {len(train_feeds)}', flush=True)

    tr_s1 = _align_parquets(tr.feed_id, tr.M_np, tr.item, tr_oofs)
    va_s1_f = _align_parquets(va.feed_id, va.M_np, va.item, [p_val])
    va_s1_k4 = _align_parquets(va.feed_id, va.M_np, va.item, [p_vk4])
    va_s1_k7 = _align_parquets(va.feed_id, va.M_np, va.item, [p_vk7])
    va_s1_off = _align_parquets(va.feed_id, va.M_np, va.item, [p_voff])
    te_s1 = _align_parquets(te.feed_id, te.M_np, te.item, [p_te])
    te_s1_off = _align_parquets(te.feed_id, te.M_np, te.item, [p_toff])

    tr_moda = SplitMmapConcat([store / t / 'modA_v2_e0.npy' for t in tr_tags])
    tr_hw = SplitMmapConcat([store / t / 'f5_hawkes_28d_e0.npy' for t in tr_tags])
    tr_svd = SplitMmapConcat([store / t / 'svd64_16d.npy' for t in tr_tags])

    va_moda = np.asarray(np.load(store / 'val/modA_v2.npy'), dtype=np.float16)
    va_hw_f = np.asarray(np.load(store / 'val/f5_hawkes_28d.npy'), dtype=np.float16)
    va_hw_k4 = np.asarray(np.load(store / 'val/f5_hawkes_28d_k4.npy'), dtype=np.float16)
    va_hw_k7 = np.asarray(np.load(store / 'val/f5_hawkes_28d_k7.npy'), dtype=np.float16)
    va_svd_f = np.asarray(np.load(store / 'val/svd64_16d.npy'), dtype=np.float16)
    va_svd_k4 = np.asarray(np.load(store / 'val/svd64_16d_k4.npy'), dtype=np.float16)
    va_svd_k7 = np.asarray(np.load(store / 'val/svd64_16d_k7.npy'), dtype=np.float16)

    te_moda = np.asarray(np.load(store / 'test/modA_v2.npy'), dtype=np.float16)
    te_hw = np.asarray(np.load(store / 'test/f5_hawkes_28d.npy'), dtype=np.float16)
    te_svd = np.asarray(np.load(store / 'test/svd64_16d.npy'), dtype=np.float16)

    b0, _ = build_top40_batch(
        va, tables, np.array([0, 1]), va_s1_k4, va_moda, va_hw_k4, va_svd_k4, K=args.k, device=device
    )
    node_dim, edge_dim = b0['node'].shape[-1], b0['edge'].shape[-1]
    model = Top40PairwiseRerankerV2(
        node_dim=node_dim, edge_dim=edge_dim, d=args.d, n_heads=args.heads, n_layers=args.layers
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    va_sc = scored_feed_mask(va.feed_id, va.user_id, va.ts)
    va_code = np.repeat(np.arange(va.nf, dtype=np.int64), va.M_np)
    va_tgt_np = va.c_tgt.cpu().numpy().astype(np.float64)

    def _eval_j(m):
        p4 = predict_top40_split(m, va, tables, va_s1_k4, va_moda, va_hw_k4, va_svd_k4, K=args.k, device=device)
        p7 = predict_top40_split(m, va, tables, va_s1_k7, va_moda, va_hw_k7, va_svd_k7, K=args.k, device=device)
        poff = predict_top40_split(
            m, va, tables, va_s1_off, va_moda, va_hw_k7, va_svd_k7, K=args.k, device=device, x2_off=True
        )
        m4 = float(ndcg_pessimistic_per_feed(va_code, va_tgt_np, p4)[va_sc].mean())
        m7 = float(ndcg_pessimistic_per_feed(va_code, va_tgt_np, p7)[va_sc].mean())
        moff = float(ndcg_pessimistic_per_feed(va_code, va_tgt_np, poff)[va_sc].mean())
        return m4, m7, moff, 0.25 * m4 + 0.55 * m7 + 0.20 * moff

    b4, b7, boff, best_j = _eval_j(ema_model)
    best_p = out_dir / f'best_{args.tag}.pt'
    torch.save(ema_model.state_dict(), best_p)
    best_step = 0
    print(f'[top40_300k] BASE k4={b4:.6f} k7={b7:.6f} x2off={boff:.6f} J={best_j:.6f}', flush=True)

    rng = np.random.default_rng(args.seed)
    steps_per_ep = max(1, len(train_feeds) // args.batch_feeds)
    total_steps = steps_per_ep * args.epochs
    warmup = max(50, total_steps // 15)
    step = 0
    for ep in range(args.epochs):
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
            xoff = rng.random() < 0.35
            b, _ = build_top40_batch(
                tr, tables, fi, tr_s1, tr_moda, tr_hw, tr_svd, K=args.k, device=device, x2_off=xoff
            )
            model.train()
            opt.zero_grad(set_to_none=True)
            sc = model(b['node'], b['edge'], b['base'], b['valid'])
            loss = click_vs_negatives_loss(sc, b['tgt'], b['valid']) + 0.50 * ndcg_lambda_loss(sc, b['tgt'], b['valid'])
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                with torch.no_grad():
                    dec = min(0.997, (1.0 + step) / (10.0 + step))
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.mul_(dec).add_(pm, alpha=1.0 - dec)
            step += 1
            if step % 1500 == 0 or step == total_steps:
                m4, m7, moff, j = _eval_j(ema_model)
                if j > best_j + 1e-6:
                    best_j = j
                    best_step = step
                    torch.save(ema_model.state_dict(), best_p)
                print(
                    f'[top40_300k] step={step}/{total_steps} k4={m4:.6f} k7={m7:.6f} x2off={moff:.6f} J={j:.6f} (best={best_step})',
                    flush=True,
                )

    ema_model.load_state_dict(torch.load(best_p, map_location=device, weights_only=True))
    va_fids = np.repeat(va.feed_id, va.M_np)
    te_fids = np.repeat(te.feed_id, te.M_np)
    metrics = {}
    for rname, sp_r, s1_r, moda_r, hw_r, svd_r, xoff in (
        ('val', va, va_s1_f, va_moda, va_hw_f, va_svd_f, False),
        ('val_k4', va, va_s1_k4, va_moda, va_hw_k4, va_svd_k4, False),
        ('val_k7', va, va_s1_k7, va_moda, va_hw_k7, va_svd_k7, False),
        ('val_k7_x2off', va, va_s1_off, va_moda, va_hw_k7, va_svd_k7, True),
        ('test', te, te_s1, te_moda, te_hw, te_svd, False),
        ('test_x2off', te, te_s1_off, te_moda, te_hw, te_svd, True),
    ):
        pr = predict_top40_split(
            ema_model, sp_r, tables, s1_r, moda_r, hw_r, svd_r, K=args.k, device=device, x2_off=xoff
        )
        fids_r = va_fids if rname.startswith('val') else te_fids
        clean = break_ties_fp32(fids_r, sp_r.item, pr)
        pl.DataFrame({'feed_id': fids_r, 'item_id': sp_r.item, 'score': clean}).write_parquet(
            out_dir / f'{args.tag}_{rname}.parquet'
        )
        if rname.startswith('val'):
            metrics[rname] = round(float(ndcg_pessimistic_per_feed(va_code, va_tgt_np, clean)[va_sc].mean()), 6)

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
    run_top40_300k()
