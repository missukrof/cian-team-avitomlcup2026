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
from recipes_0400.common.metrics import break_ties_fp32, ndcg_pessimistic_per_feed
from recipes_0400.r1_unified_fusion.agepop_12d import CausalAgePopTable
from recipes_0400.r1_unified_fusion.causal_cfcand import build_causal_cf_for_store
from recipes_0400.r1_unified_fusion.hist_restore import apply_hist_restore, build_hist_restore_maps
from recipes_0400.r1_unified_fusion.losses_fusion import (
    apply_private_block_dropout,
    click_vs_negatives_loss,
    ndcg_lambda_loss,
    order_cat_loss,
    order_prefix_loss,
    within_category_loss,
)
from recipes_0400.r1_unified_fusion.train_r1 import _load_extra_concat, _user_oof_mask
from recipes_0400.r1_unified_fusion.x2_hist_ext import N_OBS_COLS, build_x2_extended_for_store
from recipes_0400.v2_0406.module_a_features import MODA_FUT_SLICE, build_module_a_for_store
from recipes_0400.v2_0406.module_b_hstu_rankformer import build_v2_model


V3_HAWKES_DIM = 28
V3_SVD_DIM = 16
N_V3_FEATURES = V3_HAWKES_DIM + V3_SVD_DIM
V3_HAWKES_FUT_SLICE = slice(8, 28)
V3_SVD_SLICE = slice(28, 44)


class SplitMmapConcat:
    """Zero-copy read-only mmap view over per-split .npy arrays (prevents RAM bloat & swap thrashing)."""

    def __init__(self, paths: list[Path]):
        self.arrs = [np.load(p, mmap_mode='r') for p in paths]
        self.lens = np.array([a.shape[0] for a in self.arrs], dtype=np.int64)
        self.offs = np.concatenate([[0], np.cumsum(self.lens)])
        self.shape = (int(self.offs[-1]), int(self.arrs[0].shape[1]))
        self.dtype = self.arrs[0].dtype

    def __getitem__(self, idx: np.ndarray) -> np.ndarray:
        idx_arr = np.asarray(idx, dtype=np.int64)
        flat = idx_arr.reshape(-1)
        out = np.empty((flat.shape[0], self.shape[1]), dtype=np.float32)
        sid = np.searchsorted(self.offs[1:], flat, side='right')
        sid = np.clip(sid, 0, len(self.arrs) - 1)
        for s in np.unique(sid):
            m = sid == s
            loc = np.clip(flat[m] - self.offs[s], 0, self.lens[s] - 1)
            out[m] = self.arrs[s][loc]
        return out.reshape(*idx_arr.shape, self.shape[1])


class PairConcatView:
    """Lazily concatenates two row-aligned feature arrays along the last dimension during batch gather."""

    def __init__(self, a, b):
        assert a.shape[0] == b.shape[0], f'Row mismatch: {a.shape} vs {b.shape}'
        self.a = a
        self.b = b
        self.shape = (a.shape[0], a.shape[1] + b.shape[1])

    def __getitem__(self, idx: np.ndarray) -> np.ndarray:
        va = np.asarray(self.a[idx], dtype=np.float32)
        vb = np.asarray(self.b[idx], dtype=np.float32)
        return np.concatenate([va, vb], axis=-1)


def _gather_batch_v2(
    sp: LN_D.Split,
    tables: LN_D.Tables,
    fi: np.ndarray,
    *,
    dom: np.ndarray,
    order_w: np.ndarray | None,
    pop_arr: np.ndarray | None,
    x2_arr: np.ndarray | None,
    cf_arr: np.ndarray | None,
    moda_arr: np.ndarray | None,
    v3_arr=None,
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

    def _gather_row(arr) -> torch.Tensor | None:
        if arr is None:
            return None
        v = np.asarray(arr[ci_np], dtype=np.float32)
        v[~cm_np] = 0.0
        v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
        return torch.from_numpy(v).to(device)

    x2_t = _gather_row(x2_arr)
    moda_t = _gather_row(moda_arr)
    v3_t = _gather_row(v3_arr)
    if x2_off_mode == 'evidence':
        if x2_t is not None:
            x2_t[..., N_OBS_COLS:] = 0.0
        if moda_t is not None:
            moda_t[..., MODA_FUT_SLICE] = 0.0
        if v3_t is not None:
            v3_t[..., V3_HAWKES_FUT_SLICE] = 0.0
    elif x2_off_mode == 'full':
        if x2_t is not None:
            x2_t.zero_()
        if moda_t is not None:
            moda_t[..., MODA_FUT_SLICE] = 0.0
        if v3_t is not None:
            v3_t[..., V3_HAWKES_FUT_SLICE] = 0.0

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
        'item': torch.from_numpy(sp.item[ci_np]).to(device) if order_w is not None else None,
        'is_user0': raw['anon'].to(device),
        'dom': torch.from_numpy(dom[fi].astype(np.float32)).to(device),
        'order_w': None if order_w is None else torch.from_numpy(order_w[fi].astype(np.float32)).to(device),
        'pop': _gather_row(pop_arr),
        'x2': x2_t,
        'cf': _gather_row(cf_arr),
        'moda': moda_t,
        'v3': v3_t,
    }


def apply_v2_moda_dropout(
    b: dict,
    moda_fut_drop: float,
    v3_svd_drop: float = 0.25,
    gen: torch.Generator | None = None,
) -> None:
    moda = b.get('moda')
    v3 = b.get('v3')
    if moda is not None and moda_fut_drop > 0.0:
        B = moda.shape[0]
        u = torch.rand(B, device=moda.device, generator=gen)
        drop_m = u < moda_fut_drop
        if drop_m.any():
            moda[drop_m, :, MODA_FUT_SLICE] = 0.0
            if v3 is not None and v3.shape[-1] >= V3_HAWKES_DIM:
                v3[drop_m, :, V3_HAWKES_FUT_SLICE] = 0.0
    elif v3 is not None and moda_fut_drop > 0.0 and v3.shape[-1] >= V3_HAWKES_DIM:
        B = v3.shape[0]
        drop_v = torch.rand(B, device=v3.device, generator=gen) < moda_fut_drop
        if drop_v.any():
            v3[drop_v, :, V3_HAWKES_FUT_SLICE] = 0.0
    if v3 is not None and v3_svd_drop > 0.0 and v3.shape[-1] >= N_V3_FEATURES:
        B = v3.shape[0]
        drop_s = torch.rand(B, device=v3.device, generator=gen) < v3_svd_drop
        if drop_s.any():
            v3[drop_s, :, V3_SVD_SLICE] = 0.0


def inject_berkson_deep_negatives(
    b: dict,
    inj_prob: float = 0.40,
    inj_k: int = 24,
    max_m_cap: int = 320,
    gen: torch.Generator | None = None,
) -> dict:
    if inj_prob <= 0.0 or inj_k <= 0:
        return b
    cm = b['cm']
    B, M = cm.shape
    if B < 2 or M >= max_m_cap:
        return b
    K = min(inj_k, max_m_cap - M)
    if K <= 0:
        return b

    dev = cm.device

    feed_sel = torch.rand(B, device=dev, generator=gen) < inj_prob
    if not feed_sel.any():
        return b

    offsets = torch.randint(1, B, (B, K), device=dev, generator=gen)
    donor_f = (torch.arange(B, device=dev).unsqueeze(1) + offsets) % B

    valid_neg = cm & (b['tgt'] < 0.5)
    slot_pref = torch.where(valid_neg, b['pos'].float().clamp_min(0.0) + 10.0, torch.full_like(b['tgt'], -1e4))

    slot_pref = slot_pref + 40.0 * torch.rand((B, M), device=dev, generator=gen)

    donor_cm = valid_neg[donor_f]
    donor_pref = slot_pref[donor_f] + 15.0 * torch.rand((B, K, M), device=dev, generator=gen)
    donor_pref = donor_pref.masked_fill(~donor_cm, -1e9)
    slot_idx = donor_pref.argmax(dim=-1)
    inj_valid = donor_cm.gather(2, slot_idx.unsqueeze(-1)).squeeze(-1) & feed_sel.unsqueeze(1)

    if b.get('item') is not None:
        picked_ids = b['item'][donor_f, slot_idx]
        duplicates = ((picked_ids[:, :, None] == b['item'][:, None, :]) & cm[:, None, :]).any(-1)
        earlier = torch.arange(K, device=dev)[:, None] > torch.arange(K, device=dev)[None, :]
        repeated = ((picked_ids[:, :, None] == picked_ids[:, None, :]) & earlier & inj_valid[:, None, :]).any(-1)
        inj_valid = inj_valid & ~duplicates & ~repeated

    def _cat_cand(t: torch.Tensor | None, fill_val: float | int = 0) -> torch.Tensor | None:
        if t is None:
            return None

        extra_shape = t.shape[2:]
        picked = t[donor_f, slot_idx]
        if fill_val != 0:
            picked = picked.masked_fill(~inj_valid.view(B, K, *([1] * len(extra_shape))), fill_val)
        else:
            picked = picked * inj_valid.view(B, K, *([1] * len(extra_shape))).to(picked.dtype)
        return torch.cat([t, picked], dim=1)

    b2 = dict(b)
    b2['cm'] = torch.cat([cm, inj_valid], dim=1)
    b2['c_has'] = _cat_cand(b['c_has']) & b2['cm']
    b2['c_emb'] = _cat_cand(b['c_emb'])
    b2['c_cat'] = _cat_cand(b['c_cat'])
    b2['f'] = _cat_cand(b['f'])
    b2['tgt'] = torch.cat([b['tgt'], torch.zeros((B, K), device=dev, dtype=b['tgt'].dtype)], dim=1)
    b2['pos'] = torch.cat([b['pos'], torch.full((B, K), -1, device=dev, dtype=b['pos'].dtype)], dim=1)
    for k in ('item', 'pop', 'x2', 'cf', 'moda', 'v3'):
        if b.get(k) is not None:
            b2[k] = _cat_cand(b[k])
    if b2.get('cf') is not None:
        b2['cf'][:, M:] = 0
    return b2


@torch.no_grad()
def predict_split_v2_fp32(
    model: torch.nn.Module,
    sp: LN_D.Split,
    tables: LN_D.Tables,
    *,
    dom_val: float,
    pop_arr: np.ndarray | None,
    x2_arr: np.ndarray | None,
    cf_arr: np.ndarray | None,
    moda_arr: np.ndarray | None,
    v3_arr=None,
    device: torch.device,
    batch_feeds: int = 128,
    x2_off_mode: str | None = None,
    feed_indices: np.ndarray | None = None,
) -> pl.DataFrame:
    model.eval()
    feeds = np.arange(sp.nf, dtype=np.int64) if feed_indices is None else np.asarray(feed_indices, dtype=np.int64)
    dom_arr = np.full(sp.nf, float(dom_val), dtype=np.float32)

    all_fids, all_iids, all_scores = [], [], []
    for a in range(0, len(feeds), batch_feeds):
        fi = feeds[a : a + batch_feeds]
        b = _gather_batch_v2(
            sp,
            tables,
            fi,
            dom=dom_arr,
            order_w=None,
            pop_arr=pop_arr,
            x2_arr=x2_arr,
            cf_arr=cf_arr,
            moda_arr=moda_arr,
            v3_arr=v3_arr,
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


def _eval_scored(sp: LN_D.Split, pred_df: pl.DataFrame) -> float:
    keep = scored_feed_mask(sp.feed_id, sp.user_id, sp.ts)
    code = np.repeat(np.arange(sp.nf, dtype=np.int64), sp.M_np)
    tgt = sp.c_tgt.cpu().numpy().astype(np.float64)
    return float(ndcg_pessimistic_per_feed(code, tgt, pred_df['score'].to_numpy())[keep].mean())


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--store', required=True)
    ap.add_argument('--dom-table', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--arch', choices=['hstu_rf', 'xdec_v2', 'joint_v2'], default='hstu_rf')
    ap.add_argument('--d', type=int, default=384)
    ap.add_argument('--seed', type=int, default=82)
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--batch-feeds', type=int, default=64)
    ap.add_argument('--lr', type=float, default=4.0e-4)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--ema', type=float, default=0.9996)
    ap.add_argument('--pop-drop', type=float, default=0.60)
    ap.add_argument('--x2-drop', type=float, default=0.35)
    ap.add_argument('--cf-drop', type=float, default=0.25)
    ap.add_argument('--h-emb-drop', type=float, default=0.15)
    ap.add_argument('--moda-fut-drop', type=float, default=0.40)
    ap.add_argument('--ssl-w', type=float, default=0.5)
    ap.add_argument('--ssl-vt', type=int, default=8)
    ap.add_argument('--aux-w', type=float, default=5.0)
    ap.add_argument('--aux-cat-w', type=float, default=5.0)
    ap.add_argument('--within-cat-w', type=float, default=0.60)
    ap.add_argument('--ndcg-w', type=float, default=0.35)
    ap.add_argument('--cool-dose', type=float, default=0.02)
    ap.add_argument(
        '--berkson-inj-prob',
        type=float,
        default=0.0,
        help='GPU Anti-Berkson deep-pool negative injection prob per feed',
    )
    ap.add_argument(
        '--berkson-inj-k', type=int, default=24, help='Number of deep-pool negatives injected per selected feed'
    )
    ap.add_argument(
        '--future-x2-vt-w',
        type=float,
        default=0.0,
        help='Unsupervised test-domain future-demand loss weight on val+test',
    )
    ap.add_argument(
        '--v3-features',
        action='store_true',
        help='Include v3 f5_hawkes_28d + svd64_16d (44D) in wide tower (auto-enables zero-swap mmap)',
    )
    ap.add_argument(
        '--pal-prod-gate',
        action='store_true',
        help='Scale examination by P(production order), independently of composition.',
    )
    ap.add_argument(
        '--pal-pos-bias',
        action='store_true',
        help='Enable train-only PAL Position-Bias Examination Tower (bypassed at val/test)',
    )
    ap.add_argument(
        '--mmap-train',
        action='store_true',
        help='Use zero-copy SplitMmapConcat for train feature stores (prevents swap thrashing)',
    )
    ap.add_argument('--draws', type=int, default=2, help='Number of X2/modA draws (set 1 to save ~37 GB disk)')
    ap.add_argument('--val-every', type=int, default=10000)
    ap.add_argument(
        '--early-stop-patience',
        type=int,
        default=4,
        help='Stop after N val checks without improving best_j (0=disable)',
    )
    ap.add_argument(
        '--collapse-drop',
        type=float,
        default=0.004,
        help='Immediately stop and export best_ckpt if J drops below best_j - collapse_drop (0=disable)',
    )
    ap.add_argument('--export-only', action='store_true', help='Skip training and export FP32 parquets from best_*.pt')
    ap.add_argument(
        '--gdrive-dir',
        default='',
        help='Optional rclone remote dir (e.g. gdrive:avito_s10_v2/run_tag/out) to sync checkpoints every val_every',
    )
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--oof-fold', type=int, default=-1)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return ap.parse_args(argv)


def ensure_fusion_features(store, tr_tags, args):

    restore_dir = store / 'hist_restore_r1'
    if not (restore_dir / 'restore_meta.json').exists():
        build_hist_restore_maps(store, tr_tags, restore_dir)
    if not (store / 'x2cand_x2ext.json').exists():
        build_x2_extended_for_store(
            store,
            tr_tags,
            Path(args.dom_table),
            out_name='x2ext',
            draws=args.draws,
            device=args.device,
        )
    if not (store / 'cfcand_cf18.json').exists():
        build_causal_cf_for_store(store, tr_tags, out_name='cf18', device=args.device)
    if not (store / 'modA_v2_meta.json').exists():
        build_module_a_for_store(store, draws=args.draws)

    return restore_dir


def train_v2(argv=None) -> dict:
    args = parse_args(argv)
    if args.pal_prod_gate and (not args.pal_pos_bias or args.arch == 'hstu_rf'):
        raise ValueError('--pal-prod-gate requires a Fusion model with --pal-pos-bias')
    if args.export_only and not (Path(args.out_dir) / f'best_{args.tag}.pt').is_file():
        raise FileNotFoundError(f'No best checkpoint to export for {args.tag}')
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

    restore_dir = ensure_fusion_features(store, tr_tags, args)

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

    pop_tbl = CausalAgePopTable(store, tr_tags)
    va_pop_f = pop_tbl.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['fresh'])
    va_pop_k4 = pop_tbl.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['k4'])
    va_pop_k7 = pop_tbl.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['k7'])
    te_pop = pop_tbl.lookup(te.item, te.day_np, te.c_off_np, max_cut_day=CUT_DAYS['fresh'])

    va_x2_f = np.asarray(np.load(store / 'val/xcand_x2ext.npy'), dtype=np.float16)
    va_x2_k4 = np.asarray(np.load(store / 'val/xcand_x2ext_k4.npy'), dtype=np.float16)
    va_x2_k7 = np.asarray(np.load(store / 'val/xcand_x2ext_k7.npy'), dtype=np.float16)
    te_x2 = np.asarray(np.load(store / 'test/xcand_x2ext.npy'), dtype=np.float16)

    use_mmap = bool(args.mmap_train or args.v3_features)

    va_cf_f = np.asarray(np.load(store / 'val/xcand_cf18.npy'), dtype=np.float16)
    va_cf_k4 = va_cf_f
    va_cf_k7 = va_cf_f
    te_cf = np.asarray(np.load(store / 'test/xcand_cf18.npy'), dtype=np.float16)
    tr_cf = (
        SplitMmapConcat([store / t / 'xcand_cf18.npy' for t in tr_tags])
        if use_mmap
        else _load_extra_concat(store, tr_tags, 'xcand_cf18.npy')
    )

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
        tr_v3 = PairConcatView(
            SplitMmapConcat([store / t / 'f5_hawkes_28d_e0.npy' for t in tr_tags]),
            SplitMmapConcat([store / t / 'svd64_16d.npy' for t in tr_tags]),
        )
    else:
        va_v3_f = va_v3_k4 = va_v3_k7 = te_v3 = tr_v3 = None

    v3_dim = N_V3_FEATURES if args.v3_features else 0
    model = build_v2_model(args.arch, d=args.d, v3_dim=v3_dim, pal_pos_bias=args.pal_pos_bias).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=args.wd)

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

    def _lr_scale(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    ckpt_p = out_dir / f'ckpt_{args.tag}.pt'
    best_p = out_dir / f'best_{args.tag}.pt'
    metrics_p = out_dir / f'metrics_{args.tag}.jsonl'

    start_step = 0
    best_j = -1.0
    best_step = 0
    no_improve = 0
    if ckpt_p.exists() and not args.export_only:
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        res_m = model.load_state_dict(ck['model'], strict=False)
        assert all('future_x2_head' in k for k in res_m.missing_keys) and not res_m.unexpected_keys, res_m
        ema_model.load_state_dict(ck['ema'], strict=False)
        try:
            opt.load_state_dict(ck['opt'])
        except ValueError:
            print('[v2] Optimizer param count changed (future_x2_head); continuing with fresh AdamW state', flush=True)
        start_step = int(ck['step'])
        best_j = float(ck.get('best_j', -1.0))
        best_step = int(ck.get('best_step', 0))
        no_improve = int(ck.get('no_improve', 0))
        print(
            f'[v2] Resumed {args.tag} from step {start_step}/{total_steps} (best_j={best_j:.6f}, no_improve={no_improve})',
            flush=True,
        )

    rng = np.random.default_rng(args.seed + start_step)
    gen = torch.Generator(device=device).manual_seed(args.seed + 1000 + start_step)

    cur_draw = -1
    tr_pop = None
    tr_x2 = None
    tr_moda = None

    step = start_step
    stop_early = False
    if start_step and 'rng' in ck:
        rng.bit_generator.state = ck['rng']
        gen.set_state(ck['generator'].cpu())
        torch.set_rng_state(ck['torch_rng'].cpu())
        if device.type == 'cuda':
            torch.cuda.set_rng_state(ck['cuda_rng'].cpu(), device)
        stop_early = ck['stop_early']
    if args.export_only:
        print(f'[v2] --export-only mode for {args.tag}: skipping training, exporting from {best_p}', flush=True)
    else:
        print(
            f'[v2] Starting {args.tag} (arch={args.arch} d={args.d} total_steps={total_steps} data_dev={data_dev} bf16={use_bf16} v3={args.v3_features} pal={args.pal_pos_bias} mmap={use_mmap} patience={args.early_stop_patience} collapse_drop={args.collapse_drop})',
            flush=True,
        )
    for ep in [] if args.export_only else range(args.epochs):
        if stop_early:
            break
        ep_start_step = ep * steps_per_ep
        if ep_start_step + steps_per_ep <= start_step:
            continue
        draw_id = ep % max(1, args.draws)
        tr_pop = None
        if draw_id != cur_draw:
            tr_x2 = None
            tr_moda = None
            gc.collect()
            if use_mmap:
                tr_x2 = SplitMmapConcat([store / t / f'xcand_x2ext_e{draw_id}.npy' for t in tr_tags])
                tr_moda = SplitMmapConcat([store / t / f'modA_v2_e{draw_id}.npy' for t in tr_tags])
            else:
                tr_x2 = _load_extra_concat(store, tr_tags, f'xcand_x2ext_e{draw_id}.npy')
                tr_moda = _load_extra_concat(store, tr_tags, f'modA_v2_e{draw_id}.npy')
            cur_draw = draw_id
        else:
            gc.collect()
        epoch_rng = np.random.default_rng([args.seed, ep, 41])
        tr_pop = pop_tbl.lookup(tr.item, tr.day_np, tr.c_off_np, sample_lag_rng=epoch_rng)
        perm = epoch_rng.permutation(train_feeds)
        for bi in range(0, len(perm) - args.batch_feeds + 1, args.batch_feeds):
            cur_global = ep_start_step + (bi // args.batch_feeds)
            if cur_global < start_step:
                continue
            if step >= total_steps:
                break

            fi = perm[bi : bi + args.batch_feeds]

            if args.cool_dose > 0 and len(rand_pool) >= args.batch_feeds and step >= int(0.85 * total_steps):
                if rng.random() < args.cool_dose:
                    fi = rng.choice(rand_pool, size=args.batch_feeds, replace=False)

            lr_now = args.lr * _lr_scale(step)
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
            b = inject_berkson_deep_negatives(
                b,
                inj_prob=args.berkson_inj_prob,
                inj_k=args.berkson_inj_k,
                gen=gen,
            )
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
                if args.pal_pos_bias and hasattr(model, 'pal_exam_bias'):
                    exam_b = model.pal_exam_bias(b)
                    if args.pal_prod_gate:
                        exam_b = exam_b * b['order_w'].clamp(0, 1)[:, None]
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
                if args.aux_w > 0:
                    loss = loss + args.aux_w * order_prefix_loss(
                        order, b['pos'], b['cm'], tau=10.0, order_weight=b['order_w']
                    )
                if args.aux_cat_w > 0:
                    loss = loss + args.aux_cat_w * order_cat_loss(
                        order, b['pos'], b['c_cat'], b['cm'], tau=3.0, order_weight=b['order_w']
                    )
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
                        ssl_l = model.ssl_loss(bu, gen=gen)
                        if args.future_x2_vt_w > 0 and hasattr(model, 'future_x2_loss'):
                            loss = loss + args.future_x2_vt_w * model.future_x2_loss(bu)
                    else:
                        ssl_l = model.ssl_loss(b, gen=gen)
                    if ssl_l is not None:
                        loss = loss + args.ssl_w * ssl_l

            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                step += 1
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            with torch.no_grad():
                decay = min(args.ema, (1.0 + step) / (10.0 + step))
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(decay).add_(pm, alpha=1.0 - decay)

            step += 1
            if step % 500 == 0 or step == total_steps:
                print(
                    f'[v2:{args.tag}] step {step}/{total_steps} (ep {ep + 1}) loss={float(loss.item()):.4f} lr={lr_now:.2e} elapsed={time.time() - t0:.0f}s',
                    flush=True,
                )

            if step % args.val_every == 0 or step == total_steps:
                p_k4 = predict_split_v2_fp32(
                    ema_model,
                    va,
                    tables,
                    dom_val=1.0,
                    pop_arr=va_pop_k4,
                    x2_arr=va_x2_k4,
                    cf_arr=va_cf_k4,
                    moda_arr=va_moda,
                    v3_arr=va_v3_k4,
                    device=device,
                )
                p_k7 = predict_split_v2_fp32(
                    ema_model,
                    va,
                    tables,
                    dom_val=1.0,
                    pop_arr=va_pop_k7,
                    x2_arr=va_x2_k7,
                    cf_arr=va_cf_k7,
                    moda_arr=va_moda,
                    v3_arr=va_v3_k7,
                    device=device,
                )
                p_off = predict_split_v2_fp32(
                    ema_model,
                    va,
                    tables,
                    dom_val=1.0,
                    pop_arr=va_pop_k7,
                    x2_arr=va_x2_k7,
                    cf_arr=va_cf_k7,
                    moda_arr=va_moda,
                    v3_arr=va_v3_k7,
                    device=device,
                    x2_off_mode='full',
                )
                m4, m7, moff = _eval_scored(va, p_k4), _eval_scored(va, p_k7), _eval_scored(va, p_off)
                j_sc = 0.25 * m4 + 0.55 * m7 + 0.20 * moff
                if np.isfinite(j_sc) and j_sc > best_j + 1e-6:
                    best_j = j_sc
                    best_step = step
                    no_improve = 0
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
                    f'[v2-val:{args.tag}] step={step} pub_k4={m4:.6f} priv_k7={m7:.6f} x2off={moff:.6f} J={j_sc:.6f} (best={best_step}, no_improve={no_improve})',
                    flush=True,
                )
                if best_j > 0 and (
                    not np.isfinite(j_sc) or (args.collapse_drop > 0 and j_sc < best_j - args.collapse_drop)
                ):
                    print(
                        f'[v2-early-stop:{args.tag}] COLLAPSE GUARD triggered at step={step} (J={j_sc:.6f} vs best_j={best_j:.6f} at step={best_step}); exporting best_p!',
                        flush=True,
                    )
                    stop_early = True
                elif args.early_stop_patience > 0 and no_improve >= args.early_stop_patience:
                    print(
                        f'[v2-early-stop:{args.tag}] PATIENCE ({args.early_stop_patience}) reached at step={step} (best_j={best_j:.6f} at step={best_step}); exporting best_p!',
                        flush=True,
                    )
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
                        print(
                            f'[v2-sync:{args.tag}] synced ckpt+best+metrics at step={step} -> {args.gdrive_dir}',
                            flush=True,
                        )
                    except Exception as exc:
                        print(f'[v2-sync:{args.tag}] warn: {exc}', flush=True)
                if stop_early:
                    break

    if best_p.exists():
        res_b = ema_model.load_state_dict(torch.load(best_p, map_location=device, weights_only=True), strict=False)
        assert all('future_x2_head' in k for k in res_b.missing_keys) and not res_b.unexpected_keys, res_b

    exports = {}
    metrics = {}
    for rname, sp_r, pop_r, x2_r, cf_r, moda_r, v3_r, xoff in (
        ('val', va, va_pop_f, va_x2_f, va_cf_f, va_moda, va_v3_f, None),
        ('val_k4', va, va_pop_k4, va_x2_k4, va_cf_k4, va_moda, va_v3_k4, None),
        ('val_k7', va, va_pop_k7, va_x2_k7, va_cf_k7, va_moda, va_v3_k7, None),
        ('val_k7_x2off', va, va_pop_k7, va_x2_k7, va_cf_k7, va_moda, va_v3_k7, 'full'),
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
        'arch': args.arch,
        'd': args.d,
        'seed': args.seed,
        'v3_features': bool(args.v3_features),
        'pal_pos_bias': bool(args.pal_pos_bias),
        'pal_prod_gate': bool(args.pal_prod_gate),
        'export_only': bool(args.export_only),
        'berkson_inj_prob': args.berkson_inj_prob,
        'future_x2_vt_w': args.future_x2_vt_w,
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
            print(f'[v2-sync:{args.tag}] FINAL synced all parquets+result -> {args.gdrive_dir}', flush=True)
        except Exception as exc:
            print(f'[v2-sync:{args.tag}] final sync warn: {exc}', flush=True)
    return res


if __name__ == '__main__':
    train_v2()
