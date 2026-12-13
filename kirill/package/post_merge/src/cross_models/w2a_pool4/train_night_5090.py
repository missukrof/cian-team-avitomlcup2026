"""Fast 4x RTX 5090 trainer for Night Funnel (07.12):
- Axis 1 (GPU0): PairGraph-2D V3.3 ColdPure (0% PRISM/X2/ab23/pop6/covis2/ist2c, pure ODS + f5w_4d + CF18)
- Axis 1B: Causal cold_share click-loss reweighting toward PUBw/PRVw (--cold-weight-scale)
- Axis 1C: Two-stream Warm/Cold Gated PairGraph (--warm-cold-gated 1): 100% cold backbone + gated warm ab23/pop6 delta
  mathematically zeroed out on cold items (has_warm == 0 -> delta == 0.0000!)
- Axis 3 (GPU2): Loss & calibration levers (--aux-pos-w / --aux-cat-w, --rnd-click-w on AdamW, --click-loss-mode sm|bce_ln)
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import logging
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as fn

from fast_batch_loader import PinnedCudaPrefetcher
from orth_data_5090 import (
    AB23_ROOT,
    DATA_ROOT,
    FRESH_ROOT,
    NightSplit,
    build_epoch_plan_budget,
    plan_batches_budget,
)
from orth_models import (
    NEG_LOGIT,
    BaseOrthRanker,
    OrthConfig,
    build_orth_ranker,
    loss_aux_incat_pos,
    loss_aux_list_pos,
)

LOGGER = logging.getLogger(__name__)
RUNS_ROOT = Path(os.environ.get('RUNS_ROOT', str(Path(os.environ.get('WORKSPACE_ROOT', '.')) / 'runs')))


class WarmColdGatedWrapper(nn.Module):
    """Wraps a 100%-cold PairGraph-2D backbone with an isolated warm residual head (ab23+pop6).
    On cold items (has_warm == 0), warm delta is strictly 0.0000 so b3 cannot be corrupted!
    """

    ab_mean: Tensor
    ab_std: Tensor
    pop_mean: Tensor
    pop_std: Tensor

    def __init__(
        self, base_model: BaseOrthRanker, d_model: int, warm_drop: float = 0.60, feed_drop: float = 0.30
    ) -> None:
        super().__init__()
        self.base = base_model
        self.warm_drop = warm_drop
        self.feed_drop = feed_drop
        self.register_buffer('ab_mean', torch.zeros(23))
        self.register_buffer('ab_std', torch.ones(23))
        self.register_buffer('pop_mean', torch.zeros(6))
        self.register_buffer('pop_std', torch.ones(6))

        # Lightweight warm residual tower: inputs = [norm_ab(23), norm_pop(6), base_score_detached(1), cold_share_feed(1)] = 31
        self.warm_mlp = nn.Sequential(
            nn.Linear(31, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 2),  # [delta, gate_logit]
        )
        nn.init.zeros_(self.warm_mlp[-1].weight)
        nn.init.zeros_(self.warm_mlp[-1].bias)

    @property
    def cfg(self) -> OrthConfig:
        return self.base.cfg

    @property
    def track_density(self) -> bool:
        return self.base.track_density

    @track_density.setter
    def track_density(self, val: bool) -> None:
        self.base.track_density = val

    @property
    def last_density(self) -> dict[str, float]:
        return self.base.last_density

    def compile_hot_blocks(self) -> None:
        self.base.compile_hot_blocks()

    def compute_history_ssl_loss(self, batch: dict[str, Tensor], no_sync: bool = True) -> Tensor:
        return self.base.compute_history_ssl_loss(batch, no_sync=no_sync)

    def inspect_init_scales(self, batch: dict[str, Tensor]) -> dict[str, float]:
        out = self.base.inspect_init_scales(batch)
        out['warm_gate_delta'] = 0.0
        return out

    def forward(self, batch: dict[str, Tensor], with_aux: bool = False) -> tuple[Tensor, Tensor | None, Tensor | None]:
        # Strip ab_raw & sasha_pop_raw before cold backbone so cold backbone NEVER sees warm counters!
        ab_raw = batch.get('ab_raw')
        pop_raw = batch.get('sasha_pop_raw')
        cold_batch = {k: v for k, v in batch.items() if k not in ('ab_raw', 'sasha_pop_raw')}
        score_cold, pos_sc, incat_sc = self.base(cold_batch, with_aux=with_aux)

        if ab_raw is None and pop_raw is None:
            return score_cold, pos_sc, incat_sc

        cm = batch['cm']
        bsz, n_cand = cm.shape
        dev = cm.device

        ab_f = (
            torch.nan_to_num(ab_raw.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(-50.0, 50.0)
            if ab_raw is not None
            else torch.zeros((bsz, n_cand, 23), device=dev, dtype=torch.float32)
        )
        pop_f = (
            torch.nan_to_num(pop_raw.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(-50.0, 50.0)
            if pop_raw is not None
            else torch.zeros((bsz, n_cand, 6), device=dev, dtype=torch.float32)
        )

        # Strict warm item indicator BEFORE dropout
        has_warm = ((ab_f[..., 0] > 0.5) | (pop_f[..., 0] > 1e-5)) & cm
        if self.training:
            keep_feed = torch.rand(bsz, 1, device=dev) >= self.feed_drop
            keep_item = torch.rand(bsz, n_cand, device=dev) >= self.warm_drop
            has_warm = has_warm & keep_feed & keep_item

        hw_f = has_warm.float()
        cold_share_feed = 1.0 - hw_f.sum(dim=1, keepdim=True) / cm.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        cold_share_exp = cold_share_feed.expand(bsz, n_cand)

        ab_n = ((ab_f - self.ab_mean) / self.ab_std).clamp(-6.0, 6.0) * hw_f[..., None]
        pop_n = ((pop_f - self.pop_mean) / self.pop_std).clamp(-6.0, 6.0) * hw_f[..., None]
        # Feed-normalized cold score (detached so warm branch cannot corrupt cold backbone calibration!)
        sc_det = score_cold.detach().float()
        cnt = cm.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        mu = (sc_det * cm.float()).sum(dim=1, keepdim=True) / cnt
        sd = (((sc_det - mu) ** 2 * cm.float()).sum(dim=1, keepdim=True) / cnt).sqrt().clamp_min(0.1)
        sc_z = ((sc_det - mu) / sd).clamp(-5.0, 5.0) * cm.float()

        with torch.autocast('cuda', enabled=False):
            w_in = torch.cat([ab_n, pop_n, sc_z[..., None], cold_share_exp[..., None]], dim=-1)
            out_w = self.warm_mlp(w_in)
            delta = out_w[..., 0]
            gate = torch.sigmoid(out_w[..., 1])
            # Hard zero mask on cold items + dampen warm branch on very cold feeds
            warm_corr = delta * gate * hw_f
            # Subtract feed mean ONLY on valid candidates? No, keep pure item delta bounded by hw_f so cold items stay untouched!
            score = score_cold.float() + warm_corr
        return score, pos_sc, incat_sc


def loss_click_weighted(
    score: Tensor,
    target: Tensor,
    cand_mask: Tensor,
    feed_w: Tensor | None = None,
    z_weight: float = 2e-4,
    mode: str = 'sm',
    bce_weight: float = 0.25,
    pos: Tensor | None = None,
    prand: Tensor | None = None,
    cir_neg_w: float = 1.0,
    cir_margin: int = 3,
) -> Tensor:
    """Listwise click CE (+ optional CIR downweighting of unseen negatives below last click in train_prod) + z-loss."""
    sc = score.float().masked_fill(~cand_mask, NEG_LOGIT)
    y = target.float() * cand_mask.float()
    neg_sc = sc.masked_fill(y > 0.5, NEG_LOGIT)
    if cir_neg_w < 1.0 and pos is not None:
        pos_f = pos.float()
        pos_ok = cand_mask & (pos >= 0)
        clicked_pos = torch.where((y > 0.5) & pos_ok, pos_f, torch.full_like(pos_f, -1.0))
        last_click_pos = clicked_pos.max(dim=1, keepdim=True).values  # [B, 1]
        is_prod = (
            (prand.float() < 0.5)[:, None]
            if prand is not None
            else torch.ones((sc.shape[0], 1), device=sc.device, dtype=torch.bool)
        )
        unseen_neg = (
            (y < 0.5) & pos_ok & (last_click_pos >= 0.0) & (pos_f > last_click_pos + float(cir_margin)) & is_prod
        )
        log_w = math.log(max(cir_neg_w, 1e-4))
        neg_sc = torch.where(unseen_neg, neg_sc + log_w, neg_sc)
    neg_lse = torch.logsumexp(neg_sc, dim=1, keepdim=True)
    pos_loss = (torch.logaddexp(sc, neg_lse) - sc) * y
    y_sum = y.sum(dim=1)
    has_pos = (y_sum > 0.5).float()
    per_feed = (pos_loss.sum(dim=1) / y_sum.clamp_min(1.0)) * has_pos

    if mode == 'bce_ln':
        # Feed-centered calibrated BCE (keeps probability scale calibrated across varying M!)
        # Shift logits by -log(M) so sigmoid(sc - log(M)) predicts click probability ~ 1/M
        m_cnt = cand_mask.float().sum(dim=1, keepdim=True).clamp_min(2.0)
        sc_cal = score.float() - torch.log(m_cnt)
        # Positive weight = 1 + 0.5 * (M / y_sum - 1)? No, exact calibrated BCE: sum_i BCE / y_sum (or mean * M)
        # Using exact per-feed normalized BCE (weighted so positive & negative gradients stay balanced without distorting odds):
        bce_el = fn.binary_cross_entropy_with_logits(sc_cal, y, reduction='none') * cand_mask.float()
        bce_feed = (bce_el.sum(dim=1) / y_sum.clamp_min(1.0)) * has_pos
        per_feed = (1.0 - bce_weight) * per_feed + bce_weight * bce_feed

    w = has_pos if feed_w is None else (has_pos * feed_w.float())
    ce = (per_feed * w).sum() / w.sum().clamp_min(1.0)

    if z_weight > 0.0:
        lse_all = torch.logsumexp(sc, dim=1)
        z_term = (lse_all.square() * w).sum() / w.sum().clamp_min(1.0)
        return ce + z_weight * z_term
    return ce


def compute_causal_train_cold_share() -> np.ndarray:
    """Compute per-feed causal cold_share in train (fraction of items with ab23[:, 0] <= 0.5).
    Exact match to val/test cold rate (train 37.5%, val 40.6%, test 51.6%), 0% future leakage.
    """
    cache_p = DATA_ROOT / 'train_causal_cold_share_ab0.npy'
    if cache_p.exists():
        return np.load(cache_p)
    m = np.load(FRESH_ROOT / 'train/M.npy').astype(np.int64)
    ab = np.load(AB23_ROOT / 'train_ab23_fr.npy', mmap_mode='r')
    n_feeds = len(m)
    off = np.r_[0, np.cumsum(m)]
    cold_share = np.zeros(n_feeds, dtype=np.float32)
    chunk_f = 50_000
    for f0 in range(0, n_feeds, chunk_f):
        f1 = min(n_feeds, f0 + chunk_f)
        r0, r1 = int(off[f0]), int(off[f1])
        is_cold = (np.asarray(ab[r0:r1, 0], dtype=np.float32) <= 0.5).astype(np.float32)
        rel_off = off[f0:f1] - r0
        csum = np.add.reduceat(is_cold, rel_off)
        cold_share[f0:f1] = csum / np.maximum(m[f0:f1], 1)
    np.save(cache_p, cold_share)
    return cold_share


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument(
        '--arch',
        default='cross_pg2d_prism',
        choices=('cross_pg2d_prism', 'cross_unet_dcn_prism', 'cross_tabr_v33_prism'),
    )
    p.add_argument('--d-model', type=int, default=320)
    p.add_argument('--n-heads', type=int, default=8)
    p.add_argument('--n-hist-layers', type=int, default=2)
    p.add_argument('--n-cand-layers', type=int, default=4)
    p.add_argument('--n-unet-layers', type=int, default=6)
    p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--hmax', type=int, default=255)

    # Feature & dropout switches (f5w_4d + CF18 + optional pop6, 0% PRISM/X2/ab23/covis2/ist2c)
    p.add_argument('--use-f5w', type=int, default=1)
    p.add_argument('--use-cf18', type=int, default=1)
    p.add_argument('--use-pop6', type=int, default=0)
    p.add_argument('--pop-drop', type=float, default=0.60)
    p.add_argument(
        '--warm-cold-gated', type=int, default=0, help='1=isolated cold backbone + zero-masked warm ab23/pop6 head'
    )
    p.add_argument('--warm-drop', type=float, default=0.60)
    p.add_argument('--warm-feed-drop', type=float, default=0.30)
    p.add_argument('--sync-leak-drop', type=float, default=0.25)
    p.add_argument('--cf-drop', type=float, default=0.25)

    # Loss & reweighting levers
    p.add_argument('--click-loss-mode', default='sm', choices=('sm', 'bce_ln'))
    p.add_argument('--bce-weight', type=float, default=0.25)
    p.add_argument(
        '--cir-neg-w',
        type=float,
        default=1.0,
        help='<1 (e.g. 0.35) downweights unseen negatives below last click in train_prod',
    )
    p.add_argument('--cir-margin', type=int, default=3, help='positions below max clicked pos before CIR downweight')
    p.add_argument(
        '--cold-weight-scale',
        type=float,
        default=0.0,
        help='>0 boosts click loss on high cold_share feeds toward PUBw/PRVw',
    )
    p.add_argument(
        '--rnd-click-w', type=float, default=1.0, help='>1 mildly upweights randomized train feeds (e.g. 1.5 on AdamW)'
    )
    p.add_argument('--z-loss', type=float, default=2e-4)
    p.add_argument('--aux-pos-w', type=float, default=5.0)
    p.add_argument('--aux-pos-tau', type=float, default=10.0)
    p.add_argument('--aux-cat-w', type=float, default=5.0)
    p.add_argument('--aux-cat-tau', type=float, default=3.0)
    p.add_argument('--ssl-w', type=float, default=0.5)
    p.add_argument('--ssl-every', type=int, default=2)

    # Schedule & batching
    p.add_argument('--train-feeds', type=int, default=500000)
    p.add_argument('--epochs', type=float, default=3.0)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--wd', type=float, default=0.05)
    p.add_argument('--warmup', type=int, default=500)
    p.add_argument('--grad-clip', type=float, default=2.0)
    p.add_argument('--ema', type=float, default=0.9990)
    p.add_argument('--max-cands', type=int, default=24576)
    p.add_argument('--max-feeds', type=int, default=256)
    p.add_argument('--tok-budget', type=int, default=88000)
    p.add_argument('--m2-budget', type=int, default=4000000)
    p.add_argument('--pad-mult', type=int, default=16)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--eval-every', type=int, default=0)
    p.add_argument('--seed', type=int, default=5001)
    p.add_argument('--compile', type=int, default=1)
    p.add_argument('--grad-ckpt', type=int, default=0)
    p.add_argument('--skip-test', type=int, default=0)
    return p.parse_args()


def get_rss_gib() -> float:
    try:
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                return float(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return float('nan')


def cosine_factor(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(warmup_steps, 1))
    progress = min(1.0, float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1)))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def ndcg_per_feed_np(scores: np.ndarray, targets: np.ndarray, feed_idx: np.ndarray) -> np.ndarray:
    n_feeds = int(feed_idx[-1]) + 1
    order = np.lexsort((targets, -scores, feed_idx))
    f_ord = feed_idx[order]
    y_ord = targets[order].astype(np.float64)
    counts = np.bincount(f_ord, minlength=n_feeds)
    starts = np.r_[0, np.cumsum(counts[:-1])]
    ranks = np.arange(len(scores), dtype=np.float64) - np.repeat(starts, counts)
    disc = 1.0 / np.log2(ranks + 2.0)
    dcg = np.add.reduceat(y_ord * disc, starts)
    y_ord2 = np.lexsort((-targets, feed_idx))
    idcg = np.add.reduceat(targets[y_ord2].astype(np.float64) * disc, starts)
    return np.where(idcg > 0.0, dcg / np.maximum(idcg, 1e-12), 0.0)


@torch.no_grad()
def compute_block_stats(
    model: nn.Module,
    train_split: NightSplit,
    train_feeds: np.ndarray,
    seed: int,
) -> tuple[dict[str, tuple[Tensor, Tensor]], dict[str, tuple[Tensor, Tensor]]]:
    base_m: BaseOrthRanker = model.base if isinstance(model, WarmColdGatedWrapper) else model  # type: ignore[assignment]
    rng = np.random.default_rng(seed + 99)
    sample_f = rng.choice(train_feeds, size=min(4096, len(train_feeds)), replace=False)
    batches = plan_batches_budget(
        train_split.sizes,
        train_split.hist_sizes,
        sample_f,
        max_candidates=24576,
        max_feeds=256,
        token_budget=88000,
        m2_budget=4000000,
        hmax=train_split.hmax,
        shuffle=False,
        rng=rng,
    )
    was_train = base_m.training
    base_m.eval()
    sums: dict[str, Tensor] = {}
    sqs: dict[str, Tensor] = {}
    w_sums: dict[str, Tensor] = {}
    w_sqs: dict[str, Tensor] = {}
    total_rows = 0

    for batch in PinnedCudaPrefetcher(train_split, batches, ab_mode='train', workers=2, depth=4):
        cm = batch['cm']
        hist_valid = batch['hm'] & (batch['he'] >= 0)
        has_cemb = (batch['ce'] >= 0) & cm
        sim_ch = torch.bmm(batch['Ec'], batch['Eh'].transpose(1, 2)).float()
        cand_cos = torch.bmm(batch['Ec'], batch['Ec'].transpose(1, 2)).float()
        sl_mat, _ = base_m.compute_lsim(batch, has_cemb, hist_valid)
        ue_f = batch['ue'].float()
        has_ue = (ue_f.abs().sum(dim=-1, keepdim=True) > 1e-6).float()
        ue_unit = (ue_f / ue_f.norm(dim=-1, keepdim=True).clamp_min(1e-6)) * has_ue
        prism_out = base_m.prism(
            batch['Ec'], batch['Eh'], ue_unit, has_ue, has_cemb, hist_valid, cm, batch['hm'], batch['cat'], batch['hx']
        )
        dropped = {
            'f5': batch.get('f5_raw'),
            'covis2': None,
            'ist': None,
            'ab': None,
            'x2': None,
            'cf18': batch.get('sasha_cf_raw'),
            'pop6': batch.get('sasha_pop_raw') if base_m.cfg.use_pop6 else None,
        }
        blocks, _, _ = base_m.build_feature_blocks(batch, dropped, sim_ch, cand_cos, sl_mat, prism_out)
        total_rows += int(cm.sum().item())
        for key, blk in blocks.items():
            if blk is None:
                continue
            v = blk[cm].double()
            sums[key] = v.sum(dim=0) if key not in sums else sums[key] + v.sum(dim=0)
            sqs[key] = (v * v).sum(dim=0) if key not in sqs else sqs[key] + (v * v).sum(dim=0)

        if isinstance(model, WarmColdGatedWrapper):
            for wk, bkey in (('ab', 'ab_raw'), ('pop', 'sasha_pop_raw')):
                if bkey in batch:
                    v = (
                        torch.nan_to_num(batch[bkey].float(), nan=0.0, posinf=0.0, neginf=0.0)
                        .clamp(-50.0, 50.0)[cm]
                        .double()
                    )
                    w_sums[wk] = v.sum(dim=0) if wk not in w_sums else w_sums[wk] + v.sum(dim=0)
                    w_sqs[wk] = (v * v).sum(dim=0) if wk not in w_sqs else w_sqs[wk] + (v * v).sum(dim=0)

    if was_train:
        base_m.train()
    denom = float(max(total_rows, 1))
    out: dict[str, tuple[Tensor, Tensor]] = {}
    for key, sv in sums.items():
        mv = (sv / denom).float()
        sd = (sqs[key] / denom - mv.double() ** 2).clamp_min(1e-6).sqrt().float()
        out[key] = (mv, sd)
    w_out: dict[str, tuple[Tensor, Tensor]] = {}
    for wk, sv in w_sums.items():
        mv = (sv / denom).float()
        sd = (w_sqs[wk] / denom - mv.double() ** 2).clamp_min(1e-6).sqrt().float()
        w_out[wk] = (mv, sd)
    return out, w_out


@torch.no_grad()
def predict_split(model: nn.Module, split: NightSplit, m2_budget: int) -> np.ndarray:
    was_train = model.training
    model.eval()
    rng = np.random.default_rng(0)
    all_feeds = np.arange(split.n_feeds, dtype=np.int64)
    batches = plan_batches_budget(
        split.sizes,
        split.hist_sizes,
        all_feeds,
        max_candidates=24576,
        max_feeds=256,
        token_budget=96000,
        m2_budget=m2_budget,
        hmax=split.hmax,
        shuffle=False,
        rng=rng,
    )
    modes = ('A', 'B') if split.has_ab_dual else ('A',)
    out = np.zeros(split.n_rows, dtype=np.float32)
    buf_gpu = torch.zeros(split.n_rows, dtype=torch.float32, device=split.device)
    for mode in modes:
        buf_gpu.zero_()
        for raw_idx in batches:
            raw = split.make_batch(raw_idx, ab_mode=mode, pin_memory=True)
            src_gpu = torch.from_numpy(raw.pop('src')).to(split.device, non_blocking=True)
            batch = split.to_device(raw)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                sc, _, _ = model(batch, with_aux=False)
            buf_gpu[src_gpu] = sc.float()[batch['cm']]
        out += (1.0 / len(modes)) * buf_gpu.cpu().numpy()
    if was_train:
        model.train()
    return out


def build_adamw(model: nn.Module, lr: float, wd: float) -> torch.optim.AdamW:
    decay = [p for _, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for _, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    groups = [
        {'params': decay, 'weight_decay': wd, 'lr': lr, 'base_lr': lr},
        {'params': no_decay, 'weight_decay': 0.0, 'lr': lr, 'base_lr': lr},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.98), fused=torch.cuda.is_available())


class FastEMA:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.step = 0
        self.m_params = [p for p in model.parameters() if p.requires_grad]
        self.e_params = [p for p in self.ema_model.parameters()]

    @torch.no_grad()
    def update(self) -> None:
        self.step += 1
        d = min(self.decay, (1.0 + self.step) / (10.0 + self.step))
        torch._foreach_mul_(self.e_params, d)
        torch._foreach_add_(self.e_params, self.m_params, alpha=1.0 - d)

    def sync_buffers(self, model: nn.Module) -> None:
        for eb, mb in zip(self.ema_model.buffers(), model.buffers()):
            eb.copy_(mb)


def main() -> None:
    a = parse_args()
    run_dir = RUNS_ROOT / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s',
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / 'train.log', mode='w')],
    )
    (run_dir / 'args.json').write_text(json.dumps(vars(a), indent=2))

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch._dynamo.config.cache_size_limit = 64
    device = torch.device('cuda')

    cfg = OrthConfig(
        arch=a.arch,
        d_model=a.d_model,
        n_heads=a.n_heads,
        n_hist_layers=a.n_hist_layers,
        n_cand_layers=a.n_cand_layers,
        n_unet_layers=a.n_unet_layers,
        dropout=a.dropout,
        hmax=a.hmax,
        use_prism=False,
        use_kfeat59=bool(a.use_f5w),
        split_f5_tower=True,
        use_kfeat37=False,
        use_x2=False,
        use_cf18=bool(a.use_cf18),
        use_pop6=bool(a.use_pop6) and (not bool(a.warm_cold_gated)),
        ist_drop_expo=True,
        sync_leak_drop=a.sync_leak_drop,
        ind_leak_drop=0.0,
        ab_feed_drop=0.0,
        pop_drop=a.pop_drop if (bool(a.use_pop6) and not bool(a.warm_cold_gated)) else 0.0,
        sync_pop=False,
        kfeat_drop=0.0,
        cf_drop=a.cf_drop,
        grad_ckpt=bool(a.grad_ckpt),
        compile_feats=bool(a.compile),
        compile_blocks=bool(a.compile),
        u_reg_path='',
    )
    (run_dir / 'config.json').write_text(json.dumps(asdict(cfg), indent=2))

    t0 = time.time()
    LOGGER.info(
        'START %s | arch=%s d=%d seed=%d cold_w=%.2f rnd_w=%.2f aux=%.1f/%.1f mode=%s wc_gate=%d',
        a.name,
        a.arch,
        a.d_model,
        a.seed,
        a.cold_weight_scale,
        a.rnd_click_w,
        a.aux_pos_w,
        a.aux_cat_w,
        a.click_loss_mode,
        a.warm_cold_gated,
    )

    use_warm_arrs = bool(a.warm_cold_gated)
    use_pop_split = bool(a.use_pop6) or use_warm_arrs
    train_split = NightSplit(
        'train',
        device,
        hmax=cfg.hmax,
        emb_gpu=True,
        use_f5w=bool(a.use_f5w),
        use_cf18=bool(a.use_cf18),
        use_ab23=use_warm_arrs,
        use_pop6=use_pop_split,
        pad_mult=a.pad_mult,
        use_cpp_loader=True,
    )
    val_split = NightSplit(
        'val',
        device,
        hmax=cfg.hmax,
        emb_gpu=True,
        use_f5w=bool(a.use_f5w),
        use_cf18=bool(a.use_cf18),
        use_ab23=use_warm_arrs,
        use_pop6=use_pop_split,
        pad_mult=a.pad_mult,
        use_cpp_loader=True,
    )
    val_feed_idx = np.repeat(np.arange(val_split.n_feeds, dtype=np.int64), val_split.sizes)
    val_y = np.asarray(val_split.targets, dtype=np.float32)

    all_train_feeds = np.arange(train_split.n_feeds, dtype=np.int64)
    if a.train_feeds > 0 and a.train_feeds < len(all_train_feeds):
        rng_sub = np.random.default_rng(a.seed + 777)
        train_feeds = np.sort(rng_sub.choice(all_train_feeds, size=a.train_feeds, replace=False))
    else:
        train_feeds = all_train_feeds

    # Optional causal cold_share feed weights (normalized to mean 1.0 over train_feeds)
    feed_cold_w_np: np.ndarray | None = None
    if a.cold_weight_scale > 0.0:
        cs = compute_causal_train_cold_share()
        # Focus boost on b2/b3 (cold_share > 0.15): w = 1 + scale * clip(cs - 0.15, 0, 0.85)
        raw_w = 1.0 + a.cold_weight_scale * np.clip(cs - 0.15, 0.0, 0.85)
        # Mild clamp for day-1 all-cold feeds (cs > 0.90) so day-1 doesn't dominate
        raw_w = np.where(cs > 0.90, 1.0, raw_w).astype(np.float32)
        raw_w = raw_w / float(raw_w[train_feeds].mean())
        train_split.feed_weights = raw_w
        b_cnts = [
            float((cs[train_feeds] < 0.15).mean()),
            float(((cs[train_feeds] >= 0.15) & (cs[train_feeds] < 0.30)).mean()),
            float(((cs[train_feeds] >= 0.30) & (cs[train_feeds] < 0.45)).mean()),
            float(((cs[train_feeds] >= 0.45) & (cs[train_feeds] <= 0.90)).mean()),
        ]
        b_ws = [
            float(raw_w[train_feeds][cs[train_feeds] < 0.15].mean()) if (cs[train_feeds] < 0.15).any() else 0.0,
            float(raw_w[train_feeds][(cs[train_feeds] >= 0.15) & (cs[train_feeds] < 0.30)].mean()),
            float(raw_w[train_feeds][(cs[train_feeds] >= 0.30) & (cs[train_feeds] < 0.45)].mean()),
            float(raw_w[train_feeds][(cs[train_feeds] >= 0.45) & (cs[train_feeds] <= 0.90)].mean()),
        ]
        LOGGER.info(
            'CAUSAL COLD REWEIGHT | shares=%s | mean_w=%s', [round(x, 3) for x in b_cnts], [round(x, 3) for x in b_ws]
        )

    LOGGER.info(
        'DATA READY in %.1fs | train_feeds=%s val_feeds=%s | VRAM=%.2fGB RSS=%.1fGiB',
        time.time() - t0,
        f'{len(train_feeds):,}',
        f'{val_split.n_feeds:,}',
        torch.cuda.memory_allocated() / 1e9,
        get_rss_gib(),
    )

    base_model = build_orth_ranker(cfg).to(device)
    model: nn.Module = (
        WarmColdGatedWrapper(base_model, cfg.d_model, warm_drop=a.warm_drop, feed_drop=a.warm_feed_drop).to(device)
        if a.warm_cold_gated
        else base_model
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    LOGGER.info('MODEL %s (wc_gate=%d) | trainable_params=%.2fM', a.arch, a.warm_cold_gated, n_params / 1e6)

    stats, w_stats = compute_block_stats(model, train_split, train_feeds, seed=a.seed)
    base_model.set_block_scaling(stats)
    if isinstance(model, WarmColdGatedWrapper):
        for wk, (mv, sd) in w_stats.items():
            getattr(model, f'{wk}_mean').copy_(mv)
            getattr(model, f'{wk}_std').copy_(sd.clamp_min(1e-3))
    LOGGER.info('BLOCK STATS READY (%s | warm=%s)', ', '.join(sorted(stats.keys())), ', '.join(sorted(w_stats.keys())))

    chk_raw = train_split.make_batch(train_feeds[:64], ab_mode='train', pin_memory=True)
    chk_batch = train_split.to_device(chk_raw)
    init_scales = model.inspect_init_scales(chk_batch)  # type: ignore[operator]
    LOGGER.info('INIT SCALE CHECK: %s', ' | '.join(f'{k}={v:.4f}' for k, v in init_scales.items()))
    del chk_raw, chk_batch

    ema = FastEMA(model, decay=a.ema)
    ema.sync_buffers(model)

    if cfg.compile_blocks:
        model.compile_hot_blocks()  # type: ignore[operator]
        ema.ema_model.compile_hot_blocks()  # type: ignore[operator]
        LOGGER.info('COMPILED hot blocks (dynamic=True)')

    optimizer = build_adamw(model, lr=a.lr, wd=a.wd)
    batches, steps_per_ep = build_epoch_plan_budget(
        train_split.sizes,
        train_split.hist_sizes,
        train_feeds,
        epochs=a.epochs,
        max_candidates=a.max_cands,
        max_feeds=a.max_feeds,
        token_budget=a.tok_budget,
        m2_budget=a.m2_budget,
        hmax=cfg.hmax,
        seed=a.seed,
    )
    total_steps = len(batches)
    eval_every = a.eval_every if a.eval_every > 0 else max(steps_per_ep, total_steps // 3)
    LOGGER.info(
        'PLAN: epochs=%.2f total_steps=%d (steps/ep=%d) eval_every=%d m2_budget=%d tok_budget=%d',
        a.epochs,
        total_steps,
        steps_per_ep,
        eval_every,
        a.m2_budget,
        a.tok_budget,
    )

    model.train()
    base_model.track_density = True
    dens_accum: dict[str, list[float]] = {}
    t_train = time.time()
    t_log = time.time()
    run_loss = torch.zeros((), device=device, dtype=torch.float32)
    run_clk = torch.zeros((), device=device, dtype=torch.float32)
    run_pos = torch.zeros((), device=device, dtype=torch.float32)
    run_cat = torch.zeros((), device=device, dtype=torch.float32)
    run_ssl = torch.zeros((), device=device, dtype=torch.float32)
    n_log = 0
    best_val = 0.0
    history: list[dict[str, float]] = []

    prefetcher = PinnedCudaPrefetcher(train_split, batches, ab_mode='train', workers=a.workers, depth=6)
    for step_idx, batch in enumerate(prefetcher, start=1):
        lr_scale = cosine_factor(step_idx - 1, total_steps, a.warmup)
        cur_lr = a.lr * lr_scale
        for pg in optimizer.param_groups:
            pg['lr'] = float(pg['base_lr']) * lr_scale

        feed_w: Tensor | None = batch.get('feed_w')
        if a.rnd_click_w != 1.0 and 'prand' in batch:
            rw = 1.0 + (a.rnd_click_w - 1.0) * batch['prand'].float().clamp(0.0, 1.0)
            feed_w = rw if feed_w is None else (feed_w * rw)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            score, pos_sc, incat_sc = model(batch, with_aux=True)
            l_clk = loss_click_weighted(
                score,
                batch['y'],
                batch['cm'],
                feed_w=feed_w,
                z_weight=a.z_loss,
                mode=a.click_loss_mode,
                bce_weight=a.bce_weight,
                pos=batch.get('pos'),
                prand=batch.get('prand'),
                cir_neg_w=a.cir_neg_w,
                cir_margin=a.cir_margin,
            )
            l_pos = (
                loss_aux_list_pos(pos_sc, batch['pos'], batch['cm'], batch.get('prand'), tau=a.aux_pos_tau)
                if (pos_sc is not None and a.aux_pos_w > 0.0)
                else torch.zeros_like(l_clk)
            )
            l_cat = (
                loss_aux_incat_pos(
                    incat_sc, batch['pos'], batch['cm'], batch['cat'], batch.get('prand'), tau=a.aux_cat_tau
                )
                if (incat_sc is not None and a.aux_cat_w > 0.0)
                else torch.zeros_like(l_clk)
            )
            if a.ssl_w > 0.0 and (step_idx % a.ssl_every == 0):
                l_ssl = model.compute_history_ssl_loss(batch, no_sync=True)  # type: ignore[operator]
            else:
                l_ssl = torch.zeros_like(l_clk)
            loss = l_clk + a.aux_pos_w * l_pos + a.aux_cat_w * l_cat + a.ssl_w * l_ssl

        loss.backward()
        gn_t = torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
        optimizer.step()
        ema.update()

        if step_idx <= 200 and base_model.last_density:
            for dk, dv in base_model.last_density.items():
                dens_accum.setdefault(dk, []).append(dv)
            if step_idx == 200:
                base_model.track_density = False
                d_str = ' | '.join(f'{k}={np.mean(v):.4f}' for k, v in sorted(dens_accum.items()))
                LOGGER.info('BATCH DENSITY CHECK (200 steps): %s', d_str)

        run_loss = run_loss + loss.detach()
        run_clk = run_clk + l_clk.detach()
        run_pos = run_pos + l_pos.detach()
        run_cat = run_cat + l_cat.detach()
        run_ssl = run_ssl + l_ssl.detach()
        n_log += 1

        if step_idx == 100:
            LOGGER.info(
                'STEP-100 MEM CHECK | peak_VRAM=%.2fGB | RSS=%.2fGiB | ms/step=%.1f | gn=%.2f',
                torch.cuda.max_memory_allocated() / 1e9,
                get_rss_gib(),
                (time.time() - t_train) * 1000.0 / 100.0,
                float(gn_t.item()),
            )

        if step_idx % 500 == 0 or step_idx == total_steps:
            lv = float(run_loss.item()) / n_log
            if not math.isfinite(lv):
                LOGGER.error('FATAL NaN/Inf loss at step %d! Stopping.', step_idx)
                sys.exit(2)
            dt = time.time() - t_log
            ms = dt * 1000.0 / max(n_log, 1)
            eta_m = (total_steps - step_idx) * (ms / 1000.0) / 60.0
            LOGGER.info(
                'step %d/%d (ep %.2f) | lr=%.2e | loss=%.4f (clk=%.4f pos=%.4f cat=%.4f ssl=%.4f) | gn=%.2f | %.1fms/st | ETA=%.1fm',
                step_idx,
                total_steps,
                step_idx / max(steps_per_ep, 1),
                cur_lr,
                lv,
                float(run_clk.item()) / n_log,
                float(run_pos.item()) / n_log,
                float(run_cat.item()) / n_log,
                float(run_ssl.item()) / n_log,
                float(gn_t.item()),
                ms,
                eta_m,
            )
            run_loss.zero_()
            run_clk.zero_()
            run_pos.zero_()
            run_cat.zero_()
            run_ssl.zero_()
            n_log = 0
            t_log = time.time()

        if step_idx % eval_every == 0 and step_idx < total_steps:
            t_ev = time.time()
            val_pred = predict_split(ema.ema_model, val_split, m2_budget=a.m2_budget)
            val_ndcg = float(ndcg_per_feed_np(val_pred, val_y, val_feed_idx).mean())
            best_val = max(best_val, val_ndcg)
            history.append({'step': float(step_idx), 'ep': step_idx / max(steps_per_ep, 1), 'ema_val_ndcg': val_ndcg})
            LOGGER.info(
                '[EVAL step %d / ep %.2f] EMA val_HMATCH_raw=%.6f (best=%.6f) | %.1fs | peak_VRAM=%.2fGB',
                step_idx,
                step_idx / max(steps_per_ep, 1),
                val_ndcg,
                best_val,
                time.time() - t_ev,
                torch.cuda.max_memory_allocated() / 1e9,
            )

    t_fin = time.time()
    val_zs = predict_split(ema.ema_model, val_split, m2_budget=a.m2_budget)
    final_val = float(ndcg_per_feed_np(val_zs, val_y, val_feed_idx).mean())
    np.save(run_dir / 'val_zs.npy', val_zs.astype(np.float32))
    torch.save({'state_dict': ema.ema_model.state_dict(), 'config': asdict(cfg), 'args': vars(a)}, run_dir / 'ema.pt')
    LOGGER.info(
        '[FINAL EMA] val_HMATCH_raw=%.6f (train_min=%.1fm, peak_VRAM=%.2fGB) -> saved val_zs.npy & ema.pt',
        final_val,
        (t_fin - t_train) / 60.0,
        torch.cuda.max_memory_allocated() / 1e9,
    )

    if not a.skip_test:
        del train_split, model, optimizer
        gc.collect()
        torch.cuda.empty_cache()
        test_split = NightSplit(
            'test',
            device,
            hmax=cfg.hmax,
            emb_gpu=True,
            use_f5w=bool(a.use_f5w),
            use_cf18=bool(a.use_cf18),
            use_ab23=use_warm_arrs,
            use_pop6=use_pop_split,
            pad_mult=a.pad_mult,
            use_cpp_loader=True,
        )
        t_te = time.time()
        test_zs = predict_split(ema.ema_model, test_split, m2_budget=a.m2_budget)
        np.save(run_dir / 'test_zs.npy', test_zs.astype(np.float32))
        zd_m = abs(float(val_zs.mean() - test_zs.mean())) / (float(val_zs.std()) + 1e-8)
        zd_s = abs(float(val_zs.std() - test_zs.std())) / (float(val_zs.std()) + 1e-8)
        LOGGER.info(
            '[TEST DONE] N=%d in %.1fs | zd_m=%.4f zd_s=%.4f -> saved test_zs.npy',
            len(test_zs),
            time.time() - t_te,
            zd_m,
            zd_s,
        )
    else:
        zd_m = zd_s = float('nan')

    metrics = {
        'name': a.name,
        'arch': a.arch,
        'seed': a.seed,
        'params_m': round(n_params / 1e6, 3),
        'train_feeds': int(len(train_feeds)),
        'epochs': a.epochs,
        'train_minutes': round((t_fin - t_train) / 60.0, 2),
        'final_ema_val_raw': final_val,
        'best_mid_val_raw': best_val,
        'zd_m': zd_m,
        'zd_s': zd_s,
        'peak_vram_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2),
        'history': history,
    }
    (run_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    LOGGER.info('ALL COMPLETE %s in %.1fm total.', a.name, (time.time() - t0) / 60.0)


if __name__ == '__main__':
    main()
