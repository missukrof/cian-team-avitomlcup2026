"""Train Zero-Distillation (0% teacher) TabR-Conv V3.3, UNet-DCN V3, and PairGraph-2D V3.3.

Supports Stage 1 (ODS + ab_all23 + f5w_4d, pure AdamW, cosine->0, sm + 5*pair_pos + 5*incat + 0.5*hist_ssl)
and Stage 2 zero-init d1113 warm-start (classic41 K=3 + ist2fk3 + optional causal df1/df3).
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
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from fast_batch_loader import PinnedCudaPrefetcher
from pairgraph_zero_model import PairGraphV33ZeroRanker
from triton_zero_kernels import (
    HAS_TRITON,
    fused_incat_listwise_pos_loss_triton,
    fused_pairwise_pos_loss_triton,
)
from unet_dcn_zero_model import UNetDCNV3ZeroRanker
from zero_v3_data import (
    BatchPrefetcher,
    HybridZeroSplit,
    LocalValEvaluator,
    build_epoch_plan,
    measure_val_density,
    ndcg_per_feed_np,
    plan_batches,
)
from zero_v3_model import (
    TabrConvV32ZeroRanker,
    ZeroV3Config,
    incat_listwise_pos_loss,
    pairwise_pos_loss,
    weighted_listwise_zloss,
    weighted_listwise_zloss_nosync,
)


AnyRanker = TabrConvV32ZeroRanker | UNetDCNV3ZeroRanker | PairGraphV33ZeroRanker

LOGGER = logging.getLogger(__name__)
RUNS_ROOT = Path(os.environ.get("AVITO_ZERO_RUNS", "work/fresh12_1126/zero_v3/runs"))
NEW_TOWER_PREFIXES = ("classic_tower.", "ist_tower.", "df_tower.")
FULL_TRAIN_FEEDS_EST = 3_050_000.0
SECONDS_PER_DAY = 86_400
SYNC_CHECK_EVERY = 50


def build_ranker(arch: str, cfg: ZeroV3Config) -> AnyRanker:
    """Instantiate ranker by architecture name ('unet_dcn', 'tabr_v32', or 'pairgraph_v33')."""
    if arch == "unet_dcn":
        return UNetDCNV3ZeroRanker(cfg)
    if arch == "tabr_v32":
        return TabrConvV32ZeroRanker(cfg)
    if arch == "pairgraph_v33":
        return PairGraphV33ZeroRanker(cfg)
    raise ValueError(f"Unsupported architecture: {arch}")


def build_adamw(
    model: nn.Module,
    base_lr: float,
    weight_decay: float,
    new_tower_lr: float | None = None,
    fused: bool = False,
) -> torch.optim.AdamW:
    """Build pure AdamW optimizer with zero weight decay on 1D/bias/norm, optional Stage-2 LR, and fused kernel."""
    groups: list[dict[str, Any]] = []
    if new_tower_lr is None:
        decay = [param for _, param in model.named_parameters() if param.ndim >= 2]
        no_decay = [param for _, param in model.named_parameters() if param.ndim < 2]
        groups.append(
            {
                "params": decay,
                "weight_decay": weight_decay,
                "lr": base_lr,
                "base_lr": base_lr,
            }
        )
        groups.append(
            {"params": no_decay, "weight_decay": 0.0, "lr": base_lr, "base_lr": base_lr}
        )
    else:
        bb_dec: list[nn.Parameter] = []
        bb_nod: list[nn.Parameter] = []
        nt_dec: list[nn.Parameter] = []
        nt_nod: list[nn.Parameter] = []
        for name, param in model.named_parameters():
            is_new = name.startswith(NEW_TOWER_PREFIXES)
            if is_new and param.ndim >= 2:
                nt_dec.append(param)
            elif is_new:
                nt_nod.append(param)
            elif param.ndim >= 2:
                bb_dec.append(param)
            else:
                bb_nod.append(param)
        for params, wd_val, lr_val in (
            (bb_dec, weight_decay, base_lr),
            (bb_nod, 0.0, base_lr),
            (nt_dec, weight_decay, new_tower_lr),
            (nt_nod, 0.0, new_tower_lr),
        ):
            if params:
                groups.append(
                    {
                        "params": params,
                        "weight_decay": wd_val,
                        "lr": lr_val,
                        "base_lr": lr_val,
                    }
                )
        LOGGER.info(
            "STAGE-2 ADAMW | backbone=(dec:%d, nod:%d) lr=%.1e | new_towers=(dec:%d, nod:%d) lr=%.1e",
            len(bb_dec),
            len(bb_nod),
            base_lr,
            len(nt_dec),
            len(nt_nod),
            new_tower_lr,
        )
    use_fused = fused and any(param.is_cuda for param in model.parameters())
    return torch.optim.AdamW(groups, lr=base_lr, betas=(0.9, 0.98), fused=use_fused)


def cosine_factor(
    step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.0
) -> float:
    """Linear warmup followed by cosine decay down to min_ratio."""
    if step < warmup_steps:
        return float(step + 1) / float(max(warmup_steps, 1))
    progress = min(
        1.0, float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def apply_lr_scale(optimizer: torch.optim.AdamW, factor: float) -> float:
    """Scale each parameter group's base_lr by factor and return primary LR."""
    for group in optimizer.param_groups:
        group["lr"] = float(group["base_lr"]) * factor
    return float(optimizer.param_groups[0]["lr"])


@torch.no_grad()
def compute_block_stats(
    model: AnyRanker,
    train_split: HybridZeroSplit,
    train_feeds: np.ndarray,
    seed: int,
    only_keys: set[str] | None = None,
) -> dict[str, tuple[Tensor, Tensor]]:
    """Estimate mean and std for active feature blocks over 4,096 sampled train feeds."""
    rng = np.random.default_rng(seed + 99)
    sample_feeds = rng.choice(
        train_feeds, size=min(4096, len(train_feeds)), replace=False
    )
    batches = plan_batches(
        train_split.sizes,
        sample_feeds,
        max_candidates=24_576,
        max_feeds=384,
        shuffle=False,
        rng=rng,
    )
    was_train = model.training
    model.eval()
    sums: dict[str, Tensor] = {}
    sqs: dict[str, Tensor] = {}
    total_rows = 0

    for raw in BatchPrefetcher(
        train_split, batches, ab_mode="train", workers=4, depth=8
    ):
        batch = train_split.to_device(raw)
        cand_mask = batch["cm"]
        hist_valid = batch["hm"] & (batch["he"] >= 0)
        has_cemb = (batch["ce"] >= 0) & cand_mask
        sim_ch = torch.bmm(batch["Ec"], batch["Eh"].transpose(1, 2)).float()
        cand_cos = torch.bmm(batch["Ec"], batch["Ec"].transpose(1, 2)).float()
        sl_mat, _ = model.compute_lsim(batch, has_cemb, hist_valid)
        blocks, _ = model.build_feature_blocks(
            batch,
            batch.get("ab_raw"),
            batch.get("classic_raw"),
            batch["f5_raw"],
            batch.get("ist_raw"),
            batch.get("df_raw"),
            sim_ch,
            cand_cos,
            sl_mat,
        )
        total_rows += int(cand_mask.sum().item())
        for key, blk in blocks.items():
            if blk is None or (only_keys is not None and key not in only_keys):
                continue
            valid = blk[cand_mask].double()
            sums[key] = (
                valid.sum(dim=0) if key not in sums else sums[key] + valid.sum(dim=0)
            )
            sqs[key] = (
                (valid * valid).sum(dim=0)
                if key not in sqs
                else sqs[key] + (valid * valid).sum(dim=0)
            )

    if was_train:
        model.train()
    denom = float(max(total_rows, 1))
    out: dict[str, tuple[Tensor, Tensor]] = {}
    for key, sum_v in sums.items():
        mean_v = (sum_v / denom).float()
        std_v = (sqs[key] / denom - mean_v.double() ** 2).clamp_min(1e-6).sqrt().float()
        out[key] = (mean_v, std_v)
    return out


@torch.no_grad()
def predict_ab_avg(
    model: AnyRanker,
    split: HybridZeroSplit,
    max_candidates: int = 24_576,
    max_feeds: int = 256,
) -> np.ndarray:
    """Predict symmetric 0.5*(A+B) scores across val or test in fresh_1113 row order."""
    was_train = model.training
    model.eval()
    torch.cuda.empty_cache()
    rng = np.random.default_rng(0)
    all_feeds = np.arange(split.n_feeds, dtype=np.int64)
    batches = plan_batches(
        split.sizes, all_feeds, max_candidates, max_feeds, shuffle=False, rng=rng
    )
    out = np.zeros(split.n_rows, dtype=np.float32)

    ab_modes = ("A", "B") if split.use_ab else ("A",)
    for ab_mode in ab_modes:
        buf = np.zeros(split.n_rows, dtype=np.float32)
        for raw in BatchPrefetcher(split, batches, ab_mode=ab_mode, workers=4, depth=8):
            src = raw["src"]
            batch = split.to_device(raw)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores, _, _ = model(batch, with_aux=False)
            buf[src] = scores[batch["cm"]].float().cpu().numpy()
        out += (1.0 / len(ab_modes)) * buf

    if was_train:
        model.train()
    return out


@torch.no_grad()
def score_train_subset(
    model: AnyRanker, train_split: HybridZeroSplit, feed_ids: np.ndarray
) -> float:
    """Evaluate exact Avito NDCG on a subset of train feeds (hold_prod or hold_rnd)."""
    if len(feed_ids) == 0 or train_split.targets is None:
        return float("nan")
    was_train = model.training
    model.eval()
    rng = np.random.default_rng(0)
    batches = plan_batches(
        train_split.sizes,
        feed_ids,
        max_candidates=24_576,
        max_feeds=320,
        shuffle=False,
        rng=rng,
    )
    all_scores: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_fidx: list[np.ndarray] = []
    feed_counter = 0

    for raw in BatchPrefetcher(
        train_split, batches, ab_mode="train", workers=4, depth=8
    ):
        batch = train_split.to_device(raw)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores, _, _ = model(batch, with_aux=False)
        sc_cpu = scores.float().cpu().numpy()
        y_cpu = batch["y"].float().cpu().numpy()
        cm_cpu = batch["cm"].cpu().numpy()
        for row_idx in range(sc_cpu.shape[0]):
            valid = cm_cpu[row_idx]
            all_scores.append(sc_cpu[row_idx, valid])
            all_targets.append(y_cpu[row_idx, valid])
            all_fidx.append(np.full(int(valid.sum()), feed_counter, dtype=np.int64))
            feed_counter += 1

    if was_train:
        model.train()
    return float(
        ndcg_per_feed_np(
            np.concatenate(all_scores),
            np.concatenate(all_targets),
            np.concatenate(all_fidx),
        ).mean()
    )


def _compute_aux_losses(
    pos_sc: Tensor,
    incat_sc: Tensor,
    batch: dict[str, Any],
    use_triton: bool,
    no_sync: bool,
) -> tuple[Tensor, Tensor]:
    """Compute pairwise_pos and incat_listwise_pos losses via Triton SRAM kernels or PyTorch fallback."""
    mask: Tensor = batch["cm"]
    p_rand: Tensor = batch["prand"]
    if use_triton and HAS_TRITON and pos_sc.is_cuda:
        raw_pos = fused_pairwise_pos_loss_triton(pos_sc, batch["pos"], mask, p_rand)
        raw_incat = fused_incat_listwise_pos_loss_triton(
            incat_sc, batch["pos"], batch["cat"], mask, p_rand, temperature=3.0
        )
        return raw_pos, raw_incat
    raw_pos = pairwise_pos_loss(pos_sc, batch["pos"], mask, p_rand, no_sync=no_sync)
    raw_incat = incat_listwise_pos_loss(
        incat_sc,
        batch["pos"],
        batch["cat"],
        mask,
        p_rand,
        temperature=3.0,
        no_sync=no_sync,
    )
    return raw_pos, raw_incat


def train_micro_step(
    args: argparse.Namespace,
    model: AnyRanker,
    batch: dict[str, Any],
    micro_step: int,
    grad_accum: int,
) -> tuple[float, float, float, float]:
    """Run forward+backward for pure 0%-distill dense losses: sm + 5*pair_pos + 5*incat + 0.5*hist_ssl."""
    mask: Tensor = batch["cm"]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mask.is_cuda):
        scores, pos_sc, incat_sc = model(batch, with_aux=True)

    p_rand: Tensor = batch["prand"]
    loss_clk, raw_clk = weighted_listwise_zloss(
        scores, batch["y"], mask, torch.ones_like(p_rand), args.z_loss
    )
    if pos_sc is None or incat_sc is None:
        raise RuntimeError("Missing aux heads in train_micro_step")
    raw_pos, raw_incat = _compute_aux_losses(
        pos_sc, incat_sc, batch, use_triton=args.triton_kernels, no_sync=False
    )
    main_loss = loss_clk + args.pos_w * raw_pos + args.incat_w * raw_incat

    if not torch.isfinite(main_loss):
        raise RuntimeError(
            f"Non-finite main_loss at step {micro_step}: {float(main_loss.item())}"
        )
    if main_loss.requires_grad:
        (main_loss / float(grad_accum)).backward()
    pos_val, incat_val = float(raw_pos.item()), float(raw_incat.item())
    del scores, pos_sc, incat_sc, loss_clk, raw_pos, raw_incat, main_loss

    ssl_val = 0.0
    if args.ssl_w > 0.0 and (micro_step % args.ssl_every == 0):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mask.is_cuda):
            loss_ssl = model.compute_history_ssl_loss(batch)
        if not torch.isfinite(loss_ssl):
            raise RuntimeError(
                f"Non-finite ssl_loss at step {micro_step}: {float(loss_ssl.item())}"
            )
        if loss_ssl.requires_grad:
            ((args.ssl_w * loss_ssl) / float(grad_accum)).backward()
        ssl_val = float(loss_ssl.item())
        del loss_ssl
    return raw_clk, pos_val, incat_val, ssl_val


def train_micro_step_nosync(
    args: argparse.Namespace,
    model: AnyRanker,
    batch: dict[str, Any],
    micro_step: int,
    grad_accum: int,
    loss_acc_gpu: Tensor,
) -> None:
    """Zero-sync forward+backward accumulating detached loss scalars on GPU without per-step .item()."""
    mask: Tensor = batch["cm"]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mask.is_cuda):
        scores, pos_sc, incat_sc = model(batch, with_aux=True)

    p_rand: Tensor = batch["prand"]
    loss_clk, raw_clk_t = weighted_listwise_zloss_nosync(
        scores, batch["y"], mask, torch.ones_like(p_rand), args.z_loss
    )
    if pos_sc is None or incat_sc is None:
        raise RuntimeError("Missing aux heads in train_micro_step_nosync")
    raw_pos, raw_incat = _compute_aux_losses(
        pos_sc, incat_sc, batch, use_triton=args.triton_kernels, no_sync=True
    )
    main_loss = loss_clk + args.pos_w * raw_pos + args.incat_w * raw_incat
    if main_loss.requires_grad:
        (main_loss / float(grad_accum)).backward()
    loss_acc_gpu[0].add_(raw_clk_t)
    loss_acc_gpu[1].add_(raw_pos.detach())
    loss_acc_gpu[2].add_(raw_incat.detach())
    del scores, pos_sc, incat_sc, loss_clk, raw_pos, raw_incat, main_loss

    if args.ssl_w > 0.0 and (micro_step % args.ssl_every == 0):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mask.is_cuda):
            loss_ssl = model.compute_history_ssl_loss(batch, no_sync=True)
        if loss_ssl.requires_grad:
            ((args.ssl_w * loss_ssl) / float(grad_accum)).backward()
        loss_acc_gpu[3].add_(loss_ssl.detach())
        del loss_ssl


def _log_init_scales(
    model: AnyRanker, train_split: HybridZeroSplit, train_feeds: np.ndarray
) -> None:
    """Log std of every cand_tok summand on one train batch before step 0."""
    rng = np.random.default_rng(7)
    batches = plan_batches(
        train_split.sizes,
        train_feeds[:512],
        max_candidates=16_384,
        max_feeds=128,
        shuffle=False,
        rng=rng,
    )
    raw = train_split.make_batch(batches[0], ab_mode="train")
    scales = model.inspect_init_scales(train_split.to_device(raw))
    formatted = " ".join(f"{key}={val:.4f}" for key, val in scales.items())
    LOGGER.info("INIT SCALE CHECK | %s", formatted)


def _log_density_summary(
    density_acc: list[tuple[float, float, float, float, float, float]],
    val_dens: tuple[float, float, float, float, float, float],
    plan: list[np.ndarray],
    step: int,
    started: float,
) -> float:
    """Log train post-dropout densities vs val A, feed throughput, and peak VRAM."""
    arr = np.asarray(density_acc, dtype=np.float64).mean(axis=0)
    elapsed = max(time.time() - started, 1e-3)
    feeds_ps = float(sum(len(bf) for bf in plan[: step + 1])) / elapsed
    LOGGER.info(
        "BATCH DENSITY CHECK (%d tr vs val A) | ab=%.4f(%.4f) cls=%.4f(%.4f) f5=%.4f(%.4f) "
        "| h=%.4f(%.4f) et1_h64=%.4f(%.4f) et1_t64=%.4f(%.4f) | speed=%.0f feeds/s | peak_VRAM=%.2fGB",
        step + 1,
        arr[0],
        val_dens[0],
        arr[1],
        val_dens[1],
        arr[2],
        val_dens[2],
        arr[3],
        val_dens[3],
        arr[4],
        val_dens[4],
        arr[5],
        val_dens[5],
        feeds_ps,
        torch.cuda.max_memory_allocated() / 1e9,
    )
    return feeds_ps


def _log_checkpoint(
    model: AnyRanker,
    ema_model: AnyRanker,
    train_split: HybridZeroSplit,
    val_split: HybridZeroSplit,
    hold_prod_ids: np.ndarray,
    hold_rnd_ids: np.ndarray,
    evaluator: LocalValEvaluator,
    step: int,
    total_steps: int,
    steps_per_epoch: int,
    loss_acc: list[float],
    loss_n: int,
    grad_norm_mean: float,
    lr_now: float,
    started: float,
    run_dir: Path,
) -> tuple[dict[str, float], np.ndarray]:
    """Evaluate raw and EMA val_4d (0.5*(A+B)), hold_prod, hold_rnd, and save val_ema_step checkpoint."""
    val_split.switch_f5_mode("4d")
    raw_fr = predict_ab_avg(model, val_split)
    ema_fr = predict_ab_avg(ema_model, val_split)
    raw_met = evaluator.evaluate_fr(raw_fr)
    ema_met = evaluator.evaluate_fr(ema_fr)
    h_prod = score_train_subset(ema_model, train_split, hold_prod_ids)
    h_rnd = score_train_subset(ema_model, train_split, hold_rnd_ids)

    denom = max(loss_n, 1)
    ep_now = (step + 1) / max(steps_per_epoch, 1)
    LOGGER.info(
        "step %d/%d (ep %.2f) | clk=%.3f pos=%.3f cat=%.3f ssl=%.3f gn=%.2f | hold=(p=%.5f r=%.5f) "
        "| raw4d=%.5f ema4d=%.5f (d1=%.5f d2=%.5f b3=%.5f mc15=%.5f ohc=%.5f) "
        "| r46a=%.4f R2_7=%.4f lawK=%+.2f add06=%+.2f±%.2f | lr=%.2e | %.1fm",
        step + 1,
        total_steps,
        ep_now,
        loss_acc[0] / denom,
        loss_acc[1] / denom,
        loss_acc[2] / denom,
        loss_acc[3] / denom,
        grad_norm_mean,
        h_prod,
        h_rnd,
        raw_met["clean"],
        ema_met["clean"],
        ema_met["d1"],
        ema_met["d2"],
        ema_met["b3"],
        ema_met["mcat15"],
        ema_met["old_hc"],
        ema_met["r_c46a"],
        ema_met["r2_7"],
        ema_met["law_k_e4"],
        ema_met["add06_e4"],
        ema_met["add06_se"],
        lr_now,
        (time.time() - started) / 60.0,
    )
    np.save(run_dir / f"val_ema4d_step{step + 1:06d}.npy", ema_fr.astype(np.float32))
    torch.save(
        {
            "ema": ema_model.state_dict(),
            "config": asdict(ema_model.cfg),
            "step": step + 1,
        },
        run_dir / "ema_last.pt",
    )
    return ema_met, ema_fr


def _log_step_heartbeat(
    opt_step: int,
    total_steps: int,
    steps_per_epoch: int,
    loss_acc: list[float],
    loss_n: int,
    gn_acc: float,
    gn_n: int,
    lr_now: float,
    started: float,
) -> None:
    """Log concise training progress every 2000 steps so long 3.05M runs never appear silent."""
    denom = max(loss_n, 1)
    LOGGER.info(
        "prog %d/%d (ep %.2f) | clk=%.3f pos=%.3f cat=%.3f ssl=%.3f gn=%.2f | lr=%.2e | %.1fm",
        opt_step + 1,
        total_steps,
        (opt_step + 1) / max(steps_per_epoch, 1),
        loss_acc[0] / denom,
        loss_acc[1] / denom,
        loss_acc[2] / denom,
        loss_acc[3] / denom,
        gn_acc / max(gn_n, 1),
        lr_now,
        (time.time() - started) / 60.0,
    )


def _select_feeds(
    args: argparse.Namespace, train_split: HybridZeroSplit
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split train feeds into chronological holdout (100K) and train subset (full, tail, days3, uniform)."""
    if train_split.prandom is None:
        raise RuntimeError("train_split missing fixed prandom")
    order = np.argsort(train_split.timestamps, kind="stable")
    hold_feeds = np.sort(order[-args.holdout_feeds :]).astype(np.int64)
    avail_chrono = order[: -args.holdout_feeds]

    if args.train_subset_mode == "days3":
        max_ts = int(train_split.timestamps[avail_chrono[-1]])
        cutoff = max_ts - 3 * SECONDS_PER_DAY
        train_feeds = np.sort(
            avail_chrono[train_split.timestamps[avail_chrono] >= cutoff]
        ).astype(np.int64)
        LOGGER.info(
            "Selected last-3-days d1113 train_feeds: %d (cutoff_ts=%d)",
            len(train_feeds),
            cutoff,
        )
    elif args.train_limit > 0 and args.train_limit < len(avail_chrono):
        if args.train_subset_mode == "tail":
            train_feeds = np.sort(avail_chrono[-args.train_limit :]).astype(np.int64)
            LOGGER.info("Selected tail-%d train_feeds before holdout", len(train_feeds))
        else:
            pick = np.linspace(0, len(avail_chrono) - 1, args.train_limit).astype(
                np.int64
            )
            train_feeds = np.sort(avail_chrono[pick]).astype(np.int64)
            LOGGER.info("Selected uniform-%d train_feeds", len(train_feeds))
    else:
        train_feeds = np.sort(avail_chrono).astype(np.int64)

    rng = np.random.default_rng(args.seed + 17)
    prod_pool = hold_feeds[train_split.prandom[hold_feeds] < 0.05]
    rnd_pool = hold_feeds[train_split.prandom[hold_feeds] > 0.50]
    hold_prod_ids = rng.choice(prod_pool, min(10_000, len(prod_pool)), replace=False)
    hold_rnd_ids = rng.choice(rnd_pool, min(10_000, len(rnd_pool)), replace=False)
    return train_feeds, hold_feeds, hold_prod_ids, hold_rnd_ids


def _load_warm_start_and_verify(
    args: argparse.Namespace,
    model: AnyRanker,
    train_split: HybridZeroSplit,
    val_split: HybridZeroSplit,
    train_feeds: np.ndarray,
) -> np.ndarray | None:
    """Load Stage-1 checkpoint, compute stats only for new towers, and verify bit-exact step-0 zero-init."""
    if args.warm_start_ckpt is None:
        stats = compute_block_stats(model, train_split, train_feeds, seed=args.seed)
        model.set_block_scaling(stats)
        return None

    ckpt = torch.load(args.warm_start_ckpt, map_location="cpu", weights_only=False)
    ckpt_cfg = ckpt.get("config")
    if isinstance(ckpt_cfg, dict):
        for flag in ("qk_norm", "tabr_key_scale", "unet_tabr_v33"):
            ckpt_flag = bool(ckpt_cfg.get(flag, False))
            model_flag = bool(getattr(model.cfg, flag))
            if ckpt_flag != model_flag:
                raise ValueError(
                    f"Warm-start {flag} mismatch: ckpt={ckpt_flag} vs model={model_flag}"
                )
    state_dict = ckpt.get("ema", ckpt)
    incompatible = model.load_state_dict(state_dict, strict=False)
    allowed_bufs = {
        "classic_mean",
        "classic_std",
        "ist_mean",
        "ist_std",
        "df_mean",
        "df_std",
    }
    bad_missing = [
        key
        for key in incompatible.missing_keys
        if not key.startswith(NEW_TOWER_PREFIXES) and key not in allowed_bufs
    ]
    if bad_missing or incompatible.unexpected_keys:
        raise ValueError(
            f"Warm-start key mismatch: missing={bad_missing} unexpected={incompatible.unexpected_keys}"
        )

    new_stat_keys = {
        key
        for key, active in (
            ("classic", model.cfg.use_classic),
            ("ist", model.cfg.use_ist),
            ("df", model.cfg.use_df),
        )
        if active
    }
    if new_stat_keys:
        new_stats = compute_block_stats(
            model, train_split, train_feeds, seed=args.seed, only_keys=new_stat_keys
        )
        model.set_block_scaling(new_stats)

    val_split.switch_f5_mode("4d")
    step0_val_fr = predict_ab_avg(model, val_split)
    ref_path = args.warm_start_ckpt.parent / "val_ema_4d_fr.npy"
    if ref_path.exists():
        ref_val_fr = np.load(ref_path).astype(np.float32)
        max_diff = float(np.max(np.abs(step0_val_fr - ref_val_fr)))
        LOGGER.info(
            "ZERO-INIT CHECK (step 0 vs Stage 1 val_ema_4d_fr) | max_abs=%.2e", max_diff
        )
        if max_diff > 1e-4:
            raise ValueError(f"Zero-init check failed: max_abs={max_diff:.2e} > 1e-4")
    else:
        LOGGER.info(
            "ZERO-INIT CHECK | baseline ref %s not found; using step0_val_fr as reference",
            ref_path,
        )
    return step0_val_fr


def _log_train_header(
    args: argparse.Namespace,
    model: AnyRanker,
    grad_accum: int,
    n_train_feeds: int,
    steps_per_epoch: int,
    total_steps: int,
) -> None:
    """Log full Stage 1/2 model, optimizer, dropout, and batch budget summary."""
    LOGGER.info(
        "TRAIN %s (%s) | %.2fM | d=%d h=%d hl=%d cl=%d ff=%d ul=%d qkn=%s tks=%s ut33=%s "
        "| speed=(2d=%s cpp=%s fopt=%s nsync=%s cmp=%s cfeats=%s cblk=%s tri=%s flex=%s) "
        "| AdamW lr=%.1e wd=%.2f clip=%.1f "
        "| use_ab=%s use_cls=%s use_ist=%s(no_expo=%s) use_df=%s | ab_drop=%.2f+[%.2f,%.2f] f5_drop=%.2f "
        "| pos=%.1f incat=%.1f ssl=%.2f(ev=%d cap=%d) | max_c=%d max_f=%d tok_b=%d ga=%d | tr=%d st/ep=%d tot=%d",
        args.name,
        args.arch,
        sum(param.numel() for param in model.parameters()) / 1e6,
        model.cfg.d_model,
        model.cfg.n_heads,
        model.cfg.n_hist_layers,
        model.cfg.n_cand_layers,
        model.cfg.ffn_mult,
        model.cfg.n_unet_layers,
        model.cfg.qk_norm,
        model.cfg.tabr_key_scale,
        model.cfg.unet_tabr_v33,
        args.bucket_2d,
        args.cpp_loader,
        args.fused_opt,
        args.no_step_sync,
        args.compile,
        args.compile_feats,
        args.compile_blocks,
        args.triton_kernels,
        args.flex_attn,
        args.lr,
        args.weight_decay,
        args.grad_clip,
        model.cfg.use_ab,
        model.cfg.use_classic,
        model.cfg.use_ist,
        model.cfg.ist_drop_expo,
        model.cfg.use_df,
        model.cfg.ab_feed_drop,
        model.cfg.ab_item_drop_min,
        model.cfg.ab_item_drop_max,
        model.cfg.f5_drop,
        args.pos_w,
        args.incat_w,
        args.ssl_w,
        args.ssl_every,
        model.cfg.ssl_cap,
        args.max_candidates,
        args.max_feeds,
        args.token_budget,
        grad_accum,
        n_train_feeds,
        steps_per_epoch,
        total_steps,
    )


def update_ema_params(
    ema_params: list[Tensor],
    mod_params: list[Tensor],
    ema_decay: float,
    use_foreach: bool,
) -> None:
    """Update EMA parameter tensors via fused _foreach_lerp_ or elementwise lerp_."""
    weight = 1.0 - ema_decay
    with torch.no_grad():
        if use_foreach:
            torch._foreach_lerp_(ema_params, mod_params, weight)
        else:
            for ema_p, mod_p in zip(ema_params, mod_params, strict=True):
                ema_p.lerp_(mod_p, weight)


def _step_opt_and_ema(
    args: argparse.Namespace,
    mod_params: list[Tensor],
    ema_params: list[Tensor],
    optimizer: torch.optim.AdamW,
    opt_step: int,
    total_steps: int,
    gn_acc_gpu: Tensor | None,
) -> tuple[float, float]:
    """Update cosine LR, clip gradients, step AdamW, and update EMA parameters."""
    lr_now = apply_lr_scale(
        optimizer,
        cosine_factor(opt_step, total_steps, args.warmup_steps, args.min_lr_ratio),
    )
    gn_tensor = torch.nn.utils.clip_grad_norm_(
        mod_params, args.grad_clip, foreach=args.fused_opt
    )
    gn_val = 0.0
    if gn_acc_gpu is not None:
        gn_acc_gpu.add_(gn_tensor.detach().float())
    else:
        gn_val = float(gn_tensor.item())
        if not math.isfinite(gn_val):
            raise RuntimeError(f"Non-finite grad_norm at opt_step {opt_step}: {gn_val}")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    ema_decay = min(args.ema_decay, (1.0 + opt_step) / (10.0 + opt_step))
    update_ema_params(ema_params, mod_params, ema_decay, use_foreach=args.fused_opt)
    return lr_now, gn_val


def _flush_gpu_metrics(
    loss_acc: list[float],
    gn_acc: float,
    loss_acc_gpu: Tensor,
    gn_acc_gpu: Tensor,
    step: int,
) -> float:
    """Transfer accumulated GPU losses and grad_norm in a single sync and verify finiteness."""
    vals = torch.cat([loss_acc_gpu, gn_acc_gpu.unsqueeze(0)]).cpu().tolist()
    if any(not math.isfinite(val) for val in vals):
        raise RuntimeError(f"Non-finite GPU metrics at step {step}: {vals}")
    for idx in range(4):
        loss_acc[idx] += float(vals[idx])
    loss_acc_gpu.zero_()
    gn_acc_gpu.zero_()
    return gn_acc + float(vals[4])


def _iter_train_batches(
    train_split: HybridZeroSplit,
    plan: list[np.ndarray],
    args: argparse.Namespace,
) -> Iterator[dict[str, Any]]:
    """Yield device-ready training batches via PinnedCudaPrefetcher or legacy BatchPrefetcher."""
    if args.cpp_loader:
        workers = min(max(args.workers, 1), 4)
        yield from PinnedCudaPrefetcher(
            train_split, plan, ab_mode="train", workers=workers, depth=8
        )
        return
    for raw_batch in BatchPrefetcher(
        train_split, plan, ab_mode="train", workers=args.workers, depth=16
    ):
        yield train_split.to_device(raw_batch)


def _log_profile_summary(
    total_steps: int,
    loss_acc: list[float],
    loss_n: int,
    gn_acc: float,
    gn_n: int,
    feeds_ps: float,
) -> None:
    """Log 50-step profiler summary including projected 3.05M x 4ep ETA."""
    eta_4ep_hr = (FULL_TRAIN_FEEDS_EST * 4.0) / max(feeds_ps, 1.0) / 3600.0
    LOGGER.info(
        "PROFILE SUMMARY (%d steps) | clk=%.3f pos=%.3f cat=%.3f ssl=%.3f gn=%.2f "
        "| speed=%.0f feeds/s | peak_VRAM=%.2fGB | projected_ETA_3.05Mx4ep=%.2fh",
        total_steps,
        loss_acc[0] / max(loss_n, 1),
        loss_acc[1] / max(loss_n, 1),
        loss_acc[2] / max(loss_n, 1),
        loss_acc[3] / max(loss_n, 1),
        gn_acc / max(gn_n, 1),
        feeds_ps,
        torch.cuda.max_memory_allocated() / 1e9,
        eta_4ep_hr,
    )


def _prepare_train_schedule(
    args: argparse.Namespace,
    model: AnyRanker,
    train_split: HybridZeroSplit,
    train_feeds: np.ndarray,
) -> tuple[list[np.ndarray], int, int, int, torch.optim.AdamW]:
    """Build epoch plan, compute micro/opt step counts, and create AdamW optimizer."""
    grad_accum = max(1, int(args.grad_accum))
    plan, micro_per_epoch = build_epoch_plan(
        train_split.sizes,
        train_feeds,
        args.epochs,
        args.max_candidates,
        args.max_feeds,
        args.seed,
        hist_sizes=train_split.hist_sizes,
        hmax=train_split.hmax,
        bucket_2d=args.bucket_2d,
        token_budget=args.token_budget,
    )
    total_micro = (
        (
            min(len(plan), args.profile_steps * grad_accum)
            if args.profile_steps > 0
            else len(plan)
        )
        // grad_accum
        * grad_accum
    )
    if args.max_steps > 0:
        total_micro = min(total_micro, args.max_steps * grad_accum)
    plan = plan[:total_micro]
    total_steps = max(1, total_micro // grad_accum)
    steps_per_epoch = max(1, micro_per_epoch // grad_accum)
    optimizer = build_adamw(
        model,
        args.lr,
        args.weight_decay,
        new_tower_lr=args.new_tower_lr if args.warm_start_ckpt is not None else None,
        fused=args.fused_opt,
    )
    return plan, grad_accum, total_steps, steps_per_epoch, optimizer


def run_training(
    args: argparse.Namespace,
    model: AnyRanker,
    ema_model: AnyRanker,
    train_split: HybridZeroSplit,
    val_split: HybridZeroSplit,
    train_feeds: np.ndarray,
    hold_prod_ids: np.ndarray,
    hold_rnd_ids: np.ndarray,
    evaluator: LocalValEvaluator,
    run_dir: Path,
) -> tuple[np.ndarray, dict[str, float]]:
    """Run full cosine LR -> 0 training loop or 50-step profiler."""
    plan, grad_accum, total_steps, steps_per_epoch, optimizer = _prepare_train_schedule(
        args, model, train_split, train_feeds
    )
    mod_params: list[Tensor] = list(model.parameters())
    ema_params: list[Tensor] = list(ema_model.parameters())
    _log_train_header(
        args, model, grad_accum, len(train_feeds), steps_per_epoch, total_steps
    )
    _log_init_scales(ema_model, train_split, train_feeds)

    val_dens = measure_val_density(val_split)
    eval_every = max(1, round(steps_per_epoch * args.eval_every_ep))
    density_check_micro = min(200, len(plan)) - 1
    density_acc: list[tuple[float, float, float, float, float, float]] = []
    loss_acc, loss_n, gn_acc, gn_n = [0.0, 0.0, 0.0, 0.0], 0, 0.0, 0
    loss_acc_gpu = torch.zeros(4, device=train_split.device, dtype=torch.float32)
    gn_acc_gpu = torch.zeros((), device=train_split.device, dtype=torch.float32)
    peak_ema, last_ema_fr, last_met = -1.0, None, None
    started = time.time()

    torch.cuda.reset_peak_memory_stats()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for micro_step, batch in enumerate(_iter_train_batches(train_split, plan, args)):
        model.track_density = micro_step <= density_check_micro
        if args.no_step_sync:
            train_micro_step_nosync(
                args, model, batch, micro_step, grad_accum, loss_acc_gpu
            )
        else:
            losses = train_micro_step(args, model, batch, micro_step, grad_accum)
            loss_acc = [acc + val for acc, val in zip(loss_acc, losses, strict=True)]
        loss_n += 1
        if micro_step <= density_check_micro and model.last_density is not None:
            density_acc.append(model.last_density)

        if (micro_step + 1) % grad_accum != 0:
            continue
        opt_step = (micro_step + 1) // grad_accum - 1
        lr_now, gn_val = _step_opt_and_ema(
            args,
            mod_params,
            ema_params,
            optimizer,
            opt_step,
            total_steps,
            gn_acc_gpu if args.no_step_sync else None,
        )
        gn_acc, gn_n = gn_acc + gn_val, gn_n + 1

        is_eval = args.profile_steps == 0 and (
            (opt_step + 1) % eval_every == 0 or opt_step == total_steps - 1
        )
        is_hb = args.profile_steps == 0 and (opt_step + 1) % 2000 == 0
        if args.no_step_sync and (
            (opt_step + 1) % SYNC_CHECK_EVERY == 0
            or micro_step == density_check_micro
            or is_eval
            or is_hb
        ):
            gn_acc = _flush_gpu_metrics(
                loss_acc, gn_acc, loss_acc_gpu, gn_acc_gpu, opt_step + 1
            )

        if micro_step == density_check_micro and density_acc:
            feeds_ps = _log_density_summary(
                density_acc, val_dens, plan, micro_step, started
            )
            if args.profile_steps > 0:
                _log_profile_summary(
                    total_steps, loss_acc, loss_n, gn_acc, gn_n, feeds_ps
                )

        if is_eval:
            last_met, last_ema_fr = _log_checkpoint(
                model,
                ema_model,
                train_split,
                val_split,
                hold_prod_ids,
                hold_rnd_ids,
                evaluator,
                opt_step,
                total_steps,
                steps_per_epoch,
                loss_acc,
                loss_n,
                gn_acc / max(gn_n, 1),
                lr_now,
                started,
                run_dir,
            )
            loss_acc, loss_n, gn_acc, gn_n = [0.0, 0.0, 0.0, 0.0], 0, 0.0, 0
            peak_ema = max(peak_ema, last_met["clean"])
            if peak_ema - last_met["clean"] > 0.030:
                LOGGER.error(
                    "CATASTROPHIC COLLAPSE >300bp: peak=%.5f now=%.5f",
                    peak_ema,
                    last_met["clean"],
                )
                break
        elif is_hb:
            _log_step_heartbeat(
                opt_step,
                total_steps,
                steps_per_epoch,
                loss_acc,
                loss_n,
                gn_acc,
                gn_n,
                lr_now,
                started,
            )

    if args.profile_steps > 0:
        return np.zeros(1, dtype=np.float32), {
            "profile_vram_gb": torch.cuda.max_memory_allocated() / 1e9
        }
    if last_ema_fr is None or last_met is None:
        raise RuntimeError("Training finished without any evaluation checkpoint")
    return last_ema_fr, last_met


def _log_final_val(tag: str, name: str, met: dict[str, float]) -> None:
    """Log final EMA val metrics line for VAL_OLD, VAL_4D, or strict VAL_4D_K1."""
    LOGGER.info(
        "%-13s %s | clean=%.5f (d1=%.5f d2=%.5f b3=%.5f mc15=%.5f ohc=%.5f) "
        "| r46a=%.4f R2_7=%.4f lawK=%+.2f add06=%+.2f±%.2f",
        tag,
        name,
        met["clean"],
        met["d1"],
        met["d2"],
        met["b3"],
        met["mcat15"],
        met["old_hc"],
        met["r_c46a"],
        met["r2_7"],
        met["law_k_e4"],
        met["add06_e4"],
        met["add06_se"],
    )


def _save_test_predictions(
    cfg: ZeroV3Config,
    ema_model: AnyRanker,
    val_4d_fr: np.ndarray,
    evaluator: LocalValEvaluator,
    run_dir: Path,
    device: torch.device,
) -> dict[str, float]:
    """Run test_4d inference (0.5*(A+B)), save test_ema_4d_fr.npy, and return z_diff diagnostics."""
    test_split = HybridZeroSplit(
        "test",
        device,
        hmax=256,
        emb_gpu=True,
        use_ab=cfg.use_ab,
        use_classic=cfg.use_classic,
        classic_k3=cfg.use_classic,
        use_ist=cfg.use_ist,
        use_df=cfg.use_df,
        f5_mode="4d",
    )
    test_4d_fr = predict_ab_avg(ema_model, test_split)
    np.save(run_dir / "test_ema_4d_fr.npy", test_4d_fr.astype(np.float32))
    val_std = float(np.std(val_4d_fr[evaluator.clean_rows]))
    tst_std = float(np.std(test_4d_fr))
    z_diff = abs(tst_std - val_std) / max(val_std, 1e-6)
    LOGGER.info(
        "TEST 4D SAVED | val4d_std=%.4f tst4d_std=%.4f z_diff=%.4f",
        val_std,
        tst_std,
        z_diff,
    )
    return {"d4_val_std": val_std, "d4_tst_std": tst_std, "d4_z_diff": z_diff}


def _save_final_artifacts(
    args: argparse.Namespace,
    cfg: ZeroV3Config,
    ema_model: AnyRanker,
    val_split: HybridZeroSplit,
    evaluator: LocalValEvaluator,
    step0_val_fr: np.ndarray | None,
    run_dir: Path,
    device: torch.device,
) -> dict[str, float]:
    """Save EMA checkpoint, val_old, val_4d, strict val_4d_k1 (when use_classic=True), and test_4d predictions."""
    ckpt = {"ema": ema_model.state_dict(), "config": asdict(cfg), "args": vars(args)}
    torch.save(ckpt, run_dir / "ema.pt")

    if cfg.use_classic:
        val_split.switch_classic_k3(True)

    val_split.switch_f5_mode("old")
    val_old_fr = predict_ab_avg(ema_model, val_split)
    old_met = evaluator.evaluate_fr(val_old_fr)
    np.save(run_dir / "val_ema_old_fr.npy", val_old_fr.astype(np.float32))
    _log_final_val("FINAL VAL_OLD", args.name, old_met)

    val_split.switch_f5_mode("4d")
    val_4d_fr = predict_ab_avg(ema_model, val_split)
    d4_met = evaluator.evaluate_fr(val_4d_fr)
    np.save(run_dir / "val_ema_4d_fr.npy", val_4d_fr.astype(np.float32))
    _log_final_val("FINAL VAL_4D", args.name, d4_met)

    summary: dict[str, float] = {f"old_{k}": v for k, v in old_met.items()}
    summary.update({f"d4_{k}": v for k, v in d4_met.items()})

    if step0_val_fr is not None:
        clean_rows = evaluator.clean_rows
        corr_all = float(
            np.corrcoef(val_4d_fr[clean_rows], step0_val_fr[clean_rows])[0, 1]
        )
        cov_mask = clean_rows.copy()
        if val_split.ist is not None:
            cov_mask = cov_mask & (val_split.ist[:, 0] > 1e-5)
        elif val_split.classic is not None:
            cov_mask = cov_mask & (np.abs(val_split.classic[:, :24]).sum(axis=1) > 1e-6)
        corr_cov = (
            float(np.corrcoef(val_4d_fr[cov_mask], step0_val_fr[cov_mask])[0, 1])
            if cov_mask.any()
            else corr_all
        )
        summary["warm_corr_all"] = corr_all
        summary["warm_corr_cov"] = corr_cov
        LOGGER.info(
            "WARM-START CORR vs Stage 1 | all=%.5f covered=%.5f", corr_all, corr_cov
        )

    if cfg.use_classic:
        val_split.switch_classic_k3(False)
        val_split.switch_f5_mode("4d")
        val_4d_k1_fr = predict_ab_avg(ema_model, val_split)
        d4_k1_met = evaluator.evaluate_fr(val_4d_k1_fr)
        np.save(run_dir / "val_ema_4d_k1_fr.npy", val_4d_k1_fr.astype(np.float32))
        _log_final_val("FINAL VAL_4D_K1", args.name, d4_k1_met)
        summary.update({f"d4_k1_{k}": v for k, v in d4_k1_met.items()})

    if not args.skip_test:
        del val_split
        gc.collect()
        torch.cuda.empty_cache()
        summary.update(
            _save_test_predictions(
                cfg, ema_model, val_4d_fr, evaluator, run_dir, device
            )
        )

    (run_dir / "final_metrics.json").write_text(json.dumps(summary, indent=2))
    return summary


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    """Register architecture, feature-block, and dropout CLI flags."""
    parser.add_argument("--name", required=True)
    parser.add_argument(
        "--arch", choices=("unet_dcn", "tabr_v32", "pairgraph_v33"), required=True
    )
    parser.add_argument("--seed", type=int, default=9101)
    parser.add_argument("--d-model", type=int, default=320)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-hist-layers", type=int, default=2)
    parser.add_argument("--n-cand-layers", type=int, default=4)
    parser.add_argument("--tabr-slots", type=int, default=16)
    parser.add_argument("--ffn-mult", type=int, default=4)
    parser.add_argument("--n-unet-layers", type=int, default=6)
    parser.add_argument("--dcn-layers", type=int, default=3)
    parser.add_argument("--dcn-rank", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--qk-norm", action="store_true")
    parser.add_argument("--tabr-key-scale", action="store_true")
    parser.add_argument("--unet-tabr-v33", action="store_true")
    parser.add_argument("--ist-drop-expo", action="store_true")
    parser.add_argument("--ab-feed-drop", type=float, default=0.10)
    parser.add_argument("--ab-item-drop-min", type=float, default=0.35)
    parser.add_argument("--ab-item-drop-max", type=float, default=0.55)
    parser.add_argument("--classic-cf-feed-drop", type=float, default=0.15)
    parser.add_argument("--classic-cf-item-min", type=float, default=0.45)
    parser.add_argument("--classic-cf-item-max", type=float, default=0.45)
    parser.add_argument("--classic-prev-feed-drop", type=float, default=0.15)
    parser.add_argument("--f5-drop", type=float, default=0.35)
    parser.add_argument("--hist-drop", type=float, default=0.0)
    parser.add_argument("--no-ab", action="store_true")
    parser.add_argument("--use-classic", action="store_true")
    parser.add_argument("--use-ist", action="store_true")
    parser.add_argument("--use-df", action="store_true")


def _add_speed_args(parser: argparse.ArgumentParser) -> None:
    """Register Tier-1 and Tier-2 GPU/CPU training acceleration flags (all off by default)."""
    parser.add_argument(
        "--fast-train", action="store_true", help="Enable Tier-1 speed stack"
    )
    parser.add_argument(
        "--bucket-2d", action="store_true", help="Enable 2D (M//16, H) bucketing"
    )
    parser.add_argument(
        "--token-budget",
        type=int,
        default=0,
        help="2D dynamic token budget B*(M+H) (0 disables)",
    )
    parser.add_argument(
        "--cpp-loader",
        action="store_true",
        help="Enable RAM pre-pack + C++ OpenMP + pinned stream",
    )
    parser.add_argument(
        "--fused-opt", action="store_true", help="Enable fused AdamW + foreach clip/EMA"
    )
    parser.add_argument(
        "--no-step-sync",
        action="store_true",
        help="Sync GPU losses/grad_norm every 50 steps",
    )
    parser.add_argument(
        "--compile", action="store_true", help="Enable torch.compile(dynamic=True)"
    )
    parser.add_argument(
        "--compile-feats",
        action="store_true",
        help="Compile no_grad core feature builder only",
    )
    parser.add_argument(
        "--compile-blocks",
        action="store_true",
        help="Compile clean flat-tensor submodules in-place",
    )
    parser.add_argument(
        "--triton-kernels",
        action="store_true",
        help="Enable Triton etype/funnel + O(BM) losses",
    )
    parser.add_argument(
        "--flex-attn",
        action="store_true",
        help="Enable FlexAttention in UNet-DCN ULayer",
    )


def resolve_speed_flags(args: argparse.Namespace) -> argparse.Namespace:
    """Expand --fast-train master flag into individual Tier-1 flags."""
    if args.fast_train:
        args.bucket_2d = True
        args.cpp_loader = True
        args.fused_opt = True
        args.no_step_sync = True
    return args


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser()
    _add_model_args(parser)
    _add_speed_args(parser)
    parser.add_argument("--lr", type=float, default=4.5e-4)
    parser.add_argument("--new-tower-lr", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--epochs", type=float, default=4.0)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--min-lr-ratio", type=float, default=0.0)
    parser.add_argument("--ema-decay", type=float, default=0.9996)
    parser.add_argument("--emb-gpu", action="store_true")
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--max-candidates", type=int, default=24_576)
    parser.add_argument("--max-feeds", type=int, default=256)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--pos-w", type=float, default=5.0)
    parser.add_argument("--incat-w", type=float, default=5.0)
    parser.add_argument("--ssl-w", type=float, default=0.5)
    parser.add_argument("--ssl-every", type=int, default=1)
    parser.add_argument("--ssl-cap", type=int, default=4096)
    parser.add_argument("--z-loss", type=float, default=1e-4)
    parser.add_argument("--eval-every-ep", type=float, default=0.5)
    parser.add_argument("--holdout-feeds", type=int, default=100_000)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument(
        "--train-subset-mode",
        choices=("full", "tail", "uniform", "days3"),
        default="tail",
    )
    parser.add_argument("--warm-start-ckpt", type=Path, default=None)
    parser.add_argument("--profile-steps", type=int, default=0)
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Stop after N optimizer steps (smoke verification)",
    )
    return resolve_speed_flags(parser.parse_args())


def _build_config_from_args(args: argparse.Namespace) -> ZeroV3Config:
    """Construct immutable ZeroV3Config from CLI flags."""
    return ZeroV3Config(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_hist_layers=args.n_hist_layers,
        n_cand_layers=args.n_cand_layers,
        ffn_mult=args.ffn_mult,
        dropout=args.dropout,
        tabr_slots=args.tabr_slots,
        ab_feed_drop=args.ab_feed_drop,
        ab_item_drop_min=args.ab_item_drop_min,
        ab_item_drop_max=args.ab_item_drop_max,
        classic_cf_feed_drop=args.classic_cf_feed_drop,
        classic_cf_item_min=args.classic_cf_item_min,
        classic_cf_item_max=args.classic_cf_item_max,
        classic_prev_feed_drop=args.classic_prev_feed_drop,
        f5_drop=args.f5_drop,
        hist_drop=args.hist_drop,
        use_ab=not args.no_ab,
        use_classic=args.use_classic,
        use_ist=args.use_ist,
        use_df=args.use_df,
        use_dom=False,
        n_unet_layers=args.n_unet_layers,
        dcn_layers=args.dcn_layers,
        dcn_rank=args.dcn_rank,
        ssl_cap=args.ssl_cap,
        grad_ckpt=args.grad_ckpt,
        qk_norm=args.qk_norm,
        tabr_key_scale=args.tabr_key_scale,
        unet_tabr_v33=args.unet_tabr_v33,
        ist_drop_expo=args.ist_drop_expo,
        use_triton_kernels=args.triton_kernels,
        use_flex_attn=args.flex_attn,
        compile_feats=args.compile_feats,
        compile_blocks=args.compile_blocks,
    )


def _finalize_run(
    args: argparse.Namespace,
    cfg: ZeroV3Config,
    ema_model: AnyRanker,
    val_split: HybridZeroSplit,
    evaluator: LocalValEvaluator,
    step0_val_fr: np.ndarray | None,
    run_dir: Path,
    device: torch.device,
) -> None:
    """Log UNet head check, save all val/test predictions and EMA weights, and print final summary."""
    if isinstance(ema_model, UNetDCNV3ZeroRanker):
        rng = np.random.default_rng(0)
        batches = plan_batches(
            val_split.sizes,
            np.arange(min(256, val_split.n_feeds)),
            16_384,
            256,
            False,
            rng,
        )
        stats = ema_model.inspect_head_on_batch(
            val_split.to_device(val_split.make_batch(batches[0], ab_mode="A"))
        )
        LOGGER.info(
            "HEAD_CHECK | cross_std=%.4f deep_std=%.4f d0>0=%.4f | f5_skip_std=%.4f score_std=%.4f",
            stats["cross_std"],
            stats["deep_std"],
            stats["d0_pos"],
            stats["f5_skip_std"],
            stats["score_std"],
        )
    summary = _save_final_artifacts(
        args, cfg, ema_model, val_split, evaluator, step0_val_fr, run_dir, device
    )
    k1_note = (
        f" val_4d_k1={summary['d4_k1_clean']:.5f}" if "d4_k1_clean" in summary else ""
    )
    LOGGER.info(
        "DONE ZERO-V3 %s | val_old=%.5f val_4d=%.5f%s r46a=%.4f R2_7=%.4f | peak_VRAM=%.2fGB",
        args.name,
        summary["old_clean"],
        summary["d4_clean"],
        k1_note,
        summary["d4_r_c46a"],
        summary["d4_r2_7"],
        torch.cuda.max_memory_allocated() / 1e9,
    )


def main() -> None:
    """Train Zero-Distillation V3 model and save EMA checkpoint + val_old/val_4d/test_4d predictions."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    run_dir = RUNS_ROOT / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    t_load = time.time()
    val_split = HybridZeroSplit(
        "val",
        device,
        hmax=256,
        emb_gpu=True,
        use_ab=not args.no_ab,
        use_classic=args.use_classic,
        classic_k3=args.use_classic,
        use_ist=args.use_ist,
        use_df=args.use_df,
        f5_mode="4d",
    )
    train_split = HybridZeroSplit(
        "train",
        device,
        hmax=256,
        emb_gpu=args.emb_gpu,
        use_ab=not args.no_ab,
        use_classic=args.use_classic,
        use_ist=args.use_ist,
        use_df=args.use_df,
        fast_ram=args.cpp_loader,
        pad_mult=16 if args.cpp_loader else 1,
        use_cpp_loader=args.cpp_loader,
    )
    LOGGER.info(
        "Loaded train (%d) & val (%d) in %.1fs",
        train_split.n_feeds,
        val_split.n_feeds,
        time.time() - t_load,
    )

    train_feeds, _, hold_prod_ids, hold_rnd_ids = _select_feeds(args, train_split)
    cfg = _build_config_from_args(args)
    model = build_ranker(args.arch, cfg).to(device)
    step0_val_fr = _load_warm_start_and_verify(
        args, model, train_split, val_split, train_feeds
    )
    ema_model = copy.deepcopy(model).eval()
    for param in ema_model.parameters():
        param.requires_grad_(False)
    if args.compile:
        torch._dynamo.config.capture_scalar_outputs = False
        model.compile(dynamic=True, mode="default")  # type: ignore[no-untyped-call]
        LOGGER.info(
            "Compiled training model with torch.compile(dynamic=True, mode=default)"
        )
    elif args.compile_blocks:
        model.compile_hot_blocks()
        LOGGER.info(
            "Compiled clean flat-tensor submodules via compile_hot_blocks(dynamic=True)"
        )

    evaluator = LocalValEvaluator()
    _, _ = run_training(
        args,
        model,
        ema_model,
        train_split,
        val_split,
        train_feeds,
        hold_prod_ids,
        hold_rnd_ids,
        evaluator,
        run_dir,
    )
    if args.profile_steps == 0:
        del train_split, model
        gc.collect()
        torch.cuda.empty_cache()
        _finalize_run(
            args, cfg, ema_model, val_split, evaluator, step0_val_fr, run_dir, device
        )


if __name__ == "__main__":
    main()
