"""Обучение ранкера по полным лентам и запись прогнозов в исходном порядке кандидатов."""

import copy
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from dataset import FeedDataset
from model import MatchingRanker
from settings import RECIPES, ROOT, TOKEN_BUDGET, Recipe
from validation import evaluate


logger = logging.getLogger(__name__)

DIVERGENCE_RELATIVE = -0.05
DIVERGENCE_GRADIENT = 50.0
MIN_LR_SCALE = 0.125


def ranking_loss(scores: Tensor, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    mask = batch["c_mask"]
    position = batch["c_pos"].float()
    target = batch["c_target"].float() * mask
    target = target / target.sum(1, keepdim=True).clamp_min(1)
    click = scores[..., 0] - 0.3 * torch.log1p(position)
    click_loss = -(click.masked_fill(~mask, -10_000).log_softmax(1) * target).sum(1)
    production = mask / (1 + position)
    production = production / production.sum(1, keepdim=True)
    auxiliary = -(
        scores[..., 1].masked_fill(~mask, -10_000).log_softmax(1) * production
    ).sum(1)
    relative = click_loss - mask.sum(1).float().log()
    return (click_loss + 2 * auxiliary).mean(), relative.mean()


def save_checkpoint(
    path: Path,
    model: MatchingRanker,
    average: MatchingRanker,
    optimizer: torch.optim.AdamW,
    epoch: int,
    cursor: int,
    step: int,
) -> None:
    state = {
        "model": model.state_dict(),
        "average": average.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "cursor": cursor,
        "step": step,
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
    }
    torch.save(state, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    logger.info("checkpoint step=%d epoch=%d cursor=%d", step, epoch, cursor)


def restore(
    path: Path,
    model: MatchingRanker,
    average: MatchingRanker,
    optimizer: torch.optim.AdamW,
) -> tuple[int, int, int]:
    if not path.exists():
        return 0, 0, 0
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    average.load_state_dict(state["average"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    logger.info(
        "Возобновление step=%d epoch=%d cursor=%d",
        state["step"],
        state["epoch"],
        state["cursor"],
    )
    return state["epoch"], state["cursor"], state["step"]


def train(run_name: str) -> None:
    """Полная сеть варианта run_name; основной прогноз — EMA шага reference_step или финал, остальные снимки рядом."""
    recipe = RECIPES[run_name]
    torch.manual_seed(recipe.seed)
    torch.set_float32_matmul_precision("high")
    folder = ROOT / "runs" / run_name
    folder.mkdir(parents=True, exist_ok=True)
    dataset = FeedDataset("train", recipe.extra_inputs)
    model = MatchingRanker(recipe).cuda()
    average = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=recipe.peak_lr,
        betas=(0.9, recipe.adam_beta2),
        weight_decay=0.08,
        fused=True,
    )
    epoch_start, cursor, step = restore(folder / "last.pt", model, average, optimizer)
    optimizer.param_groups[0].setdefault("lr_scale", 1.0)
    steps_per_epoch = len(dataset.batches(0, recipe.seed))
    total = recipe.max_steps or recipe.epochs * steps_per_epoch
    logger.info(
        "%s %s feeds=%d batches/epoch=%d steps=%d",
        run_name,
        recipe,
        len(dataset.length),
        steps_per_epoch,
        total,
    )
    epoch = epoch_start
    while epoch < recipe.epochs and step < total:
        batches = dataset.batches(epoch, recipe.seed)
        dataset.check_coverage(batches)
        try:
            step = train_epoch(
                dataset,
                batches,
                model,
                average,
                optimizer,
                folder,
                epoch,
                cursor,
                step,
                total,
                recipe,
            )
        except FloatingPointError as error:
            scale = optimizer.param_groups[0]["lr_scale"] / 2
            if scale < MIN_LR_SCALE:
                raise
            epoch, cursor, step = restore(folder / "last.pt", model, average, optimizer)
            optimizer.param_groups[0]["lr_scale"] = scale
            logger.info("%s: откат к шагу %d, lr ×%.3f", error, step, scale)
            continue
        epoch += 1
        cursor = 0
    if step != total:
        raise ValueError(f"Неполное число шагов {step} из {total}")
    del dataset
    torch.cuda.empty_cache()
    final = folder / "final" if recipe.reference_step else folder
    final.mkdir(exist_ok=True)
    for split in ("val", "test"):
        evaluate(model, average, split, TOKEN_BUDGET, total, final)
    for snapshot_step in recipe.snapshot_steps:
        selected = torch.load(
            folder / f"snapshot_{snapshot_step}.pt",
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(selected["model"])
        average.load_state_dict(selected["average"])
        target = (
            folder
            if snapshot_step == recipe.reference_step
            else folder / f"step_{snapshot_step}"
        )
        target.mkdir(exist_ok=True)
        for split in ("val", "test"):
            evaluate(model, average, split, TOKEN_BUDGET, snapshot_step, target)
    logger.info("H811_TRAIN_DONE %s", run_name)


def train_epoch(
    dataset: FeedDataset,
    batches: list[np.ndarray],
    model: MatchingRanker,
    average: MatchingRanker,
    optimizer: torch.optim.AdamW,
    folder: Path,
    epoch: int,
    cursor: int,
    step: int,
    total: int,
    recipe: Recipe,
) -> int:
    start = time.monotonic()
    initial_step = step
    warmup = 4000
    interval = 250
    losses = torch.zeros(2, device="cuda")
    peak_gradient = torch.zeros((), device="cuda")
    trainable = [parameter.detach() for parameter in model.parameters()]
    shadow: list[Tensor] = list(average.parameters())
    for offset in range(cursor, len(batches)):
        step += 1
        progress = max(0.0, (step - warmup) / (total - warmup))
        decay = 0.15 + 0.85 * (1 + math.cos(math.pi * progress)) / 2
        rate = (
            optimizer.param_groups[0]["lr_scale"]
            * recipe.peak_lr
            * min(1.0, step / warmup)
            * decay
        )
        optimizer.param_groups[0]["lr"] = rate
        batch = dataset.batch(batches[offset])
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, relative = ranking_loss(model(batch), batch)
        torch.autograd.backward(loss)
        gradient = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 2.0, error_if_nonfinite=True
        )
        peak_gradient = torch.maximum(peak_gradient, gradient)
        optimizer.step()
        torch._foreach_lerp_(shadow, trainable, max(0.0005, 1 / min(step, 2000)))
        losses += torch.stack((loss.detach(), relative.detach()))
        if step % interval == 0:
            scale = min(interval, step - initial_step)
            mean_relative = losses[1].item() / scale
            largest_gradient = peak_gradient.item()
            logger.info(
                "step=%d loss=%.5f relative=%.5f grad_max=%.3f sec/step=%.4f reserved_MiB=%d",
                step,
                losses[0].item() / scale,
                mean_relative,
                largest_gradient,
                (time.monotonic() - start) / (step - initial_step),
                torch.cuda.max_memory_reserved() // 2**20,
            )
            losses.zero_()
            peak_gradient.zero_()
            if step > warmup and (
                mean_relative > DIVERGENCE_RELATIVE
                or largest_gradient > DIVERGENCE_GRADIENT
            ):
                raise FloatingPointError(
                    f"Расхождение на шаге {step}: relative {mean_relative:.5f}, градиент {largest_gradient:.1f}"
                )
        if step in recipe.snapshot_steps:
            path = folder / f"snapshot_{step}.pt"
            torch.save(
                {"model": model.state_dict(), "average": average.state_dict()},
                path.with_suffix(".tmp"),
            )
            path.with_suffix(".tmp").replace(path)
        if step % 1000 == 0 or step == total:
            save_checkpoint(
                folder / "last.pt", model, average, optimizer, epoch, offset + 1, step
            )
        if step % 5000 == 0 and step < total:
            evaluate(model, average, "val", TOKEN_BUDGET, step)
        if step == total:
            break
    return step


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    train(sys.argv[1])
