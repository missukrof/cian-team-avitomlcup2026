"""Обучение ранкера по полным лентам и запись прогнозов в исходном порядке кандидатов."""

import copy
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional

from dataset import FeedDataset
from model import MatchingRanker
from muon import Muon
from settings import RECIPES, ROOT, TOKEN_BUDGET, Recipe
from validation import evaluate


logger = logging.getLogger(__name__)

DIVERGENCE_RELATIVE = -0.05
DIVERGENCE_GRADIENT = 1000.0
MIN_LR_SCALE = 0.125
FOREIGN_BUDGET_SHARE = 4
WARMUP_STEPS = 4000
FINAL_LR_SHARE = 0.15
MUON_DECAY_SHARE = 0.2


def ranking_loss(
    scores: Tensor, batch: dict[str, Tensor], per_click: bool = False
) -> tuple[Tensor, Tensor]:
    """Softmax клика по ленте (D6 — по каждому клику против некликнутых) и цель позиции продовой выдачи."""
    mask = batch["c_mask"]
    position = batch["c_pos"].float()
    target = batch["c_target"].float() * mask
    target = target / target.sum(1, keepdim=True).clamp_min(1)
    click = scores[..., 0] - 0.3 * torch.log1p(position)
    if "c_teacher" in batch:
        click = click + batch["c_teacher"].float()
    logits = click.masked_fill(~mask, -10_000)
    if per_click:
        others = logits.masked_fill(batch["c_target"] > 0, -10_000).logsumexp(
            1, keepdim=True
        )
        click_loss = -((logits - torch.logaddexp(logits, others)) * target).sum(1)
    else:
        click_loss = -(logits.log_softmax(1) * target).sum(1)
    production = mask / (1 + position)
    production = production / production.sum(1, keepdim=True)
    auxiliary = -(
        scores[..., 1].masked_fill(~mask, -10_000).log_softmax(1) * production
    ).sum(1)
    relative = click_loss - mask.sum(1).float().log()
    return (click_loss + 2 * auxiliary).mean(), relative.mean()


class ForeignFeeds:
    """X3: пакеты лент val и test без цели клика по кругу — чужой домен для различителя DANN."""

    def __init__(self, extra_inputs: tuple[str, ...], seed: int) -> None:
        self.datasets = [FeedDataset(split, extra_inputs) for split in ("val", "test")]
        self.queue = [
            (dataset, indices)
            for dataset in self.datasets
            for indices in dataset.batches(
                0, seed, token_budget=TOKEN_BUDGET // FOREIGN_BUDGET_SHARE
            )
        ]
        self.order = np.random.default_rng(seed).permutation(len(self.queue))
        self.position = 0

    def next_batch(self) -> dict[str, Tensor]:
        dataset, indices = self.queue[self.order[self.position % len(self.queue)]]
        self.position += 1
        return dataset.batch(indices)


def adversarial_loss(
    model: MatchingRanker,
    batch: dict[str, Tensor],
    foreign: ForeignFeeds,
    recipe: Recipe,
    progress: float,
) -> tuple[Tensor, Tensor]:
    """X3: ранжирующая потеря и различитель «train или val ∪ test» с обращённым градиентом, сила растёт как в DANN."""
    states = model.represent(batch)
    loss, relative = ranking_loss(model.scores(states).float(), batch, recipe.per_click)
    strength = recipe.domain_weight * (2 / (1 + math.exp(-10 * progress)) - 1)
    other = foreign.next_batch()
    own_logits = model.domain_logits(states, batch["c_mask"], strength)
    other_logits = model.domain_logits(
        model.represent(other), other["c_mask"], strength
    )
    logits = torch.cat((own_logits, other_logits)).float()
    labels = torch.cat(
        (torch.zeros_like(own_logits), torch.ones_like(other_logits))
    ).float()
    return loss + functional.binary_cross_entropy_with_logits(logits, labels), relative


def save_checkpoint(
    path: Path,
    model: MatchingRanker,
    average: MatchingRanker,
    optimizer: torch.optim.Optimizer,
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
    optimizer: torch.optim.Optimizer,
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


def build_optimizer(model: MatchingRanker, recipe: Recipe) -> torch.optim.Optimizer:
    """AdamW для всех параметров; H-B — Muon для весов линейных слоёв, кроме выхода головы скоров."""
    if not recipe.muon:
        return torch.optim.AdamW(
            model.parameters(),
            lr=recipe.peak_lr,
            betas=(0.9, recipe.adam_beta2),
            weight_decay=0.08,
            fused=True,
        )
    output = model.scores[-1]
    matrices = [
        module.weight
        for module in model.modules()
        if isinstance(module, nn.Linear) and module is not output
    ]
    chosen = {id(parameter) for parameter in matrices}
    others = [
        parameter for parameter in model.parameters() if id(parameter) not in chosen
    ]
    logger.info("Muon: матриц %d, прочих параметров %d", len(matrices), len(others))
    return Muon(matrices, others, recipe.peak_lr, (0.9, recipe.adam_beta2))


def train(run_name: str) -> None:
    """Полная сеть варианта run_name; основной прогноз — EMA шага reference_step или финал, остальные снимки рядом."""
    recipe = RECIPES[run_name]
    torch.manual_seed(recipe.seed)
    torch.set_float32_matmul_precision("high")
    folder = ROOT / "runs" / run_name
    folder.mkdir(parents=True, exist_ok=True)
    dataset = FeedDataset(
        "train", recipe.extra_inputs, recipe.teacher, recipe.statistics
    )
    foreign = (
        ForeignFeeds(recipe.extra_inputs, recipe.seed) if recipe.domain_weight else None
    )
    model = MatchingRanker(recipe).cuda()
    average = copy.deepcopy(model).requires_grad_(False)
    optimizer = build_optimizer(model, recipe)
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
                foreign,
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
    del dataset, foreign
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
    optimizer: torch.optim.Optimizer,
    folder: Path,
    epoch: int,
    cursor: int,
    step: int,
    total: int,
    recipe: Recipe,
    foreign: ForeignFeeds | None = None,
) -> int:
    start = time.monotonic()
    initial_step = step
    interval = 250
    losses = torch.zeros(2, device="cuda")
    peak_gradient = torch.zeros((), device="cuda")
    trainable = [parameter.detach() for parameter in model.parameters()]
    shadow: list[Tensor] = list(average.parameters())
    for offset in range(cursor, len(batches)):
        step += 1
        if recipe.muon:
            decay = FINAL_LR_SHARE + (1 - FINAL_LR_SHARE) * min(
                1.0, (total - step) / (MUON_DECAY_SHARE * total)
            )
        else:
            progress = max(0.0, (step - WARMUP_STEPS) / (total - WARMUP_STEPS))
            decay = (
                FINAL_LR_SHARE
                + (1 - FINAL_LR_SHARE) * (1 + math.cos(math.pi * progress)) / 2
            )
        rate = (
            optimizer.param_groups[0]["lr_scale"]
            * recipe.peak_lr
            * min(1.0, step / WARMUP_STEPS)
            * decay
        )
        for group in optimizer.param_groups:
            group["lr"] = rate
        batch = dataset.batch(batches[offset])
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if foreign is None:
                loss, relative = ranking_loss(model(batch), batch, recipe.per_click)
            else:
                loss, relative = adversarial_loss(
                    model, batch, foreign, recipe, step / total
                )
        torch.autograd.backward(loss)
        gradient = torch.nn.utils.clip_grad_norm_(
            model.parameters(), recipe.gradient_clip, error_if_nonfinite=True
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
            if step > WARMUP_STEPS and (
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
