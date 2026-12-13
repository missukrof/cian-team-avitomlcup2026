"""Обучение ранкера по полным лентам и запись прогнозов в исходном порядке кандидатов."""

import copy
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from dataset import FeedDataset
from model import MatchingRanker
from settings import EPOCHS, EXTRA_INPUTS, ROOT, SEED, TOKEN_BUDGET
from torch import Tensor
from validation import evaluate


logger = logging.getLogger(__name__)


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


@torch.no_grad()
def probe(model: MatchingRanker, dataset: FeedDataset) -> float:
    model.eval()
    # Фиксированная группа train с близкой длиной даёт сопоставимый лосс.
    indices = np.flatnonzero((dataset.length >= 64) & (dataset.length < 96))[-256:]
    values = []
    for part in np.array_split(indices, 8):
        batch = dataset.batch(part)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            values.append(ranking_loss(model(batch), batch)[1].item())
    model.train()
    return float(np.mean(values))


def training_folder(mode: str, variants: list[str], development: bool) -> Path:
    variant = "_".join(sorted(variants)) or "base"
    names = {
        "full": "h702_match",
        "smoke": "h702_smoke",
        "dev": f"h702_dev_{variant}",
        "full2": "h702_match4" if set(variants) & EXTRA_INPUTS else "h702_match2",
    }
    folder = ROOT / "runs" / names[mode]
    folder.mkdir(parents=True, exist_ok=True)
    if mode == "full2" or development:
        recipe = folder / "variant.txt"
        if recipe.exists() and recipe.read_text().strip() != variant:
            raise ValueError("В каталоге прогона уже записана другая конфигурация")
        recipe.write_text(variant + "\n")
    return folder


def train(mode: str, variants: list[str]) -> None:
    unknown = (
        set(variants) - {"deep", "history", "multigap", "retrieval"} - EXTRA_INPUTS
    )
    if mode not in {"smoke", "full", "full2", "dev"} or unknown:
        raise ValueError(f"Неизвестная конфигурация {mode} {variants}")
    if variants and mode in {"smoke", "full"}:
        raise ValueError("Для v1 задана исходная архитектура")
    smoke = mode == "smoke"
    development = mode == "dev"
    multigap = "multigap" in variants
    extra_inputs = tuple(sorted(set(variants) & EXTRA_INPUTS))
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    if smoke or development:
        torch.cuda.set_per_process_memory_fraction(0.18)
    folder = training_folder(mode, variants, development)
    limit = 32_768 if smoke else 131_072 if development else None
    dataset = FeedDataset("train", limit, multigap=multigap, extra_inputs=extra_inputs)
    model = MatchingRanker(
        deep="deep" in variants,
        history_attention="history" in variants,
        retrieval="retrieval" in variants,
        extra_inputs=extra_inputs,
    ).cuda()
    average = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0004, weight_decay=0.08, fused=True
    )
    epoch_start, cursor, step = restore(folder / "last.pt", model, average, optimizer)
    budget = 8192 if smoke else 32_768 if development else TOKEN_BUDGET
    epochs = 1 if smoke else 2 if development else EPOCHS
    steps_per_epoch = len(dataset.batches(0, budget))
    total = 240 if smoke else epochs * steps_per_epoch
    logger.info(
        "mode=%s variant=%s seed=%d feeds=%d batches/epoch=%d steps=%d",
        mode,
        "_".join(sorted(variants)) or "base",
        SEED,
        len(dataset.length),
        steps_per_epoch,
        total,
    )
    if smoke:
        logger.info("probe_before=%.6f", probe(model, dataset))
    evaluation_period = 1000 if development else 5000
    if step and step < total and step % evaluation_period == 0:
        evaluate(model, average, "val", budget, step, multigap=multigap)
    for epoch in range(epoch_start, epochs):
        if step >= total:
            break
        batches = dataset.batches(epoch, budget)
        dataset.check_coverage(batches)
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
            smoke,
            multigap=multigap,
            development=development,
        )
        cursor = 0
    if step != total:
        raise ValueError(f"Неполное число шагов {step} из {total}")
    if smoke:
        logger.info("probe_after=%.6f", probe(model, dataset))
    del dataset
    torch.cuda.empty_cache()
    splits = ("val",) if development and variants else ("val", "test")
    for split in splits:
        evaluate(
            model,
            average,
            split,
            budget,
            step,
            folder,
            "smoke" if smoke else "ema",
            multigap,
        )
    logger.info("peak_reserved_MiB=%d", torch.cuda.max_memory_reserved() // 2**20)
    logger.info(
        {
            "full": "H702_FULL_DONE",
            "full2": "H702_V2_DONE",
            "dev": "H702_DEV_DONE",
            "smoke": "H702_SMOKE_DONE",
        }[mode]
    )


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
    smoke: bool,
    multigap: bool = False,
    development: bool = False,
    warmup_steps: int | None = None,
) -> int:
    start = time.monotonic()
    initial_step = step
    warmup = warmup_steps or (30 if smoke else 150 if development else 4000)
    interval = 40 if smoke else 250
    losses = torch.zeros(2, device="cuda")
    trainable = [parameter.detach() for parameter in model.parameters()]
    shadow: list[Tensor] = list(average.parameters())
    for offset in range(cursor, len(batches)):
        step += 1
        progress = max(0.0, (step - warmup) / (total - warmup))
        rate = (
            0.0004
            * min(1.0, step / warmup)
            * (0.15 + 0.85 * (1 + math.cos(math.pi * progress)) / 2)
        )
        optimizer.param_groups[0]["lr"] = rate
        batch = dataset.batch(batches[offset])
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, relative = ranking_loss(model(batch), batch)
        torch.autograd.backward(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        torch._foreach_lerp_(shadow, trainable, max(0.0005, 1 / min(step, 2000)))
        losses += torch.stack((loss.detach(), relative.detach()))
        if step % interval == 0:
            scale = min(interval, step - initial_step)
            logger.info(
                "step=%d loss=%.5f relative=%.5f sec/step=%.4f reserved_MiB=%d",
                step,
                losses[0].item() / scale,
                losses[1].item() / scale,
                (time.monotonic() - start) / (step - initial_step),
                torch.cuda.max_memory_reserved() // 2**20,
            )
            losses.zero_()
        if step % 1000 == 0 or step == total or (smoke and step == 120):
            save_checkpoint(
                folder / "last.pt", model, average, optimizer, epoch, offset + 1, step
            )
            if smoke and step == 120:
                restore(folder / "last.pt", model, average, optimizer)
        if step % (1000 if development else 5000) == 0 and step < total:
            evaluate(
                model,
                average,
                "val",
                32_768 if development else TOKEN_BUDGET,
                step,
                multigap=multigap,
            )
        if step == total:
            break
    return step


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    train(sys.argv[1] if len(sys.argv) > 1 else "full", sys.argv[2:])
