"""Б10: обучение сети ranker с промежуточным чекпойнтом — прогон, прерванный переездом пода, продолжается с него.

Их цикл шагов (`avito_ranker.training.train._run_steps`) сохраняет сеть только в конце. Здесь тот же цикл раз в 10 минут
пишет `checkpoints/resume_ИМЯ.pt`: веса, оптимизаторы, шаг, генераторы случайных чисел и батчей исследования. При
запуске с тем же именем цикл продолжает с сохранённого шага; после успешного конца скрипта файл удаляется.
Первый аргумент — `04_train_member.py`, остальные передаются ему; `l4/hv_l4.py` подключает то же через `patch`.

Запуск на хабе:
AVITO_PATHS=work/fresh12_1126/ranker/l4/paths_l4.toml PYTHONPATH=work/fresh12_1126/ranker/code \
    work/fresh12_1126/ranker/env/bin/python work/fresh12_1126/ranker/l4/hv_resume.py \
    work/fresh12_1126/ranker/code/scripts/04_train_member.py RECIPE --seed 991 --member NAME
"""

import copy
import math
import runpy
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from avito_ranker.paths import path
from avito_ranker.training import train


SAVE_EVERY_SECONDS = 600


def resume_file(member: str) -> Path:
    """Путь промежуточного чекпойнта рядом с итоговым чекпойнтом сети."""
    return (
        train.RunFiles.under(path("outputs.runs"), member).checkpoint.parent
        / f"resume_{member}.pt"
    )


def save_state(file: Path, run: Any, next_step: int, progress: dict[str, Any]) -> None:
    """Атомарная запись состояния цикла после шага next_step − 1."""
    explorer = run.explorer
    state = {
        "next_step": next_step,
        "model": run.model.state_dict(),
        "optimizers": [optimizer.state_dict() for optimizer in run.optimizers],
        "explorer": {
            "rng": explorer.rng.bit_generator.state,
            "plan": explorer.plan,
            "position": explorer.position,
            "used": explorer.used,
        },
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        **progress,
    }
    temporary = file.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(file)


def load_state(file: Path, run: Any) -> dict[str, Any]:
    """Веса, оптимизаторы и генераторы из промежуточного чекпойнта; возвращает шаг и накопленные величины цикла."""
    state = torch.load(file, map_location="cpu", weights_only=False)
    run.model.load_state_dict(state["model"])
    for optimizer, optimizer_state in zip(
        run.optimizers, state["optimizers"], strict=True
    ):
        optimizer.load_state_dict(optimizer_state)
    run.explorer.rng.bit_generator.state = state["explorer"]["rng"]
    run.explorer.plan = state["explorer"]["plan"]
    run.explorer.position = state["explorer"]["position"]
    run.explorer.used = state["explorer"]["used"]
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state


def train_step(run: Any, recipe: Any, step: int) -> torch.Tensor:
    """Один шаг их цикла: темп, батч (в остывании — иногда батч исследования), потеря, шаг оптимизаторов."""
    schedule = run.schedule
    batch_feeds = run.plan.plan[step]
    train.set_learning_rate(run.optimizers, schedule.learning_rate(step))
    if schedule.in_cooldown(step) and run.explorer.replaces():
        batch_feeds = run.explorer.next()
    batch = run.train.gather(batch_feeds, with_positions=True)
    weight = train.position_weight(
        schedule, step, recipe.position_weight, recipe.position_weight_end
    )
    loss = train.training_loss(
        run.model, batch, recipe, run.teacher, run.exploration, weight
    )
    for optimizer in run.optimizers:
        optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(run.model.parameters(), train.GRADIENT_CLIP)
    for optimizer in run.optimizers:
        optimizer.step()
    return loss


def evaluate(
    run: Any,
    recipe: Any,
    step: int,
    mean_loss: float,
    minutes: float,
    progress: dict[str, Any],
) -> str:
    """Оценка на val и отложенных лентах как у них; лучший шаг по отложенным — в progress; строка лога."""
    holdout = run.plan.holdout
    _, val_score = train.validation_ndcg(run.model, run.val)
    held = (
        train.holdout_ndcg(run.model, run.train, holdout, run.holdout_rows)
        if holdout is not None
        else math.nan
    )
    if (
        holdout is not None
        and step + 1 >= recipe.select_from_step
        and held > progress["best_score"]
    ):
        progress.update(
            best_score=held,
            best_state=copy.deepcopy(run.model.state_dict()),
            kept_step=step + 1,
        )
    return (
        f"step {step + 1}/{run.plan.total} loss {mean_loss:.4f} val_ndcg {val_score:.5f} holdout_ndcg {held:.5f} "
        f"lr {run.schedule.learning_rate(step):.2e} {minutes:.1f} min, exploration batches so far {run.explorer.used}"
    )


def resumable_steps(member: str) -> Any:
    """Их `_run_steps` с промежуточным чекпойнтом resume_ИМЯ.pt."""

    def run_steps(
        run: Any, recipe: Any, log: Any
    ) -> tuple[Any, np.ndarray, dict[str, Any]]:
        total, file = run.plan.total, resume_file(member)
        progress: dict[str, Any] = {
            "best_score": -math.inf,
            "best_state": None,
            "kept_step": total,
            "minutes": 0.0,
        }
        start_step, loss_sum, loss_n = 0, 0.0, 0
        if file.exists():
            state = load_state(file, run)
            start_step, loss_sum, loss_n = (
                state["next_step"],
                state["loss_sum"],
                state["loss_n"],
            )
            progress = {key: state[key] for key in progress}
            log(
                f"resumed from {file.name} at step {start_step}/{total}, {progress['minutes']:.1f} min before"
            )
        started = saved = time.time()
        run.model.train()
        for step in range(start_step, total):
            loss = train_step(run, recipe, step)
            if step % train.LOSS_SAMPLE_EVERY == 0:
                loss_sum, loss_n = loss_sum + loss.item(), loss_n + 1
            minutes = progress["minutes"] + (time.time() - started) / 60
            if (step + 1) % recipe.eval_every == 0 or step == total - 1:
                log(
                    evaluate(
                        run,
                        recipe,
                        step,
                        loss_sum / loss_n if loss_n else math.nan,
                        minutes,
                        progress,
                    )
                )
                loss_sum, loss_n = 0.0, 0
            if time.time() - saved > SAVE_EVERY_SECONDS and step < total - 1:
                loop_state = {
                    **progress,
                    "minutes": minutes,
                    "loss_sum": loss_sum,
                    "loss_n": loss_n,
                }
                save_state(file, run, step + 1, loop_state)
                log(f"saved {file.name} at step {step + 1}/{total}")
                saved = time.time()
        if progress["best_state"] is not None:
            run.model.load_state_dict(progress["best_state"])
        val_scores, val_score = train.validation_ndcg(run.model, run.val)
        summary = {
            "kept_step": progress["kept_step"],
            "total_steps": total,
            "train_minutes": round(
                progress["minutes"] + (time.time() - started) / 60, 1
            ),
            "val_ndcg": val_score,
            "holdout_ndcg": None
            if run.plan.holdout is None
            else progress["best_score"],
        }
        return run.model, val_scores, summary

    return run_steps


def patch(arguments: list[str]) -> Path | None:
    """Для 04_train_member.py подменяет цикл шагов на цикл с промежуточным чекпойнтом; возвращает путь чекпойнта."""
    if not arguments[0].endswith("04_train_member.py"):
        return None
    member = arguments[arguments.index("--member") + 1]
    train._run_steps = resumable_steps(member)
    return resume_file(member)


def main() -> None:
    script, *arguments = sys.argv[1:]
    sys.argv = [script, *arguments]
    file = patch(sys.argv)
    runpy.run_path(script, run_name="__main__")
    if file is not None:
        file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
