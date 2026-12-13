"""Б10: шаги конвейера ranker на L4 — train держится в памяти CPU, батчи собираются на CPU и уходят на GPU.

Их загрузчик кладёт весь train на GPU (36.8 ГБ при 34 входах), у L4 23 ГБ. Здесь `load_split` для train отдаёт
разбиение в памяти CPU: `gather` строит батч на CPU и переносит его на GPU, оценки и потери считаются на GPU, как у
них. Входы train собираются в заранее выделенную матрицу float16 без второй копии. val и test — на GPU без изменений.
Энкодера траекторий у нас нет: дообучение на val (`07_finetune.py`) и сборка его доп. входов (`02_build_features.py
extras`) берут 31 доп. вход из 42, без `pre_*`. Цикл шагов `04_train_member.py` — с промежуточным чекпойнтом
(`hv_resume.py`): прерванный прогон продолжается с него.
Первый аргумент — их скрипт (`02_build_features.py`, `04_train_member.py`, `05_build_teacher.py`, `07_finetune.py`),
остальные передаются ему.

Запуск на хабе:
AVITO_PATHS=work/fresh12_1126/ranker/l4/paths_l4.toml PYTHONPATH=work/fresh12_1126/ranker/code \
    work/fresh12_1126/ranker/env/bin/python work/fresh12_1126/ranker/l4/hv_l4.py \
    work/fresh12_1126/ranker/code/scripts/04_train_member.py RECIPE --seed 951 --member NAME
"""

import dataclasses
import runpy
import sys

import hv_resume
import numpy as np
import torch
from avito_ranker import threads
from avito_ranker.data import loader
from avito_ranker.features import finetune_extras, names
from avito_ranker.features.store import load_input
from avito_ranker.model.batch import Batch
from avito_ranker.model.config import MAX_HISTORY
from avito_ranker.model.inputs import InputView
from avito_ranker.training import finetune, teacher, train


HOST = torch.device("cpu")
CPU_THREADS = 12
NO_ENCODER_EXTRAS = tuple(
    name for name in names.FINETUNE_EXTRAS if not name.startswith("pre_")
)


@dataclasses.dataclass
class HostSplit(loader.SplitTensors):
    """Разбиение в памяти CPU: `device` — GPU для оценок и потерь, батч собирается на CPU."""

    target: torch.device = dataclasses.field(
        default_factory=lambda: torch.device("cuda")
    )

    def gather(self, feed_ids: np.ndarray, with_positions: bool = False) -> Batch:
        """Батч их `gather`, собранный на CPU и перенесённый на GPU."""
        self.device = HOST
        try:
            batch = super().gather(feed_ids, with_positions)
        finally:
            self.device = self.target
        moved = {}
        for field in dataclasses.fields(batch):
            value = getattr(batch, field.name)
            moved[field.name] = (
                value.to(self.target, non_blocking=True)
                if torch.is_tensor(value)
                else value
            )
        return Batch(**moved)

    def set_domain_mix(self, random_order_probability: np.ndarray) -> None:
        """Веса доменов ленты, как у них (прод 1 − p, случайный порядок p, дообучение 0), на CPU."""
        probability = torch.from_numpy(
            np.asarray(random_order_probability, dtype=np.float32)
        )
        self.domain_mix = torch.stack(
            [1 - probability, probability, torch.zeros_like(probability)], 1
        )


def host_inputs(split: str, view: InputView, device: torch.device) -> torch.Tensor:
    """Входы вида в float16 по столбцу в заранее выделенной матрице: без второй копии всей матрицы."""
    first = view.columns[0]
    column = first.scale(load_input(split, first.file, mmap=False))
    inputs = torch.empty(
        (len(column), len(view.columns)), dtype=torch.float16, device=device
    )
    inputs[:, 0] = torch.from_numpy(column)
    for index, spec in enumerate(view.columns[1:], start=1):
        inputs[:, index] = torch.from_numpy(
            spec.scale(load_input(split, spec.file, mmap=False))
        )
    return inputs


def load_split_l4(
    split: str,
    view: InputView | str,
    device: str | torch.device = "cuda",
    max_history: int = MAX_HISTORY,
) -> loader.SplitTensors:
    """train — в памяти CPU (`HostSplit`), val и test — их загрузкой на GPU."""
    if split != "train":
        return original_load_split(split, view, device, max_history)
    target = torch.device(device)
    host = original_load_split(split, view, HOST, max_history)
    values = {
        field.name: getattr(host, field.name) for field in dataclasses.fields(host)
    }
    values["device"] = target
    return HostSplit(**values, target=target)


def finetune_splits_no_encoder(
    view: InputView, device: str | torch.device = "cuda"
) -> tuple[loader.SplitTensors, loader.SplitTensors]:
    """val и test для дообучения с доп. входами без энкодера траекторий."""
    return original_finetune_splits(view, device, NO_ENCODER_EXTRAS)


def no_encoder_columns(split: str) -> dict[str, np.ndarray]:
    """Доп. входов энкодера нет."""
    return {}


def threads_from_environment(count: int, openblas_threads: int | None = None) -> None:
    """Потоки polars, numba и OpenBLAS заданы переменными окружения запуска: эти модули загружены до скрипта."""


original_load_split = loader.load_split
original_finetune_splits = finetune.load_finetune_splits


def main() -> None:
    torch.set_num_threads(CPU_THREADS)
    loader._inputs_on_device = host_inputs
    train.load_split = load_split_l4
    teacher.load_split = load_split_l4
    names.FINETUNE_EXTRAS = NO_ENCODER_EXTRAS
    finetune_extras.FINETUNE_EXTRAS = NO_ENCODER_EXTRAS
    finetune_extras.encoder_columns = no_encoder_columns
    finetune.load_finetune_splits = finetune_splits_no_encoder
    threads.limit_threads = threads_from_environment
    script, *arguments = sys.argv[1:]
    sys.argv = [script, *arguments]
    resume = hv_resume.patch(sys.argv)
    runpy.run_path(script, run_name="__main__")
    if resume is not None:
        resume.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
