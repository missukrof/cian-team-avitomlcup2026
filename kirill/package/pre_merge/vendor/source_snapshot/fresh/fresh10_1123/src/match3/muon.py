"""H-B: Muon для весов линейных слоёв и AdamW для остальных параметров в одном оптимизаторе.

Шаг матрицы — ортогонализированный импульс Нестерова, масштаб 0.2·√max(строк, столбцов) выравнивает его с шагом AdamW,
поэтому lr и weight decay общие для обеих групп (рецепт Moonlight).
"""

import math
from collections import defaultdict
from collections.abc import Sequence

import torch
from torch import Tensor


NEWTON_SCHULZ_STEPS = 5
NEWTON_SCHULZ = (3.4445, -4.7750, 2.0315)
MOMENTUM = 0.95
SHAPE_MATCH = 0.2
EPSILON = 1e-8


def orthogonalize(matrices: Tensor) -> Tensor:
    """Приближённая ортогонализация пачки матриц [n, строки, столбцы] итерациями Ньютона — Шульца в bfloat16."""
    linear, cubic, quintic = NEWTON_SCHULZ
    tall = matrices.shape[-2] > matrices.shape[-1]
    values = matrices.bfloat16().mT if tall else matrices.bfloat16()
    values = values / (values.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(NEWTON_SCHULZ_STEPS):
        gram = values @ values.mT
        values = linear * values + (cubic * gram + quintic * gram @ gram) @ values
    return (values.mT if tall else values).float()


class Muon(torch.optim.Optimizer):
    """Группа 0 — матрицы под Muon, группа 1 — прочие параметры под AdamW; lr и weight decay у групп общие."""

    def __init__(
        self,
        matrices: Sequence[Tensor],
        others: Sequence[Tensor],
        lr: float,
        betas: tuple[float, float],
    ) -> None:
        groups = [{"params": matrices, "muon": True}, {"params": others, "muon": False}]
        super().__init__(
            groups, {"lr": lr, "betas": betas, "weight_decay": 0.08, "step": 0}
        )

    @torch.no_grad()
    def step(self, closure: None = None) -> None:  # type: ignore[override]
        for group in self.param_groups:
            params = [
                parameter for parameter in group["params"] if parameter.grad is not None
            ]
            grads = [
                parameter.grad
                for parameter in group["params"]
                if parameter.grad is not None
            ]
            group["step"] += 1
            if not params:
                continue
            torch._foreach_mul_(params, 1 - group["lr"] * group["weight_decay"])
            if group["muon"]:
                self.muon_step(params, grads, group["lr"])
            else:
                self.adam_step(params, grads, group)

    def muon_step(self, params: list[Tensor], grads: list[Tensor], lr: float) -> None:
        """Импульс Нестерова, ортогонализация пачками матриц одной формы, шаг с поправкой на форму."""
        momenta = [
            self.state[parameter].setdefault("momentum", torch.zeros_like(parameter))
            for parameter in params
        ]
        torch._foreach_lerp_(momenta, grads, 1 - MOMENTUM)
        updates = torch._foreach_lerp(grads, momenta, MOMENTUM)
        by_shape: dict[torch.Size, list[int]] = defaultdict(list)
        for index, parameter in enumerate(params):
            by_shape[parameter.shape].append(index)
        for shape, indices in by_shape.items():
            orthogonal = orthogonalize(
                torch.stack([updates[index] for index in indices])
            )
            scale = SHAPE_MATCH * math.sqrt(max(shape))
            torch._foreach_add_(
                [params[index] for index in indices],
                list(orthogonal.unbind()),
                alpha=-lr * scale,
            )

    def adam_step(self, params: list[Tensor], grads: list[Tensor], group: dict) -> None:
        first = [
            self.state[parameter].setdefault("first", torch.zeros_like(parameter))
            for parameter in params
        ]
        second = [
            self.state[parameter].setdefault("second", torch.zeros_like(parameter))
            for parameter in params
        ]
        first_beta, second_beta = group["betas"]
        torch._foreach_lerp_(first, grads, 1 - first_beta)
        torch._foreach_mul_(second, second_beta)
        torch._foreach_addcmul_(second, grads, grads, 1 - second_beta)
        denominators = torch._foreach_sqrt(second)
        torch._foreach_div_(denominators, math.sqrt(1 - second_beta ** group["step"]))
        torch._foreach_add_(denominators, EPSILON)
        torch._foreach_addcdiv_(
            params,
            first,
            denominators,
            -group["lr"] / (1 - first_beta ** group["step"]),
        )
