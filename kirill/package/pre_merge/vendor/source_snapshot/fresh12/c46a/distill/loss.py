"""Согласование распределений учителя и ученика внутри ленты."""

import torch
from torch.nn import functional


def distillation_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    mask: torch.Tensor,
    bias: torch.Tensor | None,
    temperature: float,
    heads: str,
    position_weight: float,
) -> torch.Tensor:
    """KL учителя к ученику. Априор клика добавляется к обеим головам клика до деления на температуру."""
    loss = student.new_zeros((), dtype=torch.float32)
    for index, head in enumerate(("click", "position")):
        if heads not in (head, "both"):
            continue
        student_logits = student[..., index].float()
        teacher_logits = teacher[..., index].float()
        if head == "click" and bias is not None:
            student_logits = student_logits + bias
            teacher_logits = teacher_logits + bias
        student_log = functional.log_softmax(
            (student_logits / temperature).masked_fill(~mask, -1e4), dim=1
        )
        teacher_log = functional.log_softmax(
            (teacher_logits / temperature).masked_fill(~mask, -1e4), dim=1
        )
        divergence = (teacher_log.exp() * (teacher_log - student_log)).sum(dim=1).mean()
        weight = position_weight if head == "position" else 1.0
        loss = loss + weight * temperature**2 * divergence
    return loss
