from __future__ import annotations

import torch
import torch.nn.functional as F

from recipes_0400.r1_unified_fusion.model_fusion import NEG


def listwise_kd_loss(
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    valid: torch.Tensor,
    temp: float = 1.2,
) -> torch.Tensor:
    """Temperature-scaled listwise KL divergence T^2 * KL(p_teacher || p_student) per feed."""
    t_val = float(temp)
    s = (student_scores.float() / t_val).masked_fill(~valid, NEG)
    t = (teacher_scores.float() / t_val).masked_fill(~valid, NEG)
    has_2 = valid.float().sum(dim=1) >= 2.0
    if not has_2.any():
        return student_scores.sum() * 0.0
    p_t = F.softmax(t, dim=1) * valid.float()
    log_p_t = F.log_softmax(t, dim=1).masked_fill(~valid, 0.0)
    log_p_s = F.log_softmax(s, dim=1).masked_fill(~valid, 0.0)
    kl = (p_t * (log_p_t - log_p_s)).sum(dim=1) * (t_val * t_val)
    return (kl * has_2.float()).sum() / has_2.float().sum().clamp_min(1.0)
