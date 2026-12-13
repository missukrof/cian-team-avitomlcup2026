from __future__ import annotations

import torch
from torch.nn import functional as F


def privileged_kd(teacher, student, valid):
    use = valid.sum(1) >= 2
    if not bool(use.any()):
        return student.float().sum() * 0.0
    t = teacher.detach().float().masked_fill(~valid, -torch.inf)
    s = student.float().masked_fill(~valid, -torch.inf)
    log_p = F.log_softmax(t, dim=1)
    log_q = F.log_softmax(s, dim=1)
    kl = torch.where(valid, log_p.exp() * (log_p - log_q), torch.zeros_like(log_p)).sum(1)
    return (kl * use).sum() / use.sum()
