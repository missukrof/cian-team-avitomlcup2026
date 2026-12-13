from __future__ import annotations

import torch

N_CAT = 64


def two_level_terms(s: torch.Tensor, b: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    y, cv, cat = b['tgt'], b['c_valid'], b['c_cat'].clamp(0, N_CAT - 1)
    s = s.float().masked_fill(~cv, -1e4)
    m = s.max(-1, keepdim=True).values.detach()
    e = torch.exp(s - m) * cv
    cat_sum = torch.zeros(s.shape[0], N_CAT, device=s.device, dtype=s.dtype).scatter_add_(1, cat, e)
    lse_all = m.squeeze(-1) + torch.log(e.sum(-1).clamp_min(1e-30))
    lse_cat = m + torch.log(cat_sum.clamp_min(1e-30)).gather(1, cat)
    log_cat = torch.where(cv, lse_cat - lse_all.unsqueeze(-1), torch.zeros_like(s))
    log_item = torch.where(cv, s - lse_cat, torch.zeros_like(s))
    n = y.sum(-1)
    keep = n > 0
    if not bool(keep.any()):
        z = s.sum() * 0.0
        return z, z, keep
    l_cat = -((log_cat * y).sum(-1) / n.clamp_min(1))[keep].mean()
    l_item = -((log_item * y).sum(-1) / n.clamp_min(1))[keep].mean()
    return l_cat, l_item, keep


def two_level_listwise(s: torch.Tensor, b: dict, w_cat: float = 1.0, w_item: float = 1.0) -> tuple[torch.Tensor, dict]:
    l_cat, l_item, _ = two_level_terms(s, b)
    return w_cat * l_cat + w_item * l_item, {'cat': float(l_cat.detach()), 'in': float(l_item.detach())}


def two_level_kd(
    s: torch.Tensor, lp_t: torch.Tensor, b: dict, temp: float = 1.0, w_cat: float = 1.0, w_item: float = 1.0
) -> torch.Tensor:
    cv, cat = b['c_valid'], b['c_cat'].clamp(0, N_CAT - 1)
    lt = (lp_t.float() / temp).masked_fill(~cv, -1e4)
    lt = lt - torch.logsumexp(lt, -1, keepdim=True)
    ls = (s.float() / temp).masked_fill(~cv, -1e4)
    ls = ls - torch.logsumexp(ls, -1, keepdim=True)
    pt = lt.exp() * cv

    def cat_lse(x):
        m = x.max(-1, keepdim=True).values.detach()
        e = torch.exp(x - m) * cv
        z = torch.zeros(x.shape[0], N_CAT, device=x.device, dtype=x.dtype).scatter_add_(1, cat, e)
        return m + torch.log(z.clamp_min(1e-30)).gather(1, cat)

    LT, LS = cat_lse(lt), cat_lse(ls)
    kl_cat = (pt * torch.where(cv, LT - LS, torch.zeros_like(ls))).sum(-1)
    kl_item = (pt * torch.where(cv, (lt - LT) - (ls - LS), torch.zeros_like(ls))).sum(-1)
    return temp * temp * (w_cat * kl_cat + w_item * kl_item).mean()
