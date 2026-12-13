from __future__ import annotations

import torch
import torch.nn.functional as F

MHM_DEFAULTS = {'mhm_weight': 0.0, 'mhm_rate': 0.15}
MHM_MAX_TOKENS = 4096


def mhm_hparams(settings: dict | None) -> dict:
    """Validated {mhm_weight, mhm_rate}; None / {} / weight 0 = no MHM."""
    settings = settings or {}
    extra = set(settings) - set(MHM_DEFAULTS)
    if extra:
        raise ValueError(f'unknown MHM keys: {sorted(extra)}')
    s = {k: float(settings.get(k, v)) for k, v in MHM_DEFAULTS.items()}
    if s['mhm_weight'] < 0:
        raise ValueError(f'mhm_weight must be >= 0, got {s["mhm_weight"]}')
    if not 0.0 < s['mhm_rate'] < 1.0:
        raise ValueError(f'mhm_rate must be in (0, 1), got {s["mhm_rate"]}')
    return s


def sample_history_mask(valid: torch.Tensor, rate: float, max_tokens: int = MHM_MAX_TOKENS) -> torch.Tensor:
    mask = (torch.rand(valid.shape, device=valid.device) < rate) & valid
    k = int(mask.sum())
    if k > max_tokens:
        idx = mask.nonzero(as_tuple=False)
        keep = idx[torch.randperm(k, device=valid.device)[:max_tokens]]
        mask = torch.zeros_like(mask)
        mask[keep[:, 0], keep[:, 1]] = True
    return mask


def masked_item_infonce(
    pred: torch.Tensor, target: torch.Tensor, tok: torch.Tensor, log_tau: torch.Tensor
) -> torch.Tensor:
    if pred.shape[0] == 0:
        return pred.sum() * 0.0
    q = F.normalize(pred.float(), dim=-1)
    t = F.normalize(target.float(), dim=-1)
    logits = q @ t.T / log_tau.float().exp()
    same = tok[:, None] == tok[None, :]
    same.fill_diagonal_(False)
    logits = logits.masked_fill(same, float('-inf'))
    return F.cross_entropy(logits, torch.arange(len(q), device=q.device))


__all__ = ['MHM_DEFAULTS', 'MHM_MAX_TOKENS', 'masked_item_infonce', 'mhm_hparams', 'sample_history_mask']
