from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

RC_DEFAULTS = {
    'rc_weight': 0.0,
    'rc_kmax': 4,
    'rc_min_len': 32,
    'rc_targets': 2,
    'rc_neg_shown': 8,
    'rc_neg_engaged': 7,
    'rc_dup_cos': 0.98,
    'rc_frac': 0.5,
    'rc_extra_every': 0,
    'rc_off_frac': 0.0,
}
RC_SEED = 271_829
MIN_NEGS = 4


PW_DEFAULTS = {'pw_steps': 0, 'pw_extra_every': 2, 'pw_lr': 0.0, 'pw_frac': 1.0}
PW_SEED = 86_028_121


def rc_hparams(rc: dict | None) -> dict:
    out = {**RC_DEFAULTS, **(rc or {})}
    unknown = set(out) - set(RC_DEFAULTS)
    if unknown:
        raise ValueError(f'unknown recent-objective keys: {sorted(unknown)}')
    if (
        out['rc_weight'] < 0
        or out['rc_kmax'] < 1
        or out['rc_min_len'] < out['rc_kmax'] + 8
        or out['rc_targets'] < 1
        or out['rc_neg_shown'] < 0
        or out['rc_neg_engaged'] < 0
        or out['rc_neg_shown'] + out['rc_neg_engaged'] < MIN_NEGS
        or not 0 < out['rc_dup_cos'] <= 1
        or not 0 < out['rc_frac'] <= 1
        or out['rc_extra_every'] < 0
        or not 0 <= out['rc_off_frac'] < 1
    ):
        raise ValueError(f'bad recent-objective settings: {out}')
    return out


def pw_hparams(pw: dict | None) -> dict:
    """validated warm-up settings: pw_steps (0 = off), pw_extra_every (0 = train batches only), pw_lr (0 = the run's lr), pw_frac (share
    of a batch's rows in the objective - 1: the objective is the only loss of the phase)"""
    out = {**PW_DEFAULTS, **(pw or {})}
    unknown = set(out) - set(PW_DEFAULTS)
    if unknown:
        raise ValueError(f'unknown warm-up keys: {sorted(unknown)}')
    if out['pw_steps'] < 0 or out['pw_extra_every'] < 0 or out['pw_lr'] < 0 or not 0 < out['pw_frac'] <= 1:
        raise ValueError(f'bad warm-up settings: {out}')
    return out


class RecentHead(nn.Module):
    """token norm of the scored items + MLP([state, token]) -> score; initialised from its own generator (global RNG untouched)"""

    def __init__(self, d: int, seed: int = RC_SEED):
        super().__init__()
        state = torch.random.get_rng_state()
        self.norm = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        torch.random.set_rng_state(state)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for lin in (self.mlp[0], self.mlp[2]):
                bound = 1.0 / lin.in_features**0.5
                lin.weight.copy_(torch.rand(lin.weight.shape, generator=g) * (2 * bound) - bound)
                lin.bias.zero_()


def sample_targets(
    h_valid: torch.Tensor, h_tok: torch.Tensor, kmax: int, min_len: int, max_targets: int, gen: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-aligned histories [B, L] (column L-1 = newest). Per row with >= min_len events: span k ~ U{1..kmax} of the newest events
    is cut; targets = span events whose item is absent from the kept history (novel), one per item (its newest event), at most
    max_targets, random. Returns (k [B] long, target columns [B, T] long, target valid [B, T] bool)."""
    B, L = h_valid.shape
    dev = h_valid.device
    n = h_valid.sum(1)
    k = torch.randint(1, kmax + 1, (B,), generator=gen, device=dev)
    k = torch.where(n >= min_len, k, torch.zeros_like(k))
    cols = torch.arange(L, device=dev)
    span = (cols[None] >= L - k[:, None]) & h_valid
    kept = h_valid & ~span
    W = min(kmax, L)
    tail = h_tok[:, L - W :]
    in_kept = ((tail[:, :, None] == h_tok[:, None, :]) & kept[:, None, :]).any(-1)
    later_same = (
        (tail[:, :, None] == tail[:, None, :])
        & span[:, L - W :][:, None, :]
        & (torch.arange(W, device=dev)[None, None, :] > torch.arange(W, device=dev)[None, :, None])
    )
    cand = span[:, L - W :] & ~in_kept & ~later_same.any(-1)
    pri = torch.rand(B, W, generator=gen, device=dev).masked_fill(~cand, -1.0)
    T = min(max_targets, W)
    top, idx = pri.topk(T, dim=1)
    return k, idx + (L - W), top >= 0


def shift_history(b: dict, k: torch.Tensor) -> dict:
    """the history with its newest k[i] events cut and the rest moved right by k[i] (the newest kept event in column L-1, as in a real
    window): h_e, h_type, h_source, h_cat, h_valid"""
    B, L = b['h_valid'].shape
    src = torch.arange(L, device=k.device)[None] - k[:, None]
    ok = src >= 0
    s = src.clamp(min=0)
    out = {
        'h_valid': torch.gather(b['h_valid'], 1, s) & ok,
        'h_e': torch.gather(b['h_e'], 1, s.unsqueeze(-1).expand(-1, -1, b['h_e'].shape[-1])),
    }
    out['h_e'] = out['h_e'] * out['h_valid'].unsqueeze(-1).to(out['h_e'].dtype)
    for c in ('h_type', 'h_source', 'h_cat'):
        out[c] = torch.where(out['h_valid'], torch.gather(b[c], 1, s), torch.zeros_like(b[c]))
    return out


def sample_from_pool(
    t_e: torch.Tensor,
    t_cat: torch.Tensor,
    t_row: torch.Tensor,
    p_e: torch.Tensor,
    p_cat: torch.Tensor,
    p_row: torch.Tensor,
    m: int,
    dup_cos: float,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """m pool items per target of the target's category, from other batch rows, not near-duplicates of the target (cos < dup_cos), drawn
    without replacement. Returns (pool indices [N, m], valid [N, m])."""
    N, P = len(t_e), len(p_e)
    if m == 0 or N == 0 or P == 0:
        return torch.zeros(N, m, dtype=torch.long, device=t_e.device), torch.zeros(
            N, m, dtype=torch.bool, device=t_e.device
        )
    ok = (t_cat[:, None] == p_cat[None]) & (t_row[:, None] != p_row[None])
    ok = ok & ((F.normalize(t_e.float(), dim=-1) @ F.normalize(p_e.float(), dim=-1).T) < dup_cos)
    pri = torch.rand(N, P, generator=gen, device=t_e.device).masked_fill(~ok, -1.0)
    mm = min(m, P)
    top, idx = pri.topk(mm, dim=1)
    if mm < m:
        idx = torch.cat([idx, idx.new_zeros(N, m - mm)], 1)
        top = torch.cat([top, top.new_full((N, m - mm), -1.0)], 1)
    return idx, top >= 0


def recent_objective(model, b: dict, hp: dict, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """(mean cross-entropy of each target against its negatives, number of targets) on batch b (any split; no labels read). A share
    rc_frac of the batch rows takes part. Keeps the graph with a zero loss when no target qualifies."""
    if getattr(model, 'rc_head', None) is None:
        raise ValueError('recent objective: the model was built without rc')
    dev = b['h_valid'].device
    B = b['h_valid'].shape[0]
    part = torch.rand(B, generator=gen, device=dev) < hp['rc_frac']
    k, tcol, tval = sample_targets(b['h_valid'], b['h_tok'], hp['rc_kmax'], hp['rc_min_len'], hp['rc_targets'], gen)
    tval = tval & part[:, None]
    T = tcol.shape[1]
    rows = torch.arange(B, device=dev)[:, None].expand(-1, T)
    sb, slot = rows[tval], torch.arange(T, device=dev)[None].expand(B, -1)[tval]
    tc = tcol[tval]
    t_e, t_cat = b['h_e'][sb, tc], b['h_cat'][sb, tc]

    L = b['h_valid'].shape[1]
    kept = b['h_valid'][sb] & (torch.arange(L, device=dev)[None] < (L - k[sb])[:, None])
    cos = torch.einsum('nd,nld->nl', F.normalize(t_e.float(), dim=-1), F.normalize(b['h_e'][sb].float(), dim=-1))
    fresh = ~((cos >= hp['rc_dup_cos']) & kept).any(1)
    sb, slot, t_e, t_cat = sb[fresh], slot[fresh], t_e[fresh], t_cat[fresh]

    cv = b['valid']
    c_row = torch.arange(B, device=dev)[:, None].expand_as(cv)[cv]
    s_idx, s_ok = sample_from_pool(
        t_e, t_cat, sb, b['item_e'][cv], b['cat'][cv], c_row, hp['rc_neg_shown'], hp['rc_dup_cos'], gen
    )
    s_e = b['item_e'][cv][s_idx]
    s_cat = b['cat'][cv][s_idx]
    hv = b['h_valid'].clone()
    hv[:, : max(0, L - 16)] = False
    h_row = torch.arange(B, device=dev)[:, None].expand_as(hv)[hv]
    e_idx, e_ok = sample_from_pool(
        t_e, t_cat, sb, b['h_e'][hv], b['h_cat'][hv], h_row, hp['rc_neg_engaged'], hp['rc_dup_cos'], gen
    )
    e_e = b['h_e'][hv][e_idx]
    e_cat = b['h_cat'][hv][e_idx]
    neg_e, neg_cat = torch.cat([s_e, e_e], 1), torch.cat([s_cat, e_cat], 1)
    neg_ok = torch.cat([s_ok, e_ok], 1)
    keep = neg_ok.sum(1) >= MIN_NEGS
    if not bool(keep.any()):
        return sum(p.sum() for p in model.rc_head.parameters()) * 0.0, torch.zeros((), device=dev)
    sb, slot, t_e, t_cat = sb[keep], slot[keep], t_e[keep], t_cat[keep]
    neg_e, neg_cat, neg_ok = neg_e[keep], neg_cat[keep], neg_ok[keep]
    M1 = 1 + neg_e.shape[1]
    item_e = torch.cat([t_e[:, None], neg_e], 1)
    item_cat = torch.cat([t_cat[:, None], neg_cat], 1)
    item_ok = torch.cat([torch.ones_like(neg_ok[:, :1]), neg_ok], 1)
    seqs, inv = torch.unique(sb, return_inverse=True)
    Bq, Q = len(seqs), T * M1
    q_e = torch.zeros(Bq, Q, item_e.shape[-1], dtype=item_e.dtype, device=dev)
    q_cat = torch.zeros(Bq, Q, dtype=item_cat.dtype, device=dev)
    q_ok = torch.zeros(Bq, Q, dtype=torch.bool, device=dev)
    pos = slot[:, None] * M1 + torch.arange(M1, device=dev)[None]
    q_e[inv[:, None], pos] = item_e
    q_cat[inv[:, None], pos] = item_cat
    q_ok[inv[:, None], pos] = item_ok
    hb = shift_history({c: b[c][seqs] for c in ('h_e', 'h_type', 'h_source', 'h_cat', 'h_valid')}, k[seqs])
    scores = model.recent_scores(hb, q_e, q_cat, q_ok)
    logits = scores[inv[:, None], pos].masked_fill(~item_ok, -1e4)
    ce = F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=dev))
    return ce, torch.tensor(float(len(logits)), device=dev)


__all__ = [
    'MIN_NEGS',
    'PW_DEFAULTS',
    'PW_SEED',
    'RC_DEFAULTS',
    'RC_SEED',
    'RecentHead',
    'pw_hparams',
    'rc_hparams',
    'recent_objective',
    'sample_from_pool',
    'sample_targets',
    'shift_history',
]
