from __future__ import annotations

import math

import torch
import torch.nn.functional as F

TRICK_DEFAULTS = {
    'clean_lists': False,
    'hard_neg_weight': 0.0,
    'hard_neg_col': 'emb_hist_max',
    'pos_sep': False,
    'lambda_weight': 0.0,
    'recency_tau': 0.0,
    'feed_focal': 0.0,
    'hist_trunc': 0.0,
    'rdrop': 0.0,
    'ndcg_weight': False,
    'pos_marg': False,
    'drop_rate': 0.0,
    'drop_warm': 0.25,
    'teacher_focal': 0.0,
    'teacher_focal_floor': 0.1,
}
NEG = -1e4


def tricks_hparams(tricks: dict | None) -> dict:
    tr = {**TRICK_DEFAULTS, **(tricks or {})}
    if set(tr) - set(TRICK_DEFAULTS):
        raise ValueError(f'unknown tricks: {sorted(set(tr) - set(TRICK_DEFAULTS))}')
    for k in ('lambda_weight', 'recency_tau', 'feed_focal', 'rdrop', 'teacher_focal'):
        if tr[k] < 0:
            raise ValueError(f'{k} must be >= 0, got {tr[k]}')
    if tr['hard_neg_weight'] <= -1:
        raise ValueError(f'hard_neg_weight must be > -1 (the weight is 1 + w), got {tr["hard_neg_weight"]}')
    if not 0.0 <= tr['hist_trunc'] <= 1.0:
        raise ValueError(f'hist_trunc must be in [0, 1], got {tr["hist_trunc"]}')
    if tr['pos_marg'] and tr['pos_sep']:
        raise ValueError('pos_marg and pos_sep are opposite readings of several positives: use one')
    if not 0.0 <= tr['drop_rate'] < 0.5:
        raise ValueError(f'drop_rate must be in [0, 0.5), got {tr["drop_rate"]}')
    if not 0.0 < tr['teacher_focal_floor'] <= 1.0:
        raise ValueError(f'teacher_focal_floor must be in (0, 1], got {tr["teacher_focal_floor"]}')
    if not 0.0 <= tr['drop_warm'] <= 1.0:
        raise ValueError(f'drop_warm must be in [0, 1], got {tr["drop_warm"]}')
    return tr


SILENT = ('hard_neg_col', 'drop_warm', 'teacher_focal_floor')


def tricks_on(tr: dict) -> bool:
    return any(tr[k] != TRICK_DEFAULTS[k] for k in TRICK_DEFAULTS if k not in SILENT)


def trick_tag(tr: dict) -> str:
    """Variant-name part; empty when every option is off."""
    parts = [
        ('_cl' if tr['clean_lists'] else ''),
        (f'_hn{tr["hard_neg_weight"]:g}' if tr['hard_neg_weight'] != 0 else ''),
        ('_ps' if tr['pos_sep'] else ''),
        (f'_lam{tr["lambda_weight"]:g}' if tr['lambda_weight'] > 0 else ''),
        (f'_rec{tr["recency_tau"]:g}' if tr['recency_tau'] > 0 else ''),
        (f'_ff{tr["feed_focal"]:g}' if tr['feed_focal'] > 0 else ''),
        (f'_ht{tr["hist_trunc"]:g}' if tr['hist_trunc'] > 0 else ''),
        (f'_rd{tr["rdrop"]:g}' if tr['rdrop'] > 0 else ''),
        ('_nw' if tr['ndcg_weight'] else ''),
        ('_pm' if tr['pos_marg'] else ''),
        (
            f'_dr{tr["drop_rate"]:g}'
            + (f'w{tr["drop_warm"]:g}' if tr['drop_warm'] != TRICK_DEFAULTS['drop_warm'] else '')
            if tr['drop_rate'] > 0
            else ''
        ),
        (
            f'_tf{tr["teacher_focal"]:g}'
            + (
                f'f{tr["teacher_focal_floor"]:g}'
                if tr['teacher_focal_floor'] != TRICK_DEFAULTS['teacher_focal_floor']
                else ''
            )
            if tr['teacher_focal'] > 0
            else ''
        ),
    ]
    if tr['hard_neg_weight'] != 0 and tr['hard_neg_col'] != TRICK_DEFAULTS['hard_neg_col']:
        parts[1] += tr['hard_neg_col']
    return ''.join(parts)


def trick_desc(tr: dict) -> str:
    on = [
        k if isinstance(TRICK_DEFAULTS[k], bool) else f'{k} {tr[k]:g}'
        for k in TRICK_DEFAULTS
        if k not in SILENT and tr[k] != TRICK_DEFAULTS[k]
    ]
    if tr['hard_neg_weight'] != 0:
        on.append(f'hard_neg_col {tr["hard_neg_col"]}')
    if tr['drop_rate'] > 0:
        on.append(f'drop_warm {tr["drop_warm"]:g}')
    if tr['teacher_focal'] > 0:
        on.append(f'teacher_focal_floor {tr["teacher_focal_floor"]:g}')
    return ', '.join(on)


def clean_list_mask(valid: torch.Tensor, target: torch.Tensor, pos_rel: torch.Tensor) -> torch.Tensor:
    """valid without the negatives displayed below the deepest positive (feeds without a positive keep everything)."""
    pos = (target > 0) & valid
    deepest = pos_rel.masked_fill(~pos, -1.0).amax(-1, keepdim=True)
    below = valid & ~pos & (pos_rel > deepest) & pos.any(-1, keepdim=True)
    return valid & ~below


def hard_negative_logw(col: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, weight: float) -> torch.Tensor:
    """log(1 + weight) for the negatives whose `col` exceeds the feed's best positive, 0 elsewhere."""
    pos = (target > 0) & valid
    best = col.masked_fill(~pos, -math.inf).amax(-1, keepdim=True)
    hard = valid & ~pos & (col > best)
    return hard.float() * math.log1p(weight)


def listwise_terms(
    scores: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    neg_logw: torch.Tensor | None = None,
    pos_sep: bool = False,
    pos_marg: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-feed softmax CE averaged over the feed's positives [B] and the mask of feeds with a positive [B]; with neg_logw None and
    pos_sep / pos_marg False the mean over those feeds equals ranker.listwise_loss. pos_marg: -log(sum of the mass on the positives)."""
    s = scores.masked_fill(~valid, NEG)
    pos = (target > 0) & valid
    if neg_logw is not None:
        s = s + neg_logw.masked_fill(pos | ~valid, 0.0)
    n_pos = pos.sum(-1)
    if pos_sep and pos_marg:
        raise ValueError('pos_sep and pos_marg exclude each other')
    if pos_marg:
        has = n_pos > 0
        term = torch.logsumexp(s, -1) - torch.logsumexp(s.masked_fill(~pos, NEG), -1)
        return torch.where(has, term, torch.zeros_like(term)), has
    if pos_sep:
        lse_neg = torch.logsumexp(s.masked_fill(pos, NEG), -1, keepdim=True)
        term = (torch.logaddexp(s, lse_neg) - s) * pos.float()
    else:
        term = -(s - torch.logsumexp(s, -1, keepdim=True)) * pos.float()
    return term.sum(-1) / n_pos.clamp(min=1).float(), n_pos > 0


def lambda_pair_loss(scores: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean over feeds of the |delta NDCG|-weighted logistic loss of their (positive, negative) pairs at the current ranks."""
    s = scores.masked_fill(~valid, NEG)
    pos = (target > 0) & valid
    neg = valid & ~pos
    pair = pos[:, :, None] & neg[:, None, :]
    has = pair.flatten(1).any(-1)
    if not bool(has.any()):
        return scores.sum() * 0.0
    with torch.no_grad():
        order = s.argsort(-1, descending=True)
        rank = torch.empty_like(order)
        rank.scatter_(-1, order, torch.arange(s.shape[1], device=s.device).expand_as(order))
        disc = 1.0 / torch.log2(rank.float() + 2.0)
        n_pos = pos.sum(-1, keepdim=True)
        ideal = torch.cumsum(1.0 / torch.log2(torch.arange(s.shape[1], device=s.device).float() + 2.0), 0)
        idcg = ideal[(n_pos - 1).clamp(min=0)].squeeze(-1)
        w = (disc[:, :, None] - disc[:, None, :]).abs() / idcg.clamp(min=1e-12)[:, None, None] * pair.float()
    per = (F.softplus(-(s[:, :, None] - s[:, None, :])) * w).flatten(1).sum(-1) / w.flatten(1).sum(-1).clamp(min=1e-12)
    return per[has].mean()


def drop_share(tr: dict, progress: float) -> float:
    """The share of clicks dropped at training progress `progress` (step / total steps): drop_rate * min(1, progress / drop_warm)."""
    if tr['drop_rate'] <= 0:
        return 0.0
    if tr['drop_warm'] <= 0:
        return float(tr['drop_rate'])
    return float(tr['drop_rate']) * min(1.0, max(0.0, progress) / tr['drop_warm'])


def truncated_positives(
    scores: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, share: float, neg_logw: torch.Tensor | None = None
) -> tuple[torch.Tensor, dict]:
    """The rows to drop from the click loss [B, M] (bool): the floor(share * clicks of the batch) clicks with the largest -log p under
    the plain per-feed softmax (with neg_logw when given), detached; ties broken by position in the batch. The floor makes the realised
    share slightly lower than `share` (≈ 440 clicks in a 256-feed batch of train: < 0.3% lower; a tiny batch may drop none). Stats:
    clicks, dropped and the mean click loss of the dropped and the kept clicks."""
    pos = (target > 0) & valid
    n = int(pos.sum())
    k = int(share * n)
    drop = torch.zeros_like(pos)
    stats = {'clicks': n, 'dropped': k, 'loss_dropped': float('nan'), 'loss_kept': float('nan')}
    if n == 0:
        return drop, stats
    with torch.no_grad():
        s = scores.detach().float().masked_fill(~valid, NEG)
        if neg_logw is not None:
            s = s + neg_logw.masked_fill(pos | ~valid, 0.0)
        ce = torch.logsumexp(s, -1, keepdim=True) - s
        flat = ce[pos]
        if k > 0:
            idx = torch.topk(flat, k).indices
            sel = torch.zeros_like(flat, dtype=torch.bool)
            sel[idx] = True
            drop[pos] = sel
            stats['loss_dropped'] = float(flat[sel].mean())
            if k < n:
                stats['loss_kept'] = float(flat[~sel].mean())
        else:
            stats['loss_kept'] = float(flat.mean())
    return drop, stats


def feed_weights(
    scores: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    day: torch.Tensor | None,
    tr: dict,
    last_day: float,
    teacher: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Per-feed weights [B] from recency_tau, feed_focal and ndcg_weight (None when all are off); normalisation happens in click_loss.
    ndcg_weight: n / IDCG(n) for a feed with n positives - the click loss averages over the positives (1 / n each, optimum: order by
    E[rel / n]), the metric normalises by IDCG(n) (optimum: order by E[rel / IDCG(n)]); this weight aligns the two ()."""
    w = None
    if tr['ndcg_weight']:
        n = ((target > 0) & valid).sum(-1)
        disc = 1.0 / torch.log2(torch.arange(2, valid.shape[-1] + 2, device=target.device, dtype=torch.float32))
        idcg = torch.cumsum(disc, 0)[(n - 1).clamp(min=0)]
        w = torch.where(n > 0, n.float() / idcg, torch.ones_like(idcg))
    if tr['recency_tau'] > 0:
        r = torch.exp((day.float() - last_day) / tr['recency_tau'])
        w = r if w is None else w * r
    if tr['feed_focal'] > 0:
        with torch.no_grad():
            p = torch.softmax(scores.masked_fill(~valid, NEG), -1)
            mass = (p * ((target > 0) & valid).float()).sum(-1)
            f = (1.0 - mass).clamp(min=0.0) ** tr['feed_focal']
        w = f if w is None else w * f
    if tr['teacher_focal'] > 0:
        if teacher is None:
            raise ValueError("teacher_focal needs the teacher's per-row log-probabilities in the batch (a KD teacher)")
        with torch.no_grad():
            q = torch.softmax(teacher.float().masked_fill(~valid, NEG), -1)
            mass_t = (q * ((target > 0) & valid).float()).sum(-1)
            g = (1.0 - mass_t).clamp(min=tr['teacher_focal_floor']) ** tr['teacher_focal']
        w = g if w is None else w * g
    return w


def click_loss(
    logits: torch.Tensor,
    b: dict,
    tr: dict,
    feed_day: torch.Tensor | None = None,
    last_day: float = 0.0,
    hard_col: int | None = None,
    progress: float = 1.0,
    stats: dict | None = None,
    feed_w: torch.Tensor | None = None,
) -> torch.Tensor:
    """The click loss with the active tricks of `tr` (clean_lists, hard_neg_weight, pos_sep, pos_marg, drop_rate, lambda_weight,
    recency_tau, feed_focal, ndcg_weight). progress = step / total steps (drop_rate's warm-up); `stats` (a dict) receives the
    truncation counts when drop_rate > 0."""
    target, valid = b['target'], b['valid']
    if tr['clean_lists']:
        valid = clean_list_mask(valid, target, b['pos_rel'])
    neg_logw = None
    if tr['hard_neg_weight'] != 0:
        neg_logw = hard_negative_logw(b['x'][..., hard_col], target, valid, tr['hard_neg_weight'])
    w_target, w_valid = target, valid
    if tr['drop_rate'] > 0:
        drop, st = truncated_positives(logits, target, valid, drop_share(tr, progress), neg_logw)
        if stats is not None:
            stats.update(st)
        if bool(drop.any()):
            valid = valid & ~drop
            if neg_logw is not None:
                neg_logw = neg_logw.masked_fill(drop, 0.0)
    terms, has = listwise_terms(logits, target, valid, neg_logw, tr['pos_sep'], tr['pos_marg'])
    w = feed_weights(
        logits, w_target, w_valid, None if feed_day is None else feed_day[b['feeds']], tr, last_day, b.get('teacher')
    )
    if feed_w is not None:
        w = feed_w.float() if w is None else w * feed_w.float()
    if w is None:
        loss = terms[has].mean()
    else:
        w = w[has]
        loss = (terms[has] * w).sum() / w.sum().clamp(min=1e-12)
    if tr['lambda_weight'] > 0:
        loss = loss + tr['lambda_weight'] * lambda_pair_loss(logits, target, valid)
    return loss


def truncate_history(b: dict, p: float, gen: torch.Generator) -> dict:
    """With probability p per feed keep only the newest k history events (k uniform on 0..L-1; the store is chronological and
    right-aligned, newest = last column). Returns a new dict; the batch itself is not modified."""
    if p <= 0 or 'h_valid' not in b:
        return b
    hv = b['h_valid']
    B, L = hv.shape
    k = (torch.rand(B, 1, generator=gen, device=gen.device) * L).long().to(hv.device)
    apply = (torch.rand(B, 1, generator=gen, device=gen.device) < p).to(hv.device)
    col = torch.arange(L, device=hv.device)[None]
    out = dict(b)
    out['h_valid'] = hv & (~apply | (col >= L - k))
    out['h_e'] = b['h_e'] * out['h_valid'].unsqueeze(-1).to(b['h_e'].dtype)
    return out


def rdrop_kl(a: torch.Tensor, b: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Symmetric KL between the per-feed softmax of two passes' logits, mean over feeds."""
    la = F.log_softmax(a.masked_fill(~valid, NEG), -1)
    lb = F.log_softmax(b.masked_fill(~valid, NEG), -1)
    m = valid.float()
    kl = ((la.exp() * (la - lb) + lb.exp() * (lb - la)) * m).sum(-1)
    return 0.5 * kl.mean()
