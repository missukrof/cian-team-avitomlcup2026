from __future__ import annotations

import torch
import torch.nn.functional as F

from recipes_0400.common.constants import N_CATS
from recipes_0400.r1_unified_fusion.x2_hist_ext import N_OBS_COLS

NEG = -1e9


def click_vs_negatives_loss(
    scores: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    feed_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Listwise softmax cross-entropy comparing each positive against all valid negatives in the feed."""
    s = scores.float().masked_fill(~valid, NEG)
    pos = (target > 0.5) & valid
    neg = (~pos) & valid
    has_both = pos.any(dim=1) & neg.any(dim=1)
    if not has_both.any():
        return scores.sum() * 0.0
    neg_lse = torch.logsumexp(s.masked_fill(~neg, NEG), dim=1, keepdim=True)

    per_pos = F.softplus(neg_lse - s) * pos.float()
    n_pos = pos.float().sum(dim=1).clamp_min(1.0)
    per_feed = per_pos.sum(dim=1) / n_pos
    w = has_both.float() if feed_weights is None else has_both.float() * feed_weights.float()
    return (per_feed * w).sum() / w.sum().clamp_min(1.0)


def _group_log_softmax(x: torch.Tensor, cat: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    B, M = x.shape
    c = cat.clamp(0, N_CATS - 1)
    x_m = x.float().masked_fill(~valid, NEG)
    gmax = x_m.new_full((B, N_CATS), NEG).scatter_reduce(1, c, x_m, reduce='amax', include_self=True)
    m_i = gmax.gather(1, c)
    ex = torch.exp((x_m - m_i).clamp(max=0.0)) * valid.float()
    gsum = ex.new_zeros((B, N_CATS)).scatter_add(1, c, ex)
    lse = m_i + torch.log(gsum.gather(1, c).clamp_min(1e-12))
    return (x_m - lse).masked_fill(~valid, 0.0)


def within_category_loss(
    scores: torch.Tensor,
    cat: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    feed_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Listwise softmax strictly inside each (feed, category) containing both a positive and a negative."""
    c = cat.clamp(0, N_CATS - 1)
    pos = (target > 0.5) & valid
    neg = (~pos) & valid
    B = scores.shape[0]
    neg_cnt = scores.new_zeros((B, N_CATS), dtype=torch.float32).scatter_add(1, c, neg.float())
    pos_with_neg = pos & (neg_cnt.gather(1, c) > 0)
    has_feed = pos_with_neg.any(dim=1)
    if not has_feed.any():
        return scores.sum() * 0.0
    lsm = _group_log_softmax(scores, c, valid)
    per_feed = (-lsm * pos_with_neg.float()).sum(dim=1) / pos_with_neg.float().sum(dim=1).clamp_min(1.0)
    w = has_feed.float() if feed_weights is None else has_feed.float() * feed_weights.float()
    return (per_feed * w).sum() / w.sum().clamp_min(1.0)


def ndcg_lambda_loss(
    scores: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    feed_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact pairwise LambdaLoss weighted by |Delta NDCG| (targets top-5 head errors)."""
    s = scores.float()
    pos = (target > 0.5) & valid
    neg = (~pos) & valid
    has_both = pos.any(dim=1) & neg.any(dim=1)
    if not has_both.any():
        return scores.sum() * 0.0

    with torch.no_grad():
        s_sort = s.masked_fill(~valid, -1e9)
        order = torch.argsort(s_sort, dim=1, descending=True)
        ranks = torch.empty_like(order)
        ranks.scatter_(1, order, torch.arange(s.shape[1], device=s.device)[None].expand_as(order))
        disc = 1.0 / torch.log2(ranks.float() + 2.0)

        k_pos = pos.long().sum(dim=1)
        max_k = int(k_pos.max().item())
        if max_k == 0:
            return scores.sum() * 0.0
        cum_disc = torch.cumsum(1.0 / torch.log2(torch.arange(max_k, device=s.device).float() + 2.0), dim=0)
        idcg = torch.where(k_pos > 0, cum_disc[(k_pos - 1).clamp_min(0)], torch.ones_like(k_pos, dtype=torch.float32))
        delta_ndcg = (disc.unsqueeze(2) - disc.unsqueeze(1)).abs() / idcg[:, None, None]

    pair_mask = pos.unsqueeze(2) & neg.unsqueeze(1)
    diff = s.unsqueeze(2) - s.unsqueeze(1)
    pair_loss = F.softplus(-diff) * delta_ndcg * pair_mask.float()
    per_feed = pair_loss.sum(dim=(1, 2)) / pair_mask.float().sum(dim=(1, 2)).clamp_min(1.0)
    w = has_both.float() if feed_weights is None else has_both.float() * feed_weights.float()
    return (per_feed * w).sum() / w.sum().clamp_min(1.0)


def order_prefix_loss(
    order_scores: torch.Tensor,
    pos: torch.Tensor,
    valid: torch.Tensor,
    tau: float = 10.0,
    order_weight: torch.Tensor | None = None,
    depth: int = 30,
) -> torch.Tensor:
    """Listwise KL toward production display rank distribution (weighted by 1 - p_rand)."""
    B, M = order_scores.shape
    valid = valid & (pos >= 0)
    cnt = valid.float().sum(dim=1)
    ok = cnt >= 2
    if not ok.any():
        return order_scores.sum() * 0.0
    with torch.no_grad():
        p_sort = pos.float().masked_fill(~valid, 1e9)
        idx = torch.argsort(p_sort, dim=1)
        rank = torch.empty_like(idx)
        rank.scatter_(1, idx, torch.arange(M, device=pos.device)[None].expand_as(idx))
        pref_valid = valid & (rank < depth)
        p_target = F.softmax((-rank.float() / float(tau)).masked_fill(~pref_valid, NEG), dim=1)
    log_q = F.log_softmax(order_scores.float().masked_fill(~valid, NEG), dim=1)
    kl = -(p_target * log_q).sum(dim=1)
    w = ok.float() if order_weight is None else ok.float() * order_weight.float().clamp(0.0, 1.0)
    if float(w.sum()) < 1e-6:
        return order_scores.sum() * 0.0
    return (kl * w).sum() / w.sum().clamp_min(1.0)


def order_cat_loss(
    order_scores: torch.Tensor,
    pos: torch.Tensor,
    cat: torch.Tensor,
    valid: torch.Tensor,
    tau: float = 3.0,
    order_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Within-category production-order listwise loss (teaches fine intra-category ordering)."""
    B, M = order_scores.shape
    valid = valid & (pos >= 0)
    c = cat.clamp(0, N_CATS - 1)
    cnt = order_scores.new_zeros((B, N_CATS), dtype=torch.float32).scatter_add(1, c, valid.float())
    ok_item = valid & (cnt.gather(1, c) >= 2)
    ok_feed = ok_item.any(dim=1)
    if not ok_feed.any():
        return order_scores.sum() * 0.0
    with torch.no_grad():
        p_sort = pos.float().masked_fill(~valid, 1e9)
        idx = torch.argsort(p_sort, dim=1)
        rank = torch.empty_like(idx)
        rank.scatter_(1, idx, torch.arange(M, device=pos.device)[None].expand_as(idx))
        lp = _group_log_softmax(-rank.float() / float(tau), c, ok_item)
        p_t = torch.exp(lp) * ok_item.float()
    lq = _group_log_softmax(order_scores, c, ok_item)
    n_groups = (cnt >= 2).float().sum(dim=1).clamp_min(1.0)
    per_feed = -(p_t * lq).sum(dim=1) / n_groups
    w = ok_feed.float() if order_weight is None else ok_feed.float() * order_weight.float().clamp(0.0, 1.0)
    if float(w.sum()) < 1e-6:
        return order_scores.sum() * 0.0
    return (per_feed * w).sum() / w.sum().clamp_min(1.0)


def apply_private_block_dropout(
    b: dict,
    *,
    pop_drop: float = 0.60,
    x2_drop: float = 0.35,
    cf_drop: float = 0.25,
    h_emb_drop: float = 0.15,
    gen: torch.Generator | None = None,
) -> dict:
    out = dict(b)
    cm = b['cm']
    B, M = cm.shape
    dev = cm.device

    if pop_drop > 0 and out.get('pop') is not None:
        pop = out['pop'].clone()
        drop_p = torch.rand((B, M), device=dev, generator=gen) < pop_drop
        pop[drop_p] = 0.0
        if pop.shape[-1] > 5:
            pop[..., 5] = torch.where(drop_p & cm, torch.ones_like(pop[..., 5]), pop[..., 5])
        out['pop'] = pop

    if x2_drop > 0 and out.get('x2') is not None:
        x2 = out['x2'].clone()
        u = torch.rand((B,), device=dev, generator=gen)
        drop_full = u < (0.5 * x2_drop)
        drop_evid = (u >= (0.5 * x2_drop)) & (u < x2_drop)
        if drop_full.any():
            x2[drop_full] = 0.0
        if drop_evid.any():
            x2[drop_evid, :, N_OBS_COLS:] = 0.0
        out['x2'] = x2

    if cf_drop > 0 and out.get('cf') is not None:
        cf = out['cf'].clone()
        drop_c = torch.rand((B, M), device=dev, generator=gen) < cf_drop
        cf[drop_c] = 0.0
        out['cf'] = cf

    if h_emb_drop > 0 and 'h_has' in out:
        hd = torch.rand(out['h_has'].shape, device=dev, generator=gen) < h_emb_drop
        out['h_has'] = out['h_has'] & ~hd
        out['h_emb'] = out['h_emb'] * (~hd).unsqueeze(-1).to(out['h_emb'].dtype)

    return out
