from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .model import NEG

REGIMES = ('no_history', 'new_category_click', 'cold_click', 'long_feed', 'mid_feed', 'short_feed')
N_ROUTER = 5


class IntentMixer(nn.Module):
    """score -> log sum_k pi_k(user) softmax_k(score + delta_k(hid)) over the visible candidates of each feed.
    Zero-initialised: every component equals the base softmax, so the output is the base score minus a per-feed constant."""

    def __init__(self, k: int, d: int, hid: int = 256):
        super().__init__()
        if not 2 <= int(k) <= 16:
            raise ValueError('intents: 2..16 components')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(130363 + int(k))
            self.score = nn.Linear(hid, int(k))
            self.prior = nn.Linear(d, int(k))
        for layer in (self.score, self.prior):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, score, hid, user, valid):
        with torch.autocast(device_type=valid.device.type, enabled=False):
            comp = score.float().unsqueeze(-1) + self.score(hid.float())
            comp = comp.masked_fill(~valid.unsqueeze(-1), NEG)
            log_p = F.log_softmax(comp, dim=1)
            log_pi = F.log_softmax(self.prior(user.float()), dim=-1)
            mixed = torch.logsumexp(log_p + log_pi[:, None, :], dim=-1)
        return mixed.masked_fill(~valid, NEG)

    def weights(self, user):
        """[B, K] mixture weights (diagnostics)"""
        return torch.softmax(self.prior(user.float()), dim=-1)


def click_per_feed(scores, target, valid):
    """per-feed loss of e4.click_vs_negatives (same arithmetic): each positive's own softmax against the visible negatives"""
    scores = scores.float()
    positive = valid & (target > 0)
    negative = valid & ~positive
    has_negative = negative.any(1, keepdim=True)
    negative_scores = torch.where(has_negative, scores.masked_fill(~negative, -torch.inf), 0.0)
    negative_logmass = torch.logsumexp(negative_scores, dim=1, keepdim=True)
    losses = F.softplus(negative_logmass - scores).masked_fill(~(positive & has_negative), 0.0)
    return losses.sum(1) / positive.sum(1).clamp_min(1)


def ndcg_lambda_loss(scores, target, valid):
    """O: for each positive i and visible negative j, w_ij * softplus(s_j - s_i), w_ij = |1/log2(1 + r_i) - 1/log2(1 + r_j)| with
    ranks r from the current detached scores (LambdaRank / LambdaLoss NDCG weight), normalised by sum_j w_ij per positive; mean over
    the positives of a feed, then over feeds that have a positive and a negative."""
    scores = scores.float()
    positive = valid & (target > 0)
    negative = valid & ~positive
    use_feed = positive.any(1) & negative.any(1)
    if not bool(use_feed.any()):
        return scores.sum() * 0.0
    with torch.no_grad():
        order = scores.masked_fill(~valid, -torch.inf).argsort(dim=1, descending=True)
        ranks = torch.arange(1, scores.shape[1] + 1, device=scores.device).expand_as(order).contiguous()
        rank = torch.empty_like(order).scatter_(1, order, ranks)
        disc = 1.0 / torch.log2(rank.float() + 1.0)
        n_pos = int(positive.sum(1).max())
        pos_idx = positive.float().argsort(dim=1, descending=True, stable=True)[:, :n_pos]
        pos_ok = positive.gather(1, pos_idx).float()
        w = (disc.gather(1, pos_idx).unsqueeze(-1) - disc.unsqueeze(1)).abs() * negative.unsqueeze(1)
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
    margin = (scores.unsqueeze(1) - scores.gather(1, pos_idx).unsqueeze(-1)).masked_fill(~negative.unsqueeze(1), 0.0)
    pair = (w * F.softplus(margin)).sum(-1) * pos_ok
    feed = pair.sum(1) / pos_ok.sum(1).clamp_min(1)
    return (feed * use_feed).sum() / use_feed.sum()


def ndcg_lambda_den(target, valid):
    """the denominator of ndcg_lambda_loss (same arithmetic): feeds with a positive and a visible negative (0 -> the loss is 0)"""
    positive = valid & (target > 0)
    negative = valid & ~positive
    return (positive.any(1) & negative.any(1)).sum().float()


def regime_groups(valid, target, c_cat, h_cat, h_valid, pop):
    """D: one regime per feed (index into REGIMES, first match), from the batch BEFORE augmentation: no history event; a click whose
    category is absent from the history window; a click on an item without POP6 counts (cold for train); else by feed length
    M > 120 / 41-120 / <= 40. pop: [B, M, 6] POP6 columns of xc."""
    positive = valid & (target > 0)
    has_history = h_valid.any(1)
    seen = torch.zeros(c_cat.shape[0], 65, dtype=torch.bool, device=c_cat.device)
    seen.scatter_(1, h_cat.clamp(0, 63).masked_fill(~h_valid, 64), True)
    seen = seen[:, :64]
    new_cat = (positive & ~seen.gather(1, c_cat.clamp(0, 63))).any(1)
    cold = (positive & (pop.float().abs().sum(-1) == 0)).any(1)
    m = valid.sum(1)
    g = torch.where(m > 120, 3, torch.where(m > 40, 4, 5))
    g = torch.where(cold, torch.full_like(g, 2), g)
    g = torch.where(new_cat, torch.full_like(g, 1), g)
    return torch.where(has_history, g, torch.zeros_like(g))


class GroupDRO:
    """D: EMA of each regime's NORMALISED click loss (loss / log(1 + visible negatives): 1 for a random ranker, so a regime is not
    up-weighted merely for having more candidates); q = softmax(ema / tau); feed weight = (1 - alpha) + alpha * G * q[group],
    normalised to mean 1 in the batch. Weights use the statistics before this batch's update. State is checkpointed."""

    def __init__(self, alpha: float, tau: float = 1.0, beta: float = 0.99, n_groups: int = len(REGIMES)):
        if not (0 < alpha <= 1 and tau > 0 and 0 < beta < 1):
            raise ValueError('GroupDRO needs 0 < alpha <= 1, tau > 0, 0 < beta < 1')
        self.alpha, self.tau, self.beta, self.n = float(alpha), float(tau), float(beta), int(n_groups)
        self.ema = torch.ones(self.n, dtype=torch.float64)
        self.seen = torch.zeros(self.n, dtype=torch.bool)

    def q(self):
        fill = self.ema[self.seen].mean() if bool(self.seen.any()) else torch.tensor(1.0, dtype=torch.float64)
        return torch.softmax(torch.where(self.seen, self.ema, fill) / self.tau, 0)

    def weights(self, group):
        w = (1 - self.alpha) + self.alpha * self.n * self.q().to(group.device)[group]
        return (w / w.mean()).float()

    @torch.no_grad()
    def update(self, group, feed_loss, valid, target):
        n_neg = (valid & ~(target > 0)).sum(1).float()
        norm = (feed_loss.detach().float() / torch.log1p(n_neg).clamp_min(1e-6)).double().cpu()
        group = group.cpu()
        for k in range(self.n):
            sel = group == k
            if bool(sel.any()):
                mean = norm[sel].mean()
                self.ema[k] = mean if not bool(self.seen[k]) else self.beta * self.ema[k] + (1 - self.beta) * mean
                self.seen[k] = True

    def state(self) -> dict:
        return {'ema': self.ema.tolist(), 'seen': self.seen.tolist()}

    def load(self, state: dict) -> None:
        self.ema = torch.tensor(state['ema'], dtype=torch.float64)
        self.seen = torch.tensor(state['seen'], dtype=torch.bool)


def router_features(s_e, s_j, valid):
    """R: [B, M, N_ROUTER] detached within-feed z of both contour scores, their absolute difference and both rank percentiles
    (1 = top of the feed); zero on padding"""
    with torch.no_grad():
        n = valid.sum(1, keepdim=True).clamp_min(1).float()

        def z(s):
            s = s.float().masked_fill(~valid, 0.0)
            m = s.sum(1, keepdim=True) / n
            v = ((s - m) ** 2 * valid).sum(1, keepdim=True) / n
            return ((s - m) / (v + 1e-6).sqrt()).masked_fill(~valid, 0.0)

        def pct(s):
            order = s.float().masked_fill(~valid, -torch.inf).argsort(dim=1, descending=True)
            ranks = torch.arange(s.shape[1], device=s.device).expand_as(order).contiguous()
            rank = torch.empty_like(order).scatter_(1, order, ranks).float()
            return (1 - rank / (n - 1).clamp_min(1)).masked_fill(~valid, 0.0)

        ze, zj = z(s_e), z(s_j)
        out = torch.stack([ze, zj, (ze - zj).abs(), pct(s_e), pct(s_j)], dim=-1)
    return out.masked_fill(~valid.unsqueeze(-1), 0.0)
