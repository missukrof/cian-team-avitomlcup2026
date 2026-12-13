from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def click_domain_weights_rd05(p_rand: torch.Tensor, power: float = 0.5, floor: float = 0.02) -> torch.Tensor:
    pr = p_rand.float().clamp(0.0, 1.0)
    w = (float(floor) + pr).pow(float(power))
    return w / w.mean().clamp_min(1e-6)


def _pos_features(pos: torch.Tensor, f4: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    B, M_pad = pos.shape
    p_sort = pos.float().masked_fill(~valid, 1e9)
    order = torch.argsort(p_sort, dim=1)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(M_pad, device=pos.device)[None].expand_as(order))
    rank_f = rank.float()
    M_true = valid.float().sum(dim=1, keepdim=True).clamp_min(1.0)
    dist_tail = (M_true - 1.0 - rank_f).clamp_min(0.0)

    f4_c = f4.float().clamp(0.0, 1.0)
    fresh_top = (f4_c < 0.08).float() * torch.exp(-rank_f / 10.0)

    feats = torch.stack(
        [
            torch.log1p(pos.float().clamp_min(0.0)) / 6.0,
            rank_f / M_true,
            dist_tail / M_true,
            torch.log1p(dist_tail) / 5.0,
            torch.log1p(M_true).expand_as(rank_f) / 5.0,
            f4_c,
            fresh_top,
        ],
        dim=-1,
    )
    return feats * valid.unsqueeze(-1).float()


class ExtendedPositionNuisance(nn.Module):
    def __init__(self, hidden: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(7, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        s_rel: torch.Tensor,
        pos: torch.Tensor,
        f4: torch.Tensor,
        valid: torch.Tensor,
        p_rand: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (s_obs, raw_bias) for training click losses."""
        x = _pos_features(pos, f4, valid)
        bias = self.net(x).squeeze(-1) * valid.float()
        q_prod = (1.0 - p_rand.float().clamp(0.0, 1.0)).unsqueeze(-1)
        s_obs = s_rel.float() + q_prod * bias
        return s_obs, bias


class DBNExaminationHead(nn.Module):
    def __init__(self, hidden: int = 32):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(9, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, 1.7)

    def examination_prob(
        self,
        pos: torch.Tensor,
        f4: torch.Tensor,
        tgt: torch.Tensor,
        valid: torch.Tensor,
        p_rand: torch.Tensor,
    ) -> torch.Tensor:
        """Compute examination probability e_k in (0.05, 1.0] in display-position order."""
        B, M_pad = pos.shape
        base = _pos_features(pos, f4, valid)

        p_sort = pos.float().masked_fill(~valid, 1e9)
        order = torch.argsort(p_sort, dim=1)
        inv_order = torch.argsort(order, dim=1)

        p_ord = torch.gather(pos.float(), 1, order)
        t_ord = torch.gather((tgt > 0.5).float() * valid.float(), 1, order)
        v_ord = torch.gather(valid, 1, order)

        prev_p = F.pad(p_ord[:, :-1], (1, 0), value=-1.0)
        holes_ord = (p_ord - prev_p - 1.0).clamp_min(0.0) * v_ord.float()

        cum_clk_ord = F.pad(torch.cumsum(t_ord, dim=1)[:, :-1], (1, 0), value=0.0)

        holes = torch.gather(holes_ord, 1, inv_order)
        cum_clk = torch.gather(cum_clk_ord, 1, inv_order)

        x = (
            torch.cat(
                [
                    base,
                    (torch.log1p(holes) / 4.0).unsqueeze(-1),
                    cum_clk.clamp_max(3.0).unsqueeze(-1),
                ],
                dim=-1,
            )
            * valid.unsqueeze(-1).float()
        )

        e_prod = 0.05 + 0.95 * torch.sigmoid(self.net(x).squeeze(-1))

        e_rand = torch.where(cum_clk > 0, torch.full_like(e_prod, 0.70), torch.ones_like(e_prod))
        pr = p_rand.float().clamp(0.0, 1.0).unsqueeze(-1)
        return (pr * e_rand + (1.0 - pr) * e_prod).clamp(0.05, 1.0)

    def dbn_bce_loss(
        self,
        s_rel: torch.Tensor,
        pos: torch.Tensor,
        f4: torch.Tensor,
        tgt: torch.Tensor,
        valid: torch.Tensor,
        p_rand: torch.Tensor,
        feed_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact multiplicative Bernoulli NLL: -sum [y log(e*alpha) + (1-y) log(1 - e*alpha)]."""
        e = self.examination_prob(pos, f4, tgt, valid, p_rand)
        alpha = torch.sigmoid(s_rel.float())
        p_click = (e * alpha).clamp(1e-6, 1.0 - 1e-6)
        y = (tgt > 0.5).float()
        nll = -(y * torch.log(p_click) + (1.0 - y) * torch.log(1.0 - p_click)) * valid.float()
        per_feed = nll.sum(dim=1) / valid.float().sum(dim=1).clamp_min(1.0)
        if feed_weights is not None:
            return (per_feed * feed_weights.float()).sum() / feed_weights.float().sum().clamp_min(1.0)
        return per_feed.mean()
