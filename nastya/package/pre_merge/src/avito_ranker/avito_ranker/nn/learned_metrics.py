from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LM_SEED = 4_000_011
LM_F = 10
LM_SCALE = 8.0
LM_REC = 32.0
NEWEST = 16
EMB = 128


def lm_spec(P: int, r: int = 32, att: bool = True, feat: bool = True) -> dict | None:
    """the hparams record of the metrics (None = off); validated"""
    if P <= 0:
        return None
    if not 1 <= r <= EMB:
        raise ValueError(f'lm rank must be in 1..{EMB}, got {r}')
    if not (att or feat):
        raise ValueError('lm: switch on the attention term, the inputs or both')
    return {'P': int(P), 'r': int(r), 'att': bool(att), 'feat': bool(feat)}


class LearnedMetrics(nn.Module):
    def __init__(self, n_heads: int, d: int, P: int = 4, r: int = 32, att: bool = True, feat: bool = True):
        super().__init__()
        lm_spec(P, r, att, feat)
        g = torch.Generator().manual_seed(LM_SEED)
        if r == EMB:
            W = torch.eye(EMB).repeat(P, 1, 1) + 0.05 * torch.randn(P, EMB, EMB, generator=g) / math.sqrt(EMB)
        else:
            W = torch.linalg.qr(torch.randn(P, EMB, r, generator=g)).Q
        self.P, self.r = P, r
        self.w = nn.Parameter(W.contiguous())
        self.att = nn.Parameter(torch.zeros(n_heads, P)) if att else None
        self.out_w = nn.Parameter(torch.zeros(d, LM_F * P)) if feat else None

    def geometry(
        self, item_e: torch.Tensor, h_e: torch.Tensor, h_valid: torch.Tensor, hist_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """fp32 (cp [B, P, Lc, r] projected unit candidates, S [B, P, Lc, Lh] cosines, hv [B, Lh] the events that count)"""
        hv = h_valid if hist_mask is None else h_valid & ~hist_mask
        W = self.w.float()
        ce = item_e.float()
        he = h_e.float() * hv.unsqueeze(-1).float()
        cp = (
            F.normalize(torch.einsum('bld,pdr->bplr', ce, W), dim=-1) * (ce.abs().sum(-1) > 0)[:, None, :, None].float()
        )
        hp = F.normalize(torch.einsum('bld,pdr->bplr', he, W), dim=-1) * hv[:, None, :, None].float()
        return cp, torch.einsum('bpcr,bplr->bpcl', cp, hp), hv

    def bias(self, S: torch.Tensor) -> torch.Tensor:
        """[B, heads, Lc, Lh] additive attention logits of candidate queries on history keys (fp32)"""
        return LM_SCALE * torch.einsum('hp,bpcl->bhcl', self.att.float(), S)

    def features(self, cp: torch.Tensor, S: torch.Tensor, hv: torch.Tensor, b: dict[str, torch.Tensor]) -> torch.Tensor:
        """[B, Lc, P * LM_F] fp32 summaries (module docstring); history summaries 0 for a feed without a usable history, every
        summary 0 for a candidate without content or a padding slot"""
        B, P, Lc, Lh = S.shape
        hvb = hv[:, None, None, :]
        neg = torch.full_like(S, -1.0)
        Sm = torch.where(hvb, S, neg)
        has_h = hv.any(-1).float()[:, None, None]
        n = hvb.sum(-1).clamp_min(1).float()
        rec = (Lh - 1 - torch.arange(Lh, device=S.device)).float()
        w = torch.exp(-rec / LM_REC) * hvb.float()
        same = (b['cat'][:, None, :, None] == b['h_cat'][:, None, None, :]) & hvb
        f_cat = torch.where(same, S, neg).amax(-1)
        f_cat = torch.where(same.any(-1), f_cat, torch.zeros_like(f_cat))
        k = min(NEWEST, Lh)
        hist = [
            Sm[..., Lh - k :].amax(-1),
            Sm.amax(-1),
            F.pad(Sm, (0, max(0, 5 - Lh)), value=-1.0).topk(5, dim=-1).values.mean(-1),
            (S * hvb).sum(-1) / n,
            (S * w).sum(-1) / w.sum(-1).clamp_min(1e-6),
            f_cat,
        ]
        hist = [f * has_h for f in hist]
        up = F.normalize(torch.einsum('bd,pdr->bpr', b['user_e'].float(), self.w.float()), dim=-1)
        f_user = (cp * up.unsqueeze(2)).sum(-1)
        cv = b['valid'][:, None, :].float()
        cc = torch.einsum('bpcr,bpkr->bpck', cp, cp) * cv.unsqueeze(2)
        nc = cv.sum(-1, keepdim=True)
        f_feed = (cc.sum(-1) - (cp * cp).sum(-1)) / (nc - 1).clamp_min(1)
        ctr = lambda f: f - (f * cv).sum(-1, keepdim=True) / nc.clamp_min(1)
        feats = hist + [f_user, f_feed, ctr(hist[1]), ctr(hist[3])]
        has_c = (cp.abs().sum(-1) > 0).float() * cv
        x = torch.stack([f * has_c for f in feats], -1)
        return x.permute(0, 2, 1, 3).reshape(B, Lc, P * LM_F)

    def inject(self, x: torch.Tensor) -> torch.Tensor:
        """[B, Lc, d]: the summaries mapped into the candidate token width (zero at the start)"""
        return F.linear(x, self.out_w.float())


__all__ = ['EMB', 'LM_F', 'LM_REC', 'LM_SCALE', 'LM_SEED', 'NEWEST', 'LearnedMetrics', 'lm_spec']
