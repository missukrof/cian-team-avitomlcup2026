from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from recipes_0400.v2_0406.module_b_hstu_rankformer import HSTUBlock, compute_uemb_perp_features


class EdgeBiasedCandidateBlock(nn.Module):
    """Pre-norm SetRank/RankFormer decoder block with explicit pairwise edge-feature attention bias."""

    def __init__(self, d: int, n_heads: int = 6, dropout: float = 0.1):
        super().__init__()
        assert d % n_heads == 0
        self.d = d
        self.n_heads = n_heads
        self.dh = d // n_heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.edge_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.25))

        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor, edge_bias: torch.Tensor | None = None) -> torch.Tensor:
        """x: [B, M, D], mask: [B, M] bool, edge_bias: [B, H, M, M]."""
        B, M, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, M, 3, self.n_heads, self.dh)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.dh))
        if edge_bias is not None:
            attn = attn + self.edge_scale * edge_bias
        key_mask = (~mask)[:, None, None, :]
        attn = attn.masked_fill(key_mask, -1e4)
        p = F.softmax(attn, dim=-1)
        p = self.drop(p)
        out = torch.matmul(p, v).transpose(1, 2).contiguous().view(B, M, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x * mask.unsqueeze(-1).to(x.dtype)


class PairwiseEdgeEncoder(nn.Module):
    """Computes 10D pairwise candidate comparison tensor E_{ij} -> per-head attention bias [B, H, M, M]."""

    def __init__(self, n_heads: int = 6, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(10, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_heads),
        )

        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        c_emb: torch.Tensor,
        c_cat: torch.Tensor,
        c_f: torch.Tensor,
        c_pop0: torch.Tensor,
        c_svd1: torch.Tensor,
        c_hk24: torch.Tensor,
    ) -> torch.Tensor:

        en = F.normalize(c_emb.float(), dim=-1, eps=1e-6)
        cos_ij = torch.matmul(en, en.transpose(-2, -1))
        same_cat = (c_cat.unsqueeze(2) == c_cat.unsqueeze(1)).float()

        df = torch.clamp(c_f.float().unsqueeze(2) - c_f.float().unsqueeze(1), -5.0, 5.0)
        dpop = torch.clamp(c_pop0.float().unsqueeze(2) - c_pop0.float().unsqueeze(1), -5.0, 5.0)
        dsvd = torch.clamp(c_svd1.float().unsqueeze(2) - c_svd1.float().unsqueeze(1), -5.0, 5.0)
        dhk = torch.clamp(c_hk24.float().unsqueeze(2) - c_hk24.float().unsqueeze(1), -5.0, 5.0)

        E = torch.cat(
            [
                cos_ij.unsqueeze(-1),
                same_cat.unsqueeze(-1),
                df,
                dpop.unsqueeze(-1),
                dsvd.unsqueeze(-1),
                dhk.unsqueeze(-1),
            ],
            dim=-1,
        ).to(c_emb.dtype)
        return self.net(E).permute(0, 3, 1, 2).contiguous()


class EdgeDRRankFormer(nn.Module):
    """Full v3_0410 Ranker: ActionPiece+HSTU History -> Pairwise Edge-Biased Candidate Decoder + DR-IPS Head."""

    def __init__(
        self,
        emb_dim: int = 64,
        n_cats: int = 128,
        d: int = 384,
        n_heads: int = 6,
        n_hist_layers: int = 2,
        n_cand_layers: int = 4,
        moda_dim: int = 30,
        x2_dim: int = 47,
        cf_dim: int = 18,
        pop_dim: int = 10,
        hawkes_dim: int = 28,
        svd64_dim: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d = d
        self.emb_dim = emb_dim
        self.cat_emb = nn.Embedding(n_cats, 32)
        self.et_emb = nn.Embedding(16, 16)

        self.pos_emb = nn.Embedding(257, 16)
        self.exam_head = nn.Sequential(nn.Linear(16 + 2, 32), nn.SiLU(), nn.Linear(32, 1))

        self.hist_in = nn.Sequential(
            nn.Linear(emb_dim + 32 + 16 + 1, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.hist_blocks = nn.ModuleList([HSTUBlock(d, n_heads=n_heads, drop=dropout) for _ in range(n_hist_layers)])
        self.hist_pool_q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.user_proj = nn.Sequential(nn.Linear(emb_dim + d + 4, d), nn.LayerNorm(d), nn.SiLU())

        base_in = emb_dim + 32 + 5 + 5 + pop_dim
        self.cand_base = nn.Sequential(nn.Linear(base_in, d), nn.LayerNorm(d), nn.SiLU())

        def _zero_tower(in_d: int) -> nn.Sequential:
            t = nn.Sequential(nn.LayerNorm(in_d), nn.Linear(in_d, 96), nn.SiLU(), nn.Linear(96, d))
            nn.init.zeros_(t[-1].weight)
            nn.init.zeros_(t[-1].bias)
            return t

        self.moda_tower = _zero_tower(moda_dim)
        self.x2_tower = _zero_tower(x2_dim)
        self.cf_tower = _zero_tower(cf_dim)
        self.hawkes_tower = _zero_tower(hawkes_dim)
        self.svd64_tower = _zero_tower(svd64_dim)

        self.h2c_attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.h2c_norm = nn.LayerNorm(d)

        self.edge_enc = PairwiseEdgeEncoder(n_heads=n_heads, hidden=32)
        self.cand_blocks = nn.ModuleList(
            [EdgeBiasedCandidateBlock(d, n_heads=n_heads, dropout=dropout) for _ in range(n_cand_layers)]
        )
        self.out_norm = nn.LayerNorm(d)

        self.rank_head = nn.Linear(d, 1)
        self.propensity_head = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 1))
        self.future_x2_head = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 4))

    def forward(
        self,
        *,
        c_emb: torch.Tensor,
        c_cat: torch.Tensor,
        c_f: torch.Tensor,
        c_mask: torch.Tensor,
        h_emb: torch.Tensor,
        h_cat: torch.Tensor,
        h_et: torch.Tensor,
        h_dt: torch.Tensor,
        h_mask: torch.Tensor,
        u_emb: torch.Tensor,
        dom_val: torch.Tensor,
        c_pop: torch.Tensor,
        c_moda: torch.Tensor,
        c_x2: torch.Tensor,
        c_cf: torch.Tensor,
        c_hawkes: torch.Tensor,
        c_svd64: torch.Tensor,
        c_pos: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        B, M, _ = c_emb.shape
        H = h_emb.shape[1]

        u_perp = compute_uemb_perp_features(u_emb, h_emb, h_mask, c_emb, c_mask)

        hc = self.cat_emb(h_cat.clamp(0, self.cat_emb.num_embeddings - 1))
        he = self.et_emb(h_et.clamp(0, 15))
        hx = self.hist_in(torch.cat([h_emb, hc, he, h_dt.unsqueeze(-1)], dim=-1))
        for blk in self.hist_blocks:
            hx = blk(hx, h_mask)
        h_len = h_mask.float().sum(dim=1, keepdim=True)
        h_pool = (hx * h_mask.unsqueeze(-1).float()).sum(dim=1) / h_len.clamp(min=1.0)

        m_len = c_mask.float().sum(dim=1, keepdim=True)
        u_meta = torch.cat(
            [
                torch.log1p(m_len),
                torch.log1p(h_len),
                (h_len == 0).float(),
                dom_val.unsqueeze(-1).float(),
            ],
            dim=-1,
        ).to(u_emb.dtype)
        u_ctx = self.user_proj(torch.cat([u_emb, h_pool, u_meta], dim=-1))

        cc = self.cat_emb(c_cat.clamp(0, self.cat_emb.num_embeddings - 1))
        cx = self.cand_base(torch.cat([c_emb, cc, c_f, u_perp.to(c_emb.dtype), c_pop], dim=-1))
        cx = cx + u_ctx.unsqueeze(1)
        cx = cx + self.moda_tower(c_moda) + self.x2_tower(c_x2) + self.cf_tower(c_cf)
        cx = cx + self.hawkes_tower(c_hawkes) + self.svd64_tower(c_svd64)

        if H > 0:
            has_h = h_mask.any(dim=1)
            if has_h.any():
                safe_kpm = (~h_mask).clone()
                safe_kpm[~has_h, 0] = False
                attn_out, _ = self.h2c_attn(self.h2c_norm(cx), hx, hx, key_padding_mask=safe_kpm, need_weights=False)
                cx = cx + attn_out * has_h[:, None, None].to(cx.dtype)

        edge_bias = self.edge_enc(c_emb, c_cat, c_f, c_pop[:, :, 0], c_svd64[:, :, 1], c_hawkes[:, :, 24])
        for blk in self.cand_blocks:
            cx = blk(cx, c_mask, edge_bias=edge_bias)
        cx = self.out_norm(cx)

        scores = self.rank_head(cx).squeeze(-1)

        exam_bias = torch.zeros_like(scores)
        if c_pos is not None:
            valid_pos = c_pos >= 0
            if valid_pos.any():
                p_clamped = c_pos.clamp(0, 256)
                pe = self.pos_emb(p_clamped)
                dom_m = dom_val[:, None, None].expand(B, M, 1).to(pe.dtype)
                log_m = torch.log1p(m_len)[:, :, None].expand(B, M, 1).to(pe.dtype)
                eb = self.exam_head(torch.cat([pe, dom_m, log_m], dim=-1)).squeeze(-1)
                exam_bias = eb * valid_pos.to(eb.dtype)

        feed_rep = (cx * c_mask.unsqueeze(-1).to(cx.dtype)).sum(dim=1) / m_len.clamp(min=1.0).to(cx.dtype)
        prop_logit = self.propensity_head(feed_rep).squeeze(-1)
        fut_pred = self.future_x2_head(cx)
        return {
            'scores': scores,
            'exam_bias': exam_bias,
            'train_scores': scores + exam_bias,
            'prop_logit': prop_logit,
            'fut_pred': fut_pred,
        }


def doubly_robust_ips_listnet_loss(
    scores: torch.Tensor,
    tgt: torch.Tensor,
    mask: torch.Tensor,
    dom_e11: torch.Tensor,
    prop_logit: torch.Tensor,
    cat: torch.Tensor,
    within_cat_w: float = 0.50,
    prop_w: float = 0.25,
    ips_clip: tuple[float, float] = (0.4, 3.0),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Doubly-Robust IPS-weighted ListNet + Within-Category Softmax + Propensity BCE loss."""
    is_prod = (dom_e11 < 0.5).float()
    prop_loss = F.binary_cross_entropy_with_logits(prop_logit.float(), is_prod)

    with torch.no_grad():
        p_prod = torch.sigmoid(prop_logit.float()).clamp(0.05, 0.95)
        p_rand = 1.0 - p_prod

        raw_w = torch.where(
            dom_e11 > 0.5, torch.full_like(p_rand, 1.5), (p_rand / p_prod).clamp(ips_clip[0], ips_clip[1])
        )
        w_ips = raw_w / raw_w.mean().clamp(min=1e-4)

    s_m = scores.float().masked_fill(~mask, -1e9)
    logp = F.log_softmax(s_m, dim=-1)
    y = (tgt > 0.5).float() * mask.float()
    y_sum = y.sum(dim=-1, keepdim=True)
    valid = (y_sum.squeeze(-1) > 0).float()
    per_feed_ln = -(y / y_sum.clamp(min=1.0) * logp).sum(dim=-1)
    ln_loss = (per_feed_ln * w_ips * valid).sum() / (w_ips * valid).sum().clamp(min=1.0)

    wc_loss = torch.zeros((), device=scores.device, dtype=torch.float32)
    if within_cat_w > 0:
        same_cat = (cat.unsqueeze(2) == cat.unsqueeze(1)) & mask.unsqueeze(1)

        s_cat = scores.float().unsqueeze(1).expand(-1, scores.size(1), -1).masked_fill(~same_cat, -1e9)
        logp_cat = F.log_softmax(s_cat, dim=-1).diagonal(dim1=1, dim2=2)
        pos_m = y > 0.5
        if pos_m.any():
            wc_loss = -(logp_cat * y * w_ips.unsqueeze(1)).sum() / (y * w_ips.unsqueeze(1)).sum().clamp(min=1.0)

    total = ln_loss + within_cat_w * wc_loss + prop_w * prop_loss
    return total, prop_loss
