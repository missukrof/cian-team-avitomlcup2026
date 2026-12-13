from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from recipes_0400.v5_omni.omni_features import N_OMNI_CTX, N_OMNI_FUT


class PairwiseBiasedCandBlock(nn.Module):
    """Pre-LN Transformer block over candidates with explicit pairwise relational attention bias [B, H, M, M]."""

    def __init__(self, d: int, heads: int, dropout: float = 0.05):
        super().__init__()
        assert d % heads == 0
        self.d = d
        self.heads = heads
        self.dh = d // heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, cm: torch.Tensor, pair_bias: torch.Tensor) -> torch.Tensor:
        B, M, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, M, self.heads, self.dh).transpose(1, 2)
        k = k.view(B, M, self.heads, self.dh).transpose(1, 2)
        v = v.view(B, M, self.heads, self.dh).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.dh))
        logits = logits + pair_bias
        key_mask = (~cm).unsqueeze(1).unsqueeze(2)
        logits = logits.masked_fill(key_mask, -1e4)
        attn = torch.softmax(logits, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, M, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x * cm.unsqueeze(-1).to(x.dtype)


class MultiScaleRecencyCrossAttn(nn.Module):
    """Candidate-to-History cross-attention with learned per-head ALiBi log-recency decay."""

    def __init__(self, d: int, heads: int, dropout: float = 0.05):
        super().__init__()
        assert d % heads == 0
        self.heads = heads
        self.dh = d // heads
        self.norm_q = nn.LayerNorm(d)
        self.norm_kv = nn.LayerNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.proj = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

        init_slopes = torch.linspace(0.05, 1.2, heads)
        self.log_slopes = nn.Parameter(torch.log(init_slopes))

    def forward(self, c: torch.Tensor, h: torch.Tensor, hm: torch.Tensor) -> torch.Tensor:
        B, M, D = c.shape
        K = h.shape[1]
        if K == 0:
            return c
        q = self.wq(self.norm_q(c)).view(B, M, self.heads, self.dh).transpose(1, 2)
        kv = self.norm_kv(h)
        k = self.wk(kv).view(B, K, self.heads, self.dh).transpose(1, 2)
        v = self.wv(kv).view(B, K, self.heads, self.dh).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.dh))
        pos = torch.arange(K, device=c.device, dtype=logits.dtype)
        recency_bias = -torch.exp(self.log_slopes).view(1, self.heads, 1, 1) * torch.log1p(pos).view(1, 1, 1, K)
        logits = logits + recency_bias

        has_any_h = hm.any(dim=1, keepdim=True)
        safe_hm = torch.where(has_any_h, hm, torch.ones_like(hm))
        logits = logits.masked_fill((~safe_hm).unsqueeze(1).unsqueeze(2), -1e4)
        attn = torch.softmax(logits, dim=-1)
        attn = attn * has_any_h.unsqueeze(1).unsqueeze(2).to(attn.dtype)
        attn = self.drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, M, D)
        return c + self.drop(self.proj(out))


class OmniRankerV5(nn.Module):
    """Full-List Pairwise-Biased Cold/Warm Soft-MoE Ranker with In-Network Future Trajectory."""

    def __init__(
        self,
        d: int = 384,
        heads: int = 8,
        n_hist_layers: int = 2,
        n_cand_layers: int = 4,
        dropout: float = 0.05,
        pop_dim: int = 12,
        x2_dim: int = 47,
        cf_dim: int = 18,
        moda_dim: int = 30,
        v3_dim: int = 44,
        n_cats: int = 64,
        n_etypes: int = 16,
        n_esrcs: int = 40,
        diff_head: bool = True,
    ):
        super().__init__()
        self.d = d
        self.heads = heads
        self.diff_head = diff_head

        self.cat_emb = nn.Embedding(n_cats, 32)
        self.etype_emb = nn.Embedding(n_etypes, 16)
        self.esrc_emb = nn.Embedding(n_esrcs, 16)

        h_in_dim = 128 + 32 + 16 + 16 + 2
        self.hist_in = nn.Sequential(nn.LayerNorm(h_in_dim), nn.Linear(h_in_dim, d), nn.GELU(), nn.Linear(d, d))
        h_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=heads,
            dim_feedforward=d * 2,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.hist_enc = nn.TransformerEncoder(h_layer, num_layers=n_hist_layers)

        cold_in_dim = 128 + 128 + 32 + 5 + N_OMNI_CTX + 4
        self.cold_in = nn.Sequential(nn.LayerNorm(cold_in_dim), nn.Linear(cold_in_dim, d), nn.GELU(), nn.Linear(d, d))

        self.pair_mlp = nn.Sequential(
            nn.Linear(6, 32),
            nn.GELU(),
            nn.Linear(32, heads),
        )

        self.cross_layers = nn.ModuleList([MultiScaleRecencyCrossAttn(d, heads, dropout) for _ in range(2)])
        self.cand_layers = nn.ModuleList([PairwiseBiasedCandBlock(d, heads, dropout) for _ in range(n_cand_layers)])

        self.cold_norm = nn.LayerNorm(d)
        self.cold_head = nn.Linear(d, 1)

        warm_in_dim = pop_dim + x2_dim + cf_dim + moda_dim + v3_dim + N_OMNI_FUT
        self.warm_proj = nn.Sequential(
            nn.LayerNorm(warm_in_dim),
            nn.Linear(warm_in_dim, d // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d // 2, d // 2),
        )
        self.warm_fuse = nn.Sequential(
            nn.LayerNorm(d + d // 2),
            nn.Linear(d + d // 2, d // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d // 2, 1),
        )

        nn.init.zeros_(self.warm_fuse[-1].weight)
        nn.init.zeros_(self.warm_fuse[-1].bias)

        self.row_gate = nn.Sequential(
            nn.LayerNorm(d + 4),
            nn.Linear(d + 4, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        self.order_head = nn.Linear(d, 1)

        self.pal_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.pal_mlp[-1].weight)
        nn.init.zeros_(self.pal_mlp[-1].bias)

        if diff_head:
            self.diff_net = nn.Sequential(
                nn.Linear(128 + d + 1, 256),
                nn.GELU(),
                nn.Linear(256, 256),
                nn.GELU(),
                nn.Linear(256, 128),
            )

    def _compute_pair_bias(self, b: dict) -> torch.Tensor:
        """Compute [B, H, M, M] pairwise relational bias over all candidates in the feed."""
        ce = b['c_emb']
        ce_n = F.normalize(ce, dim=-1, eps=1e-6)
        cos_ij = torch.matmul(ce_n, ce_n.transpose(-2, -1))
        dup_ij = (cos_ij > 0.95).to(ce.dtype)
        cat = b['c_cat']
        same_cat = (cat.unsqueeze(2) == cat.unsqueeze(1)).to(ce.dtype)
        cf = b['c_f']
        df1 = torch.clamp(cf[:, :, 0:1] - cf[:, :, 0:1].transpose(1, 2), -5.0, 5.0)
        abs_df4 = torch.clamp((cf[:, :, 3:4] - cf[:, :, 3:4].transpose(1, 2)).abs(), 0.0, 5.0)
        df5 = torch.clamp(cf[:, :, 4:5] - cf[:, :, 4:5].transpose(1, 2), -5.0, 5.0)
        pair_f = torch.stack([cos_ij, dup_ij, same_cat, abs_df4, df1, df5], dim=-1)
        return self.pair_mlp(pair_f).permute(0, 3, 1, 2).contiguous()

    def _encode_history(self, b: dict) -> tuple[torch.Tensor, torch.Tensor]:
        hm = b['hm']
        B, K = hm.shape
        if K == 0:
            return torch.zeros((B, 0, self.d), device=hm.device, dtype=b['c_emb'].dtype), torch.zeros(
                (B, self.d), device=hm.device, dtype=b['c_emb'].dtype
            )
        he = b['h_emb']
        hcat = self.cat_emb(b['h_cat'].clamp(0, self.cat_emb.num_embeddings - 1))
        ht = self.etype_emb(b['h_type'].clamp(0, self.etype_emb.num_embeddings - 1))
        hs = self.esrc_emb(b['h_src'].clamp(0, self.esrc_emb.num_embeddings - 1))
        pos = torch.log1p(torch.arange(K, device=hm.device, dtype=he.dtype)).view(1, K, 1).expand(B, K, 1) / 5.55
        hhas = b['h_has'].unsqueeze(-1).to(he.dtype)
        h_in = torch.cat([he, hcat, ht, hs, pos, hhas], dim=-1)
        h = self.hist_in(h_in)

        has_any = hm.any(dim=1, keepdim=True)
        safe_hm = torch.where(has_any, hm, torch.ones_like(hm))
        h = self.hist_enc(h, src_key_padding_mask=~safe_hm)
        h = h * hm.unsqueeze(-1).to(h.dtype)

        denom = hm.sum(dim=1, keepdim=True).clamp(min=1).to(h.dtype)
        u_tok = h.sum(dim=1) / denom
        return h, u_tok

    def forward(self, b: dict, return_aux: bool = False):
        cm = b['cm']
        B, M = cm.shape
        dtype = b['c_emb'].dtype

        h_seq, u_tok = self._encode_history(b)

        u_exp = b['u_emb'].unsqueeze(1).expand(B, M, -1)
        c_cat_e = self.cat_emb(b['c_cat'].clamp(0, self.cat_emb.num_embeddings - 1))
        log_m = torch.log1p(cm.sum(dim=1, keepdim=True).to(dtype)).unsqueeze(-1).expand(B, M, 1) / 5.7
        log_h = torch.log1p(b['hm'].sum(dim=1, keepdim=True).to(dtype)).unsqueeze(-1).expand(B, M, 1) / 5.55
        uid0 = b['uid0'].view(B, 1, 1).expand(B, M, 1).to(dtype)
        chas = b['c_has'].unsqueeze(-1).to(dtype)
        omni_ctx = b['omni_ctx'].to(dtype)

        c_cold_in = torch.cat(
            [b['c_emb'], u_exp, c_cat_e, b['c_f'].to(dtype), omni_ctx, log_m, log_h, uid0, chas], dim=-1
        )
        c = self.cold_in(c_cold_in) * cm.unsqueeze(-1).to(dtype)

        pair_bias = self._compute_pair_bias(b)
        for idx, cand_blk in enumerate(self.cand_layers):
            if idx < len(self.cross_layers):
                c = self.cross_layers[idx](c, h_seq, b['hm'])
            c = cand_blk(c, cm, pair_bias)

        h_cold = self.cold_norm(c)
        s_cold = self.cold_head(h_cold).squeeze(-1)

        warm_cat = torch.cat(
            [
                b['pop'].to(dtype),
                b['x2'].to(dtype),
                b['cf'].to(dtype),
                b['moda'].to(dtype),
                b['v3'].to(dtype),
                b['omni_fut'].to(dtype),
            ],
            dim=-1,
        )
        w_feat = self.warm_proj(warm_cat)
        s_warm_delta = self.warm_fuse(torch.cat([h_cold, w_feat], dim=-1)).squeeze(-1)

        is_cold = b['is_cold'].unsqueeze(-1).to(dtype)
        has_fut = (b['omni_fut'][:, :, 0:1].abs() > 0.5).to(dtype)
        gate_in = torch.cat([h_cold, is_cold, has_fut, log_m, log_h], dim=-1)
        g = torch.sigmoid(self.row_gate(gate_in)).squeeze(-1)

        score = (s_cold + g * s_warm_delta) * cm.to(dtype)
        if not return_aux:
            return score
        order = self.order_head(h_cold).squeeze(-1) * cm.to(dtype)
        return score, order, u_tok

    def exposure_truncation_bias(self, b: dict) -> torch.Tensor:
        """Training-only PAL + L27 #1 last-item truncation bias (strictly NOT called at inference!)."""
        pos = b['pos'].to(b['c_emb'].dtype)
        cm = b['cm']
        max_pos = pos.masked_fill(~cm, -1.0).max(dim=1, keepdim=True).values.clamp(min=0.0)
        is_last = ((pos >= max_pos - 0.5) & cm).to(pos.dtype)
        from_end = torch.log1p((max_pos - pos).clamp(min=0.0)) / 5.7
        log_pos = torch.log1p(pos.clamp(min=0.0)) / 5.7
        rel_pos = pos / max_pos.clamp(min=1.0)
        feats = torch.stack([log_pos, rel_pos, from_end, is_last], dim=-1)
        return self.pal_mlp(feats).squeeze(-1) * cm.to(pos.dtype)

    def diff_aux_loss(self, b: dict, u_tok: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
        """I515 training-only DreamRec flow-matching diffusion loss on clicked candidate embedding."""
        if not self.diff_head:
            return u_tok.new_zeros(())
        tgt = b['tgt'] * b['cm'].to(b['tgt'].dtype)
        has_pos = tgt.sum(dim=1) > 0.5
        if not has_pos.any():
            return u_tok.new_zeros(())

        w = tgt[has_pos] / tgt[has_pos].sum(dim=1, keepdim=True).clamp(min=1.0)
        x1 = F.normalize(torch.bmm(w.unsqueeze(1), b['c_emb'][has_pos]).squeeze(1), dim=-1, eps=1e-6)
        u = u_tok[has_pos]
        B = x1.shape[0]
        t = torch.rand((B, 1), device=x1.device, dtype=x1.dtype, generator=gen)
        x0 = torch.randn(x1.shape, device=x1.device, dtype=x1.dtype, generator=gen)
        xt = (1.0 - t) * x0 + t * x1
        v_pred = self.diff_net(torch.cat([xt, u, t], dim=-1))
        return F.mse_loss(v_pred, x1 - x0)
