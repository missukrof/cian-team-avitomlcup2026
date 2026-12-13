from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from recipes_0400.common.constants import (
    AGE_PROX_TOL,
    EMB_DIM,
    MAX_HIST,
    N_CATS,
    N_MASS,
    N_SRC,
    N_TYP,
    NEAR_DUP_COS_THR,
)
from recipes_0400.r1_unified_fusion.agepop_12d import N_POP_FEATURES
from recipes_0400.r1_unified_fusion.causal_cfcand import N_CF_FEATURES
from recipes_0400.r1_unified_fusion.model_fusion import (
    NEG,
    FusionJoint,
    FusionXDec,
    WideZeroTower,
    compute_mass_flags,
    numeric_harmonics,
    unit_vec,
    within_cat_z,
)
from recipes_0400.r1_unified_fusion.x2_hist_ext import N_X2_EXT_FEATURES
from recipes_0400.v2_0406.module_a_features import N_MODA_FEATURES
from ln.x2 import FI


def future_targets(x2, moda):
    """Predict an actual later impression and a later history mention separately."""
    shown = x2[..., FI['x2_n_all']] > 0
    if moda is not None:
        shown = shown | (moda[..., 10] > 0.5)
    mentioned = x2[..., 46] > 0.5 if x2.shape[-1] > 46 else torch.zeros_like(shown)
    return torch.stack([shown, mentioned], dim=-1).float()


N_UEMB_PERP_FEATURES = 5


def compute_uemb_perp_features(
    u_emb: torch.Tensor,
    h_emb: torch.Tensor,
    h_has: torch.Tensor,
    c_emb: torch.Tensor,
    c_has: torch.Tensor,
    lam: float = 0.05,
) -> torch.Tensor:
    B, M, D = c_emb.shape
    u = unit_vec(u_emb.float())
    u_ok = (u_emb.float().pow(2).sum(-1, keepdim=True) > 1e-6).float()
    u = u * u_ok

    Hm = h_has.unsqueeze(-1).float()
    Hn = unit_vec(h_emb.float()) * Hm
    Cn = unit_vec(c_emb.float()) * c_has.unsqueeze(-1).float()

    gram = torch.bmm(Hn.transpose(1, 2), Hn)
    eye = torch.eye(D, device=u.device, dtype=torch.float32).unsqueeze(0)
    A = gram + lam * eye

    x = torch.linalg.solve(A, u.unsqueeze(-1)).squeeze(-1)
    u_perp = lam * x
    u_par = u - u_perp

    perp_norm = u_perp.pow(2).sum(-1, keepdim=True).add(1e-8).sqrt().clamp(0.0, 1.0) * u_ok
    u_perp_unit = u_perp / perp_norm.clamp_min(1e-4)
    u_par_norm = u_par.pow(2).sum(-1, keepdim=True).add(1e-8).sqrt()
    u_par_unit = torch.where(u_par_norm > 1e-4, u_par / u_par_norm.clamp_min(1e-4), torch.zeros_like(u_par))

    cos_u = torch.bmm(Cn, u.unsqueeze(-1)).squeeze(-1)
    cos_par = torch.bmm(Cn, u_par_unit.unsqueeze(-1)).squeeze(-1)
    cos_perp = torch.bmm(Cn, u_perp_unit.unsqueeze(-1)).squeeze(-1)
    pn_exp = perp_norm.expand(B, M)
    c_ok = c_has.float()

    feats = torch.stack(
        [
            cos_u,
            cos_par,
            cos_perp,
            pn_exp,
            cos_perp * pn_exp,
        ],
        dim=-1,
    ) * c_ok.unsqueeze(-1)
    return feats


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = xf.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (xf * rms).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d: int, mult: float = 2.5, drop: float = 0.05):
        super().__init__()
        h = int(round(d * mult / 16)) * 16
        self.w12 = nn.Linear(d, 2 * h, bias=False)
        self.w3 = nn.Linear(h, d, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class ActionPieceHistoryEncoder(nn.Module):
    """ActionPiece-style contextualized history tokenizer."""

    def __init__(self, d: int):
        super().__init__()
        self.emb_proj = nn.Linear(EMB_DIM, d)
        self.cat_emb = nn.Embedding(N_CATS + 2, d // 4)
        self.typ_emb = nn.Embedding(N_TYP + 2, d // 4)
        self.src_emb = nn.Embedding(N_SRC + 2, d // 4)
        self.pos_emb = nn.Embedding(MAX_HIST + 4, d // 4)
        ctx_in = d + 4 * (d // 4) + 1
        self.gate = nn.Linear(ctx_in, d)
        self.val = nn.Linear(ctx_in, d)
        self.norm = RMSNorm(d)

    def forward(
        self,
        h_emb: torch.Tensor,
        h_cat: torch.Tensor,
        h_typ: torch.Tensor,
        h_src: torch.Tensor,
        h_has: torch.Tensor,
        hm: torch.Tensor,
    ) -> torch.Tensor:
        B, H, _ = h_emb.shape
        pos_idx = torch.arange(H, device=h_emb.device).clamp(0, MAX_HIST + 3).unsqueeze(0).expand(B, H)
        x = torch.cat(
            [
                self.emb_proj(h_emb),
                self.cat_emb(h_cat.clamp(0, N_CATS + 1)),
                self.typ_emb(h_typ.clamp(0, N_TYP + 1)),
                self.src_emb(h_src.clamp(0, N_SRC + 1)),
                self.pos_emb(pos_idx),
                h_has.unsqueeze(-1).to(h_emb.dtype),
            ],
            dim=-1,
        )
        out = self.norm(F.silu(self.gate(x)) * self.val(x))
        return out * hm.unsqueeze(-1).to(out.dtype)


class HSTUBlock(nn.Module):
    """HSTU: pointwise SiLU-gated attention (no softmax dilution) + relative recency bias."""

    def __init__(self, d: int, n_heads: int = 8, max_rel: int = MAX_HIST + 4, drop: float = 0.05):
        super().__init__()
        assert d % n_heads == 0
        self.d = d
        self.nh = n_heads
        self.dh = d // n_heads
        self.max_rel = max_rel
        self.norm1 = RMSNorm(d)
        self.uvqk = nn.Linear(d, 4 * d, bias=False)
        self.rel_bias = nn.Embedding(2 * max_rel + 1, n_heads)
        self.out_norm = RMSNorm(d)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.ffn = SwiGLU(d, mult=2.5, drop=drop)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        u, v, q, k = self.uvqk(h).chunk(4, dim=-1)
        u = F.silu(u)
        q = q.view(B, L, self.nh, self.dh).transpose(1, 2)
        k = k.view(B, L, self.nh, self.dh).transpose(1, 2)
        v = v.view(B, L, self.nh, self.dh).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)
        pos = torch.arange(L, device=x.device)
        rel = (pos[:, None] - pos[None, :]).clamp(-self.max_rel, self.max_rel) + self.max_rel
        rb = self.rel_bias(rel).permute(2, 0, 1).unsqueeze(0)
        logits = logits + rb

        km = mask.unsqueeze(1).unsqueeze(2).to(logits.dtype)
        denom = mask.sum(dim=-1, keepdim=True).clamp_min(1.0).view(B, 1, 1, 1).to(logits.dtype)
        attn = (F.silu(logits) * km) / denom
        attn = self.drop(attn)

        agg = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
        y = self.out_proj(self.out_norm(agg) * u)
        x = x + self.drop(y)
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x * mask.unsqueeze(-1).to(x.dtype)


class CrossHistBlock(nn.Module):
    """Cross-attention block from candidates to encoded HSTU history states."""

    def __init__(self, d: int, n_heads: int = 8, drop: float = 0.05):
        super().__init__()
        self.norm_q = RMSNorm(d)
        self.norm_kv = RMSNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=drop, batch_first=True)
        self.norm2 = RMSNorm(d)
        self.ffn = SwiGLU(d, mult=2.0, drop=drop)
        self.drop = nn.Dropout(drop)

    def forward(self, c: torch.Tensor, h: torch.Tensor, cm: torch.Tensor, hm: torch.Tensor) -> torch.Tensor:
        has_any_h = hm.any(dim=1)
        if not has_any_h.any():
            return c
        q = self.norm_q(c)
        kv = self.norm_kv(h)

        safe_hm = hm.clone()
        safe_hm[~has_any_h, 0] = True
        out, _ = self.attn(q, kv, kv, key_padding_mask=~safe_hm, need_weights=False)
        out = out * has_any_h.view(-1, 1, 1).to(out.dtype)
        c = c + self.drop(out)
        c = c + self.drop(self.ffn(self.norm2(c)))
        return c * cm.unsqueeze(-1).to(c.dtype)


class RelationalCandidateBlock(nn.Module):
    """SetRank / RankFormer cross-candidate block with explicit pairwise relational bias."""

    def __init__(self, d: int, n_heads: int = 8, n_rel: int = 4, drop: float = 0.05):
        super().__init__()
        assert d % n_heads == 0
        self.nh = n_heads
        self.dh = d // n_heads
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.rel_proj = nn.Linear(n_rel, n_heads, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.ffn = SwiGLU(d, mult=2.5, drop=drop)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, cm: torch.Tensor, rel_feat: torch.Tensor) -> torch.Tensor:

        B, M, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, M, self.nh, self.dh).transpose(1, 2)
        k = k.view(B, M, self.nh, self.dh).transpose(1, 2)
        v = v.view(B, M, self.nh, self.dh).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)
        rb = self.rel_proj(rel_feat).permute(0, 3, 1, 2)
        logits = logits + rb
        logits = logits.masked_fill(~cm.unsqueeze(1).unsqueeze(2), NEG)
        attn = self.drop(F.softmax(logits.float(), dim=-1).to(x.dtype))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, M, D)
        x = x + self.drop(self.out_proj(out))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x * cm.unsqueeze(-1).to(x.dtype)


class HSTURankFormer(nn.Module):
    """Full HSTU + ActionPiece + GPU uemb_perp_H + SetRank/RankFormer + Module A V2 architecture."""

    def __init__(
        self,
        d: int = 384,
        n_heads: int = 8,
        n_hstu_layers: int = 2,
        n_cross_layers: int = 2,
        n_cand_layers: int = 4,
        k_pop: int = N_POP_FEATURES,
        k_x2: int = N_X2_EXT_FEATURES,
        k_cf: int = N_CF_FEATURES,
        k_moda: int = N_MODA_FEATURES,
        drop: float = 0.05,
    ):
        super().__init__()
        self.d = d
        self.hist_enc = ActionPieceHistoryEncoder(d)
        self.hstu_layers = nn.ModuleList([HSTUBlock(d, n_heads=n_heads, drop=drop) for _ in range(n_hstu_layers)])

        self.c_cat_emb = nn.Embedding(N_CATS + 2, d // 4)

        base_in = EMB_DIM + EMB_DIM + 40 + 7 + N_MASS + N_UEMB_PERP_FEATURES + 4 + (d // 4)
        self.cand_in = nn.Sequential(
            nn.Linear(base_in, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        self.pop_tower = WideZeroTower(k_pop, d)
        self.x2_tower = WideZeroTower(k_x2, d)
        self.cf_tower = WideZeroTower(k_cf, d)
        self.moda_tower = WideZeroTower(k_moda, d)

        self.cross_layers = nn.ModuleList(
            [CrossHistBlock(d, n_heads=n_heads, drop=drop) for _ in range(n_cross_layers)]
        )
        self.cand_layers = nn.ModuleList(
            [RelationalCandidateBlock(d, n_heads=n_heads, n_rel=4, drop=drop) for _ in range(n_cand_layers)]
        )

        self.list_gate = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d))
        self.final_norm = RMSNorm(d)

        self.score_head = nn.Linear(d, 1)
        self.wcat_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.order_head = nn.Linear(d, 1)
        self.cat_head = nn.Linear(d, N_CATS)
        self.ssl_head = nn.Linear(d, EMB_DIM)
        self.future_x2_head = nn.Linear(d, 2)
        self._last_c: torch.Tensor | None = None

    def _build_rel_matrix(
        self, c_emb: torch.Tensor, c_cat: torch.Tensor, f: torch.Tensor, cm: torch.Tensor
    ) -> torch.Tensor:
        """Build [B, M, M, 4]: [cos(e_i, e_j), same_cat, same_dup_group, (f1_i - f1_j)]."""
        cn = unit_vec(c_emb.float())
        cos = torch.bmm(cn, cn.transpose(1, 2))
        same_cat = (c_cat.unsqueeze(2) == c_cat.unsqueeze(1)).float()
        f4 = f[..., 3].float()
        df4_near = ((f4.unsqueeze(2) - f4.unsqueeze(1)).abs() <= AGE_PROX_TOL).float()
        near_dup = same_cat * df4_near * (cos >= NEAR_DUP_COS_THR).float()
        f1 = f[..., 0].float()
        df1 = (f1.unsqueeze(2) - f1.unsqueeze(1)).clamp(-1.0, 1.0)
        pair_m = (cm.unsqueeze(2) & cm.unsqueeze(1)).float()
        return torch.stack([cos, same_cat, near_dup, df1], dim=-1).to(c_emb.dtype) * pair_m.unsqueeze(-1).to(
            c_emb.dtype
        )

    def forward(self, b: dict, return_aux: bool = False):
        cm = b['cm']
        hm = b['hm']
        B, M = cm.shape

        h = self.hist_enc(b['h_emb'], b['h_cat'], b['h_typ'], b['h_src'], b['h_has'], hm)
        for blk in self.hstu_layers:
            h = blk(h, hm)

        u_perp = compute_uemb_perp_features(b['u_emb'], b['h_emb'], b['h_has'], b['c_emb'], b['c_has'])
        harm = numeric_harmonics(b['f'], cm)
        wcz = within_cat_z(b['f'], b['c_cat'], cm)
        mfl = compute_mass_flags(b['f'], cm)

        h_len = hm.sum(dim=1, keepdim=True).float()
        log_h = torch.log1p(h_len) / 5.0
        log_m = torch.log1p(cm.sum(dim=1, keepdim=True).float()) / 6.0
        u0 = b['is_user0'].float().unsqueeze(-1)
        dom = b['dom'].float().unsqueeze(-1)
        gflags = torch.cat([u0, u0 * log_h, log_m, dom], dim=-1).unsqueeze(1).expand(B, M, 4)

        u_exp = b['u_emb'].unsqueeze(1).expand(B, M, EMB_DIM)
        c_in = torch.cat(
            [
                b['c_emb'],
                u_exp,
                harm.to(b['c_emb'].dtype),
                wcz.to(b['c_emb'].dtype),
                mfl.to(b['c_emb'].dtype),
                u_perp.to(b['c_emb'].dtype),
                gflags.to(b['c_emb'].dtype),
                self.c_cat_emb(b['c_cat'].clamp(0, N_CATS + 1)),
            ],
            dim=-1,
        )
        c = self.cand_in(c_in)

        if b.get('pop') is not None:
            c = c + self.pop_tower(b['pop'].to(c.dtype))
        if b.get('x2') is not None:
            c = c + self.x2_tower(b['x2'].to(c.dtype))
        if b.get('cf') is not None:
            c = c + self.cf_tower(b['cf'].to(c.dtype))
        if b.get('moda') is not None:
            c = c + self.moda_tower(b['moda'].to(c.dtype))
        c = c * cm.unsqueeze(-1).to(c.dtype)

        for blk in self.cross_layers:
            c = blk(c, h, cm, hm)

        rel = self._build_rel_matrix(b['c_emb'], b['c_cat'], b['f'], cm)
        for blk in self.cand_layers:
            c = blk(c, cm, rel)

        cnt = cm.sum(dim=1, keepdim=True).clamp_min(1.0).unsqueeze(-1).to(c.dtype)
        list_ctx = (c * cm.unsqueeze(-1).to(c.dtype)).sum(dim=1, keepdim=True) / cnt
        c = self.final_norm(c + self.list_gate(torch.cat([c, list_ctx.expand_as(c)], dim=-1)))
        self._last_c = c

        score = (self.score_head(c) + 0.5 * self.wcat_head(c)).squeeze(-1)
        score = score.masked_fill(~cm, NEG)
        if not return_aux:
            return score
        order = self.order_head(c).squeeze(-1).masked_fill(~cm, NEG)
        return score, order

    def ssl_loss(
        self, b: dict, gen: torch.Generator | None = None, rate: float = 0.15, temp: float = 0.1, max_n: int = 2048
    ) -> torch.Tensor:
        """Masked-history InfoNCE SSL over HSTU history encoder (works on train AND unlabeled val/test!)."""
        hv = b['h_has'] & b['hm']
        if hv.sum() < 4:
            return b['c_emb'].new_zeros(())
        rnd = torch.rand(hv.shape, device=hv.device, generator=gen)
        sel = hv & (rnd < rate)
        if sel.sum() < 2:
            return b['c_emb'].new_zeros(())
        h_emb_m = b['h_emb'].masked_fill(sel.unsqueeze(-1), 0.0)
        h_has_m = b['h_has'] & (~sel)
        h_enc = self.hist_enc(h_emb_m, b['h_cat'], b['h_typ'], b['h_src'], h_has_m, b['hm'])
        for blk in self.hstu_layers:
            h_enc = blk(h_enc, b['hm'])
        pred = unit_vec(self.ssl_head(h_enc)[sel].float())
        tgt = unit_vec(b['h_emb'][sel].float())
        if pred.shape[0] > max_n:
            pred = pred[:max_n]
            tgt = tgt[:max_n]
        logits = (pred @ tgt.T) / temp
        labels = torch.arange(pred.shape[0], device=pred.device)
        return F.cross_entropy(logits, labels)

    def future_x2_loss(self, b: dict) -> torch.Tensor:
        """Unsupervised test-domain future-demand loss: mask future X2/modA at input and predict future demand."""
        x2 = b.get('x2')
        if x2 is None or not b['cm'].any():
            return b['c_emb'].new_zeros(())
        moda = b.get('moda')
        tgt = future_targets(x2, moda)

        bm = dict(b)
        x2_m = x2.clone()
        x2_m[..., 6:] = 0.0
        bm['x2'] = x2_m
        if moda is not None and moda.shape[-1] >= 22:
            moda_m = moda.clone()
            moda_m[..., 10:22] = 0.0
            bm['moda'] = moda_m

        self.forward(bm, return_aux=False)
        logits = self.future_x2_head(self._last_c)
        cm = b['cm']
        return F.binary_cross_entropy_with_logits(logits[cm].float(), tgt[cm].float())


class FusionV2Wrapper(nn.Module):
    def __init__(self, arch: str = 'xdec_v2', d: int = 384, v3_dim: int = 0, pal_pos_bias: bool = False):
        super().__init__()
        self.v3_dim = int(v3_dim)
        self.pal_pos_bias = bool(pal_pos_bias)
        x2_total = N_X2_EXT_FEATURES + N_MODA_FEATURES + N_UEMB_PERP_FEATURES + self.v3_dim
        if arch == 'xdec_v2':
            self.backbone = FusionXDec(d=d, x2_dim=x2_total)
        elif arch == 'joint_v2':
            self.backbone = FusionJoint(d=d, x2_dim=x2_total)
        else:
            raise ValueError(f'Unknown FusionV2Wrapper arch: {arch}')
        self.future_x2_head = nn.Linear(d, 2)
        if self.pal_pos_bias:
            self.pal_pos_emb = nn.Embedding(257, 16)
            self.pal_exam_head = nn.Sequential(
                nn.Linear(18, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.pal_exam_head[-1].weight)
            nn.init.zeros_(self.pal_exam_head[-1].bias)
        self._hook_c: torch.Tensor | None = None
        self.backbone.cat_res_head[0].register_forward_hook(self._save_c_hook)

    def _save_c_hook(self, _mod, _inp, out):
        self._hook_c = out

    def _augment_batch(self, b: dict) -> dict:
        u_perp = compute_uemb_perp_features(b['u_emb'], b['h_emb'], b['h_has'], b['c_emb'], b['c_has'])
        B, M = b['cm'].shape
        x2 = b.get('x2')
        if x2 is None:
            x2 = u_perp.new_zeros(B, M, N_X2_EXT_FEATURES)
        moda = b.get('moda')
        if moda is None:
            moda = u_perp.new_zeros(B, M, N_MODA_FEATURES)
        parts = [x2.float(), moda.float(), u_perp.float()]
        if self.v3_dim > 0:
            v3 = b.get('v3')
            if v3 is None:
                v3 = u_perp.new_zeros(B, M, self.v3_dim)
            parts.append(v3.float())
        b2 = dict(b)
        b2['x2'] = torch.cat(parts, dim=-1)
        return b2

    def pal_exam_bias(self, b: dict) -> torch.Tensor:
        """Train-only PAL examination bias b(pos, dom, logM); strictly bypassed at val/test inference."""
        B, M = b['cm'].shape
        if not self.pal_pos_bias:
            return b['c_emb'].new_zeros((B, M))
        pos = b['pos']
        valid_pos = b['cm'] & (pos >= 0)
        pos_idx = torch.where(valid_pos, pos.clamp(0, 255).long(), torch.full_like(pos, 256, dtype=torch.long))
        p_e = self.pal_pos_emb(pos_idx)
        dom_e = b['dom'].float().view(B, 1, 1).expand(B, M, 1)
        log_m = torch.log1p(b['cm'].sum(dim=-1, keepdim=True).float()).unsqueeze(-1).expand(B, M, 1) / 5.0
        inp = torch.cat([p_e, dom_e, log_m], dim=-1)
        bias = self.pal_exam_head(inp).squeeze(-1).clamp(-3.0, 3.0)
        return bias * valid_pos.to(bias.dtype)

    def forward(self, b: dict, return_aux: bool = False):
        return self.backbone(self._augment_batch(b), return_aux=return_aux)

    def ssl_loss(
        self, b: dict, gen: torch.Generator | None = None, rate: float = 0.15, temp: float = 0.1, max_n: int = 2048
    ):
        out = self.backbone.ssl_loss(b, gen=gen, rate=rate, temp=temp, max_n=max_n)
        return b['c_emb'].new_zeros(()) if out is None else out

    def future_x2_loss(self, b: dict) -> torch.Tensor:
        x2 = b.get('x2')
        if x2 is None or not b['cm'].any():
            return b['c_emb'].new_zeros(())
        moda = b.get('moda')
        tgt = future_targets(x2, moda)

        bm = dict(b)
        x2_m = x2.clone()
        x2_m[..., 6:] = 0.0
        bm['x2'] = x2_m
        if moda is not None and moda.shape[-1] >= 22:
            moda_m = moda.clone()
            moda_m[..., 10:22] = 0.0
            bm['moda'] = moda_m
        v3 = b.get('v3')
        if v3 is not None and v3.shape[-1] >= 28:
            v3_m = v3.clone()
            v3_m[..., 8:28] = 0.0
            bm['v3'] = v3_m

        self.forward(bm, return_aux=False)
        if self._hook_c is None:
            return b['c_emb'].new_zeros(())
        logits = self.future_x2_head(self._hook_c)
        cm = b['cm']
        return F.binary_cross_entropy_with_logits(logits[cm].float(), tgt[cm].float())


def build_v2_model(arch: str, d: int = 384, v3_dim: int = 0, pal_pos_bias: bool = False) -> nn.Module:
    if arch == 'hstu_rf':
        return HSTURankFormer(d=d)
    if arch in ('xdec_v2', 'joint_v2'):
        return FusionV2Wrapper(arch=arch, d=d, v3_dim=v3_dim, pal_pos_bias=pal_pos_bias)
    raise ValueError(f'Unsupported arch: {arch}')
