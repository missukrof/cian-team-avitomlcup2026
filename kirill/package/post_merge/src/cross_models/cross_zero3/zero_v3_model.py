"""Zero-distillation (0% teacher) base feature engine, dense losses, and TabR-Conv V3.2-Zero ranker."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as fn

from triton_zero_kernels import HAS_TRITON, fused_etype_stats_triton


PADDING_LOGIT = -1e4
N_CATEGORIES = 64
N_EVENT_TYPES = 10
N_EVENT_SOURCES = 32
EMBEDDING_DIM = 128
EMB_SCALE = 11.3
EMB_INIT_STD = 0.02

N_LSIM_HEADS = 4
LSIM_DIM = 32
LSIM_INIT_ALPHA = 4.0

AB23_KEEP_COLS = tuple(col for col in range(24) if col != 22)
AB23_RANK_COLS = (1, 3, 5, 6, 9, 11, 14, 15)
AB_HAS_HIST_COL = 13
N_AB23_DENSE = len(AB23_KEEP_COLS) + 2 * len(AB23_RANK_COLS)  # 39

N_CLASSIC_RAW = 41
CLASSIC_RANK_COLS = (0, 1, 4, 8, 16, 17, 24, 38)
N_CLASSIC_DENSE = N_CLASSIC_RAW + 2 * len(CLASSIC_RANK_COLS)  # 57

N_F5W_RAW = 22
F5W_RANK_COLS = (0, 5, 7, 11, 12, 18)
F5W_CAT_COLS = (0, 11)
N_F5W_DENSE = N_F5W_RAW + 2 * len(F5W_RANK_COLS) + len(F5W_CAT_COLS)  # 36
F5W_HAS_NEXT_COL = 19
F5W_HAS_PREV_COL = 20

N_IST_RAW = 6
IST_RANK_COLS = (0, 2, 3, 4)
N_IST_DENSE = N_IST_RAW + 2 * len(IST_RANK_COLS) + 2  # 16
IST_PRIOR = (0.0, 0.0, 1.0, 0.4, 0.0, 0.0)
IST_KEEP_EXPO = (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

N_DF_RAW = 4
N_DF_DENSE = 8  # df1, df3, has_prev1, has_prev3 + feed_z/rank on df1, df3

N_SASHA_CF_RAW = 18
SASHA_CF_RANK_COLS = (0, 2, 4, 8, 12, 15)
N_SASHA_CF_DENSE = N_SASHA_CF_RAW + 2 * len(SASHA_CF_RANK_COLS)  # 30

N_SASHA_POP_RAW = 6
SASHA_POP_RANK_COLS = (0, 1, 2, 3, 4, 5)
N_SASHA_POP_DENSE = N_SASHA_POP_RAW + 2 * len(SASHA_POP_RANK_COLS)  # 18

N_SASHA_X2_RAW = 37
SASHA_X2_RANK_COLS = (0, 1, 2, 36)
N_SASHA_X2_DENSE = N_SASHA_X2_RAW + 2 * len(SASHA_X2_RANK_COLS)  # 45

# 46 (nn7d) + 46 (kp) + 12 (knn) + 34 (etype+funnel+ods) + 12 (satiation, 0 tfeat) + 30 (Fourier) + 8 (lsim)
N_CORE_DENSE = 188

SSL_TEMPERATURE = 0.07
TAIL_START_POS = 64


@dataclass(frozen=True)
class ZeroV3Config:
    """Hyper-parameters shared by TabR-Conv V3.2-Zero, UNet-DCN V3/V3.3-Zero, and PairGraph-2D V3.3-Zero."""

    d_model: int = 320
    n_heads: int = 8
    n_hist_layers: int = 2
    n_cand_layers: int = 4
    ffn_mult: int = 4
    dropout: float = 0.0
    hmax: int = 256
    tabr_slots: int = 16
    layer_scale_init: float = 0.20
    ab_feed_drop: float = 0.10
    ab_item_drop_min: float = 0.35
    ab_item_drop_max: float = 0.55
    classic_cf_feed_drop: float = 0.15
    classic_cf_item_min: float = 0.45
    classic_cf_item_max: float = 0.45
    classic_prev_feed_drop: float = 0.15
    f5_drop: float = 0.35
    cf_drop: float = 0.25
    pop_drop: float = 0.60
    x2_drop: float = 0.35
    hist_drop: float = 0.0
    use_ab: bool = True
    use_f5: bool = True
    use_classic: bool = False
    use_ist: bool = False
    use_df: bool = False
    use_sasha_cf: bool = False
    use_sasha_pop: bool = False
    use_sasha_x2: bool = False
    use_dom: bool = False
    n_unet_layers: int = 6
    dcn_layers: int = 3
    dcn_rank: int = 64
    ssl_mask_prob: float = 0.15
    ssl_cap: int = 4096
    grad_ckpt: bool = False
    qk_norm: bool = False
    tabr_key_scale: bool = False
    unet_tabr_v33: bool = False
    ist_drop_expo: bool = False
    use_triton_kernels: bool = False
    use_flex_attn: bool = False
    compile_feats: bool = False
    compile_blocks: bool = False

    def __post_init__(self) -> None:
        if self.use_f5 and self.use_sasha_x2:
            raise ValueError('Forbidden: cannot enable both f5w_4d (use_f5) and Sasha X2[37] (use_sasha_x2)')


def feed_z(values: Tensor, mask: Tensor) -> Tensor:
    """Per-feed standardized z-score clamped to [-6, 6] and masked."""
    weight = mask.float()
    count = weight.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (values * weight).sum(dim=1, keepdim=True) / count
    var = (((values - mean) ** 2) * weight).sum(dim=1, keepdim=True) / count
    return ((values - mean) / (var.sqrt() + 1e-4)).clamp(-6.0, 6.0) * weight


def feed_rank(values: Tensor, mask: Tensor) -> Tensor:
    """Per-feed percentile rank in [0, 1] over valid candidates."""
    filled = values.masked_fill(~mask, -1e9)
    rank = filled.argsort(dim=1).argsort(dim=1).float()
    count = mask.sum(dim=1, keepdim=True).float()
    rank = rank - (values.shape[1] - count)
    return (rank / (count - 1.0).clamp_min(1.0)).masked_fill(~mask, 0.0)


def within_cat_diff(values: Tensor, same_cat: Tensor, cat_cnt: Tensor, mask: Tensor) -> Tensor:
    """Within-category centered difference per feed; zero for singleton categories."""
    cat_mean = torch.einsum('bmn,bn->bm', same_cat, values) / cat_cnt
    return (values - cat_mean) * (cat_cnt > 1.5).float() * mask.float()


def build_item_tower(dim: int, dropout: float = 0.0) -> nn.Sequential:
    """Deep 3-layer item embedding tower: 128 -> 4*d -> 2*d -> d with GELU, LayerNorm, and dropout."""
    return nn.Sequential(
        nn.Linear(EMBEDDING_DIM, 4 * dim),
        nn.GELU(),
        nn.LayerNorm(4 * dim),
        nn.Dropout(dropout),
        nn.Linear(4 * dim, 2 * dim),
        nn.GELU(),
        nn.LayerNorm(2 * dim),
        nn.Dropout(dropout),
        nn.Linear(2 * dim, dim),
        nn.LayerNorm(dim),
    )


def build_user_tower(dim: int, dropout: float = 0.0) -> nn.Sequential:
    """2-layer user embedding tower: 128 -> 2*d -> d with GELU, LayerNorm, and dropout."""
    return nn.Sequential(
        nn.Linear(EMBEDDING_DIM, 2 * dim),
        nn.GELU(),
        nn.LayerNorm(2 * dim),
        nn.Dropout(dropout),
        nn.Linear(2 * dim, dim),
        nn.LayerNorm(dim),
    )


def build_zero_tower(in_dim: int, dim: int, dropout: float) -> nn.Sequential:
    """2-layer residual feature tower with zero-initialized output layer."""
    tower = nn.Sequential(nn.Linear(in_dim, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim))
    nn.init.zeros_(tower[3].weight)
    nn.init.zeros_(tower[3].bias)
    return tower


def scale_user_emb(ue_raw: Tensor) -> tuple[Tensor, Tensor]:
    """Safely L2-normalize user_emb and scale by 11.3 with zero-norm protection."""
    ue_f = ue_raw.float()
    has_ue = (ue_f.abs().sum(dim=-1, keepdim=True) > 1e-6).float()
    ue_unit = ue_f / ue_f.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return ue_unit * EMB_SCALE * has_ue, has_ue


def init_small_embeddings(modules: tuple[nn.Embedding, ...]) -> None:
    """Initialize categorical/positional embeddings with N(0, 0.02^2)."""
    for emb in modules:
        nn.init.normal_(emb.weight, mean=0.0, std=EMB_INIT_STD)


def init_lsim_cross_weights(n_layers: int, n_heads: int, alpha: float = LSIM_INIT_ALPHA) -> Tensor:
    """Create [L, n_heads, 4] attention bias weights initialized to alpha on head % 4."""
    weights = torch.zeros(n_layers, n_heads, N_LSIM_HEADS)
    for head_idx in range(n_heads):
        weights[:, head_idx, head_idx % N_LSIM_HEADS] = alpha
    return weights


class GatedAttn(nn.Module):
    """Multi-head QK-RMSNorm attention with elementwise sigmoid output gate."""

    def __init__(self, dim: int, heads: int, drop: float = 0.0) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.gate = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.drop = drop

    def forward(self, x: Tensor, mem: Tensor, mask: Tensor) -> Tensor:
        bsz, len_q, dim = x.shape
        len_k = mem.shape[1]
        query = self.q(x).view(bsz, len_q, self.heads, self.head_dim).transpose(1, 2)
        key_raw, val_raw = self.kv(mem).chunk(2, dim=-1)
        key_t = key_raw.view(bsz, len_k, self.heads, self.head_dim).transpose(1, 2)
        val_t = val_raw.view(bsz, len_k, self.heads, self.head_dim).transpose(1, 2)
        query = fn.rms_norm(query, (self.head_dim,), eps=1e-6)
        key_t = fn.rms_norm(key_t, (self.head_dim,), eps=1e-6)
        attn_drop = self.drop if self.training else 0.0
        out = fn.scaled_dot_product_attention(query, key_t, val_t, attn_mask=mask, dropout_p=attn_drop)
        merged = out.transpose(1, 2).reshape(bsz, len_q, dim)
        return self.o(merged * torch.sigmoid(self.gate(x)))


class FfnBlock(nn.Module):
    """Two-layer GELU feed-forward block."""

    def __init__(self, dim: int, mult: int = 4, drop: float = 0.0) -> None:
        super().__init__()
        self.a = nn.Linear(dim, mult * dim)
        self.b = nn.Linear(mult * dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        return self.b(self.drop(fn.gelu(self.a(x))))


class GatedHistLayer(nn.Module):
    """History encoder layer with GatedAttn and LayerScale."""

    def __init__(self, dim: int, heads: int, ffn_mult: int, drop: float, ls_init: float) -> None:
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.at = GatedAttn(dim, heads, drop)
        self.ls1 = nn.Parameter(torch.full((dim,), ls_init))
        self.n2 = nn.LayerNorm(dim)
        self.ff = FfnBlock(dim, ffn_mult, drop)
        self.ls2 = nn.Parameter(torch.full((dim,), ls_init))

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        normed = self.n1(x)
        x = x + self.ls1 * self.at(normed, normed, mask)
        return x + self.ls2 * self.ff(self.n2(x))


class GatedCandLayer(nn.Module):
    """Candidate listwise layer: gated self-attn (graph+lsim bias) + gated cross-attn (pbias+lsim) + FFN."""

    def __init__(self, dim: int, heads: int, ffn_mult: int, drop: float, ls_init: float) -> None:
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.at = GatedAttn(dim, heads, drop)
        self.ls1 = nn.Parameter(torch.full((dim,), ls_init))
        self.n2 = nn.LayerNorm(dim)
        self.ca = GatedAttn(dim, heads, drop)
        self.ls2 = nn.Parameter(torch.full((dim,), ls_init))
        self.n3 = nn.LayerNorm(dim)
        self.ff = FfnBlock(dim, ffn_mult, drop)
        self.ls3 = nn.Parameter(torch.full((dim,), ls_init))

    def forward(self, x: Tensor, cmask: Tensor, mem: Tensor, xmask: Tensor) -> Tensor:
        normed = self.n1(x)
        x = x + self.ls1 * self.at(normed, normed, cmask)
        x = x + self.ls2 * self.ca(self.n2(x), mem, xmask)
        return x + self.ls3 * self.ff(self.n3(x))


class MultiScaleSessionConv(nn.Module):
    """Multi-scale 1D depthwise temporal convolution (k=3 and k=7) over user history chronology."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.conv3 = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.conv7 = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, hist_tok: Tensor, hist_mask: Tensor) -> Tensor:
        masked = hist_tok * hist_mask[..., None].to(hist_tok.dtype)
        transposed = masked.transpose(1, 2)
        conv_out = fn.gelu(self.conv3(transposed) + self.conv7(transposed)).transpose(1, 2)
        return (masked + self.proj(conv_out)) * hist_mask[..., None].to(hist_tok.dtype)


# Адаптация блока HistoryRetrieval из avito_ranker/model/blocks.py (публичное решение участника hivaze, https://github.com/hivaze/avito-personal-ranking-2026, коммит aeb69b7 от 20.11.2026, лицензия MIT):
# та же архитектура и константы, переименованы переменные, ReLU заменён на GELU.
class TabrSinkRetrieval(nn.Module):
    """TabR-style top-16 history neighbour lookup in 64D key space with learnable sink slot."""

    KEY_DIM = 64
    NUM_REC_BUCKETS = 9

    def __init__(self, dim: int, num_slots: int = 16, drop: float = 0.0, key_scale: bool = False) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.key_scale = key_scale
        self.track_stats = False
        self.last_key_diff_std = 0.0
        self.key_proj = nn.Linear(EMBEDDING_DIM, self.KEY_DIM, bias=False)
        self.sim_scale = nn.Parameter(torch.tensor(4.0))
        self.type_bias = nn.Embedding(16, 1)
        nn.init.zeros_(self.type_bias.weight)
        self.sink = nn.Parameter(torch.zeros(1))
        self.et_emb = nn.Embedding(16, dim)
        self.es_emb = nn.Embedding(N_EVENT_SOURCES, dim)
        self.rec_emb = nn.Embedding(self.NUM_REC_BUCKETS, dim)
        init_small_embeddings((self.et_emb, self.es_emb, self.rec_emb))
        self.diff_in = nn.Linear(self.KEY_DIM, 128)
        self.diff_out = nn.Linear(128, dim, bias=False)
        self.dropout = nn.Dropout(drop)
        self.val_norm = nn.LayerNorm(dim)
        self.out_proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    @torch.compiler.disable
    def _record_key_diff_stats(self, key_diff: Tensor, valid_slot: Tensor) -> None:
        """Record std of valid neighbor key differences outside torch.compile graph."""
        with torch.no_grad():
            valid_kd = key_diff.float()[valid_slot]
            self.last_key_diff_std = float(valid_kd.std().item()) if valid_kd.numel() > 1 else 0.0

    def forward(
        self,
        cand_emb: Tensor,
        hist_emb: Tensor,
        hist_valid: Tensor,
        cand_has_emb: Tensor,
        packed_hist: Tensor,
        sim_ch: Tensor,
    ) -> Tensor:
        bsz, max_cand, _ = cand_emb.shape
        max_hist = hist_emb.shape[1]
        slots = min(self.num_slots, max_hist)

        top_sim, top_idx = sim_ch.float().masked_fill(~hist_valid[:, None, :], -2.0).topk(slots, dim=-1)
        valid_slot = (top_sim > -1.5) & cand_has_emb[..., None]

        cand_key = self.key_proj(cand_emb * EMB_SCALE if self.key_scale else cand_emb)
        hist_key = self.key_proj(hist_emb * EMB_SCALE if self.key_scale else hist_emb)
        flat_idx = (top_idx + (torch.arange(bsz, device=cand_emb.device) * max_hist)[:, None, None]).reshape(-1)
        nbr_key = hist_key.reshape(bsz * max_hist, -1)[flat_idx].view(bsz, max_cand, slots, -1)
        key_diff = cand_key[:, :, None, :] - nbr_key
        if self.track_stats:
            self._record_key_diff_stats(key_diff, valid_slot)

        etype = ((packed_hist >> 8) & 255).clamp(max=15)
        esrc = ((packed_hist >> 16) & 255).clamp(max=N_EVENT_SOURCES - 1)
        nbr_et = etype.reshape(-1)[flat_idx].view(bsz, max_cand, slots)
        nbr_es = esrc.reshape(-1)[flat_idx].view(bsz, max_cand, slots)
        rec_bucket = torch.floor(torch.log2(1.0 + top_idx.float())).long().clamp(max=self.NUM_REC_BUCKETS - 1)

        with torch.autocast('cuda', enabled=False):
            sq_dist = (key_diff.float() ** 2).sum(dim=-1)
            if self.key_scale:
                sq_dist = sq_dist / math.sqrt(self.KEY_DIM)
            logits = -sq_dist + self.sim_scale.float() * top_sim + self.type_bias(nbr_et).squeeze(-1).float()
            logits = logits.masked_fill(~valid_slot, float('-inf'))
            logits_with_sink = torch.cat([self.sink.float().expand(bsz, max_cand, 1), logits], dim=-1)
            weights = torch.softmax(logits_with_sink, dim=-1)

        val = (
            self.et_emb(nbr_et)
            + self.es_emb(nbr_es)
            + self.rec_emb(rec_bucket)
            + self.diff_out(self.dropout(fn.gelu(self.diff_in(key_diff))))
        )
        summary = (weights[..., 1:, None].to(val.dtype) * self.val_norm(val)).sum(dim=2)
        return self.out_proj(summary)


def compute_click_view_contrast(
    cand_emb: Tensor,
    hist_emb: Tensor,
    hist_valid: Tensor,
    packed_hist: Tensor,
    sim_ch: Tensor,
    cand_has_emb: Tensor,
) -> Tensor:
    """Retrieve content summaries for all valid history vs deep/click events (h_emb >= 0)."""
    age = torch.arange(hist_emb.shape[1], device=hist_emb.device, dtype=torch.float32)
    logits = 12.0 * sim_ch.float() - 0.5 * torch.log1p(age / 8.0)[None, None, :]
    etype = (packed_hist >> 8) & 255
    esrc = (packed_hist >> 16) & 255
    is_deep = ((etype == 1) & (esrc == 1)) | (etype >= 3)

    pools: list[Tensor] = []
    for mask in (hist_valid, hist_valid & is_deep):
        has_any = mask.any(dim=1)[:, None, None]
        safe_logits = logits.masked_fill(~mask[:, None, :], PADDING_LOGIT)
        attn = torch.softmax(safe_logits, dim=-1) * mask[:, None, :].float()
        pooled = fn.normalize(torch.bmm(attn, hist_emb.float()), dim=-1) * has_any.float()
        pools.append(pooled)

    all_nbr, deep_nbr = pools[0], pools[1]
    cand_f32 = cand_emb.float() * cand_has_emb[..., None].float()
    return torch.cat([16.0 * cand_f32 * all_nbr, 16.0 * cand_f32 * deep_nbr, 4.0 * (deep_nbr - all_nbr)], dim=-1)


def _compute_nn7d_base(
    cand_mask: Tensor,
    hist_mask: Tensor,
    hist_emb_idx: Tensor,
    cand_num: Tensor,
    user_emb: Tensor,
    ec_emb: Tensor,
    eh_emb: Tensor,
    hist_len: Tensor,
    cand_len: Tensor,
    cand_cat: Tensor,
    hist_packed: Tensor,
    sim_ch: Tensor,
    cand_cos: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute 46 stationary nn7d base features and return reused similarity signals."""
    hist_valid = hist_mask & (hist_emb_idx >= 0)
    bsz, max_cand = cand_mask.shape
    max_hist = hist_mask.shape[1]

    feat_f1, feat_f2, feat_f3, feat_f4, feat_f5 = [cand_num[..., idx] for idx in range(5)]
    ue_f = user_emb.float()
    has_ue = (ue_f.abs().sum(dim=-1, keepdim=True) > 1e-6).float()
    user_unit = (ue_f / ue_f.norm(dim=-1, keepdim=True).clamp_min(1e-6)) * has_ue
    user_cos = torch.bmm(ec_emb.float(), user_unit[:, :, None]).squeeze(2)

    sim_masked = sim_ch.masked_fill(~hist_valid[:, None, :], -2.0)
    has_hist = hist_valid.any(dim=1, keepdim=True)
    max_sim, argmax_sim = sim_masked.max(dim=2)
    sim_max = torch.where(has_hist, max_sim, torch.zeros_like(max_sim))
    sim_argmax = torch.where(has_hist, argmax_sim.float() / hist_len[:, None].clamp_min(1.0), torch.ones_like(max_sim))
    sim_mean = (sim_ch * hist_valid[:, None, :]).sum(dim=2) / hist_valid.sum(dim=1).float()[:, None].clamp_min(1.0)
    sim_top3 = sim_masked.topk(min(3, max_hist), dim=2).values.clamp_min(-1.0).mean(dim=2)

    last_max1 = sim_masked[:, :, : min(1, max_hist)].max(dim=2).values.clamp_min(-1.0)
    last_max3 = sim_masked[:, :, : min(3, max_hist)].max(dim=2).values.clamp_min(-1.0)
    last_max10 = sim_masked[:, :, : min(10, max_hist)].max(dim=2).values.clamp_min(-1.0)
    decay_w = (0.95 ** torch.arange(max_hist, device=sim_ch.device).float())[None, None, :] * hist_valid[:, None, :]
    sim_decay = (sim_ch * decay_w).sum(dim=2) / decay_w.sum(dim=2).clamp_min(1e-6)
    top10 = min(10, max_hist)
    mean_h10 = fn.normalize((eh_emb[:, :top10].float() * hist_valid[:, :top10, None]).sum(dim=1), dim=-1)
    cos_mean10 = torch.bmm(ec_emb.float(), mean_h10[:, :, None]).squeeze(2)

    hist_cat = hist_packed & 255
    same_ch = (cand_cat[:, :, None] == hist_cat[:, None, :]) & hist_mask[:, None, :]
    hist_cnt = hist_mask.sum(dim=1).float()[:, None].clamp_min(1.0)
    cat_share = same_ch.sum(dim=2).float() / hist_cnt
    cat_recent5 = same_ch[:, :, : min(5, max_hist)].sum(dim=2).float() / 5.0
    cat_recent20 = same_ch[:, :, : min(20, max_hist)].sum(dim=2).float() / 20.0
    cat_first = (
        torch.where(
            same_ch.any(dim=2), same_ch.float().argmax(dim=2).float(), torch.full_like(cat_share, float(max_hist))
        )
        / 128.0
    )

    cand_cnt = cand_len[:, None].clamp_min(1.0)
    feed_cat_share = ((cand_cat[:, :, None] == cand_cat[:, None, :]) & cand_mask[:, None, :]).sum(
        dim=2
    ).float() / cand_cnt
    eq_f1_share = (((feat_f1[:, :, None] - feat_f1[:, None, :]).abs() < 1e-7) & cand_mask[:, None, :]).sum(
        dim=2
    ).float() / cand_cnt
    eq_f2_share = (((feat_f2[:, :, None] - feat_f2[:, None, :]).abs() < 1e-7) & cand_mask[:, None, :]).sum(
        dim=2
    ).float() / cand_cnt
    cand_mean_cos = (cand_cos.masked_fill(~cand_mask[:, None, :], 0.0).sum(dim=2) - 1.0) / (cand_cnt - 1.0).clamp_min(
        1.0
    )

    base = [
        feat_f1,
        feat_f2,
        feat_f3,
        feat_f4,
        feat_f5,
        (feat_f1 < 0.02).float(),
        (feat_f2 <= 0.0).float(),
        (feat_f5 < 0.02).float(),
        user_cos,
        sim_max,
        sim_top3,
        sim_mean,
        sim_decay,
        last_max1,
        last_max3,
        last_max10,
        sim_argmax,
        cos_mean10,
        cat_share,
        cat_recent5,
        cat_recent20,
        cat_first,
        feed_cat_share,
        eq_f1_share,
        eq_f2_share,
        cand_mean_cos,
        (cand_cnt.log() / 5.7).expand(bsz, max_cand),
        ((hist_len[:, None] + 1.0).log() / 5.5).expand(bsz, max_cand),
    ]
    ranked_vars = (feat_f1, feat_f3, feat_f5, feat_f2, feat_f4, user_cos, sim_max, sim_decay, cos_mean10)
    z_cols = [feed_z(vec, cand_mask) for vec in ranked_vars]
    rank_cols = [feed_rank(vec, cand_mask) for vec in ranked_vars]
    return torch.stack(base + z_cols + rank_cols, dim=2), user_cos, sim_max, sim_decay, cos_mean10


def _compute_kp_features(
    cand_mask: Tensor, hist_mask: Tensor, hist_emb_idx: Tensor, hist_packed: Tensor, sim_ch: Tensor
) -> Tensor:
    """Compute 46 kernel-density similarity features over 7 history event/recency groups."""
    hist_valid = hist_mask & (hist_emb_idx >= 0)
    bsz, max_hist = hist_mask.shape
    etype = (hist_packed >> 8) & 255
    esrc = (hist_packed >> 16) & 255
    hist_pos = torch.arange(max_hist, device=sim_ch.device)[None, :].expand(bsz, max_hist)
    groups = (
        torch.stack(
            [
                (etype == 1) & (esrc == 1),
                (etype == 1) & (esrc != 1),
                (etype == 2) | (etype == 3),
                etype >= 4,
                hist_pos < 10,
                (hist_pos >= 10) & (hist_pos < 50),
                hist_pos >= 50,
            ],
            dim=1,
        )
        & hist_valid[:, None, :]
    )
    group_weights = groups.float()
    kernels: list[Tensor] = []
    for center in (0.55, 0.65, 0.75, 0.85, 0.95):
        gauss = torch.exp(-((sim_ch - center) ** 2) / (2.0 * 0.05**2))
        kernels.append(torch.log1p(torch.einsum('bmh,bgh->bmg', gauss, group_weights)))
    kernels.append(torch.log1p(torch.einsum('bmh,bgh->bmg', (sim_ch > 0.98).float(), group_weights)))
    for group_idx in range(4):
        group_mask = groups[:, group_idx]
        group_max = sim_ch.masked_fill(~group_mask[:, None, :], -2.0).max(dim=2).values
        kernels.append(
            torch.where(group_mask.any(dim=1, keepdim=True), group_max, torch.zeros_like(group_max))[..., None]
        )
    return torch.cat(kernels, dim=2) * cand_mask[..., None]


def _compute_knn_feed_features(
    cand_mask: Tensor,
    cand_num: Tensor,
    cand_cat: Tensor,
    cand_cos: Tensor,
    user_cos: Tensor,
    sim_max: Tensor,
    sim_decay: Tensor,
    cos_mean10: Tensor,
) -> Tensor:
    """Compute 12 within-feed 128D local-competition kNN features."""
    bsz, max_cand = cand_mask.shape
    dev = cand_cos.device
    feat_f1, feat_f3, feat_f4, feat_f5 = cand_num[..., 0], cand_num[..., 2], cand_num[..., 3], cand_num[..., 4]

    diag = torch.eye(max_cand, device=dev, dtype=torch.bool)[None, :, :]
    valid_other = cand_mask[:, None, :] & (~diag)
    cos_other = cand_cos.masked_fill(~valid_other, -2.0)
    k_nbr = min(5, max(max_cand - 1, 1))
    top_vals, top_idx = cos_other.topk(k_nbr, dim=2)
    valid_top = top_vals > -1.5
    valid_cnt = valid_top.sum(dim=2).float().clamp_min(1.0)
    knn5_cos = (top_vals.clamp_min(-1.0) * valid_top).sum(dim=2) / valid_cnt
    knn1_cos = torch.where(valid_top[:, :, 0], top_vals[:, :, 0].clamp_min(-1.0), torch.zeros_like(knn5_cos))
    same_cc_other = (cand_cat[:, :, None] == cand_cat[:, None, :]) & valid_other
    same_cat_cos = (cand_cos * same_cc_other).sum(dim=2) / same_cc_other.sum(dim=2).float().clamp_min(1.0)
    dup_cnt = torch.log1p(((cos_other > 0.85) & valid_other).sum(dim=2).float())

    signals = torch.stack([feat_f1, feat_f3, feat_f4, feat_f5, user_cos, sim_max, sim_decay, cos_mean10], dim=2)
    flat_idx = top_idx.reshape(bsz, max_cand * k_nbr)[..., None].expand(bsz, max_cand * k_nbr, 8)
    nbr_mean = (torch.gather(signals, 1, flat_idx).view(bsz, max_cand, k_nbr, 8) * valid_top[..., None]).sum(
        dim=2
    ) / valid_cnt[..., None]
    diff_knn5 = torch.where(valid_top.any(dim=2, keepdim=True), signals - nbr_mean, torch.zeros_like(signals))
    stats = torch.stack([knn5_cos, knn1_cos, same_cat_cos, dup_cnt], dim=2)
    return torch.cat([stats, diff_knn5], dim=2) * cand_mask[..., None]


def _compute_etype_funnel_and_ods(batch: dict[str, Tensor], sim_ch: Tensor, use_triton: bool = False) -> Tensor:
    """Compute 20 per-etype (1..10) + 6 repeat-funnel + 8 ODS norm/anonymity flags = 34 features."""
    cand_mask = batch['cm']
    hist_mask = batch['hm']
    hist_valid = hist_mask & (batch['he'] >= 0)
    bsz, max_cand = cand_mask.shape
    max_hist = hist_mask.shape[1]
    dev = sim_ch.device
    packed_hist = batch['hx']

    hist_items = batch['hi']
    hi_ok = hist_mask & (hist_items >= 0)
    same_hi = (hist_items[:, :, None] == hist_items[:, None, :]) & hi_ok[:, :, None] & hi_ok[:, None, :]
    arange_h = torch.arange(max_hist, device=dev)[None, :]
    is_dedup = (same_hi.int().argmax(dim=-1) == arange_h) & hist_valid
    is_rep2 = (same_hi.sum(dim=-1) >= 2) & hist_valid
    hv_cnt = hist_valid.sum(dim=1).float()[:, None].clamp_min(1.0)
    ded_ratio = (is_dedup.sum(dim=1).float()[:, None] / hv_cnt).expand(bsz, max_cand)
    rep2_ratio = (is_rep2.sum(dim=1).float()[:, None] / hv_cnt).expand(bsz, max_cand)

    if use_triton and HAS_TRITON and sim_ch.is_cuda:
        et_max_cos, et_cat_cnt, funnel4 = fused_etype_stats_triton(
            sim_ch, batch['cat'], packed_hist, hist_mask, hist_valid, is_dedup, is_rep2, cand_mask
        )
        funnel_blk = torch.cat([funnel4, ded_ratio[..., None], rep2_ratio[..., None]], dim=2)
    else:
        same_hcat = (batch['cat'][:, :, None] == (packed_hist & 255)[:, None, :]) & hist_mask[:, None, :]
        et_ids = torch.arange(1, N_EVENT_TYPES + 1, device=dev)[None, None, :]
        et_mask = (((packed_hist >> 8) & 255)[:, :, None] == et_ids) & hist_mask[:, :, None]
        et_valid = et_mask & (batch['he'] >= 0)[:, :, None]
        sim_4d = sim_ch[:, :, :, None].masked_fill(~et_valid[:, None, :, :], -2.0)
        et_max_cos = torch.where(
            et_valid.any(dim=1)[:, None, :],
            sim_4d.max(dim=2).values,
            torch.zeros(bsz, max_cand, N_EVENT_TYPES, device=dev),
        )
        et_cat_cnt = torch.log1p((same_hcat[:, :, :, None] & et_mask[:, None, :, :]).sum(dim=2).float())

        decay_ded = (0.95 ** torch.arange(max_hist, device=dev).float())[None, None, :] * is_dedup[:, None, :].float()
        sim_ded_dec = (sim_ch * decay_ded).sum(dim=2) / decay_ded.sum(dim=2).clamp_min(1e-6)
        sim_ded_mean = (sim_ch * is_dedup[:, None, :]).sum(dim=2) / is_dedup.sum(dim=1).float()[:, None].clamp_min(1.0)
        sim_rep2_max = torch.where(
            is_rep2.any(dim=1, keepdim=True),
            sim_ch.masked_fill(~is_rep2[:, None, :], -2.0).max(dim=2).values,
            torch.zeros_like(sim_ded_mean),
        )
        sim_rep2_mean = (sim_ch * is_rep2[:, None, :]).sum(dim=2) / is_rep2.sum(dim=1).float()[:, None].clamp_min(1.0)
        funnel_blk = torch.stack([sim_ded_dec, sim_ded_mean, sim_rep2_max, sim_rep2_mean, ded_ratio, rep2_ratio], dim=2)

    c_norm = batch['c_norm_log']
    dot_user = batch['dot_user']
    uid_zero = batch['uid_zero'][:, None].expand(bsz, max_cand)
    ods_flags = torch.stack(
        [
            c_norm,
            feed_z(c_norm, cand_mask),
            dot_user,
            feed_z(dot_user, cand_mask),
            uid_zero,
            uid_zero * (torch.log1p(batch['Hb'][:, None]) / 5.5),
            (batch['ue'].abs().sum(dim=-1, keepdim=True) < 1e-6).float().expand(bsz, max_cand),
            (batch['ce'] >= 0).float(),
        ],
        dim=2,
    )
    return torch.cat([et_max_cos, et_cat_cnt, funnel_blk, ods_flags], dim=2) * cand_mask[..., None]


def _compute_satiation_features(
    cand_mask: Tensor,
    hist_mask: Tensor,
    hist_emb_idx: Tensor,
    packed_hist: Tensor,
    cand_cat: Tensor,
    cand_num: Tensor,
    sim_ch: Tensor,
    cand_cos: Tensor,
    user_cos: Tensor,
) -> Tensor:
    """Compute 12 stationary satiation and within-category Pareto features (0 non-stationary tfeat)."""
    hist_valid = hist_mask & (hist_emb_idx >= 0)
    _, max_cand = cand_mask.shape
    max_hist = hist_mask.shape[1]
    dev = sim_ch.device

    same_hcat = (cand_cat[:, :, None] == (packed_hist & 255)[:, None, :]) & hist_mask[:, None, :]
    hist_et = (packed_hist >> 8) & 255
    is_deep = (hist_et >= 5)[:, None, :]
    is_et1 = (hist_et == 1)[:, None, :]
    hist_idx = torch.arange(max_hist, device=dev)[None, None, :]
    has_rec6 = (same_hcat & (hist_idx < 6)).any(dim=-1).float()
    v_closed_old = (same_hcat & is_deep & (hist_idx >= 6)).any(dim=-1).float() * (1.0 - has_rec6)
    v_active_now = (same_hcat & is_deep & (hist_idx < 4)).any(dim=-1).float()
    v_open_browse = same_hcat.any(dim=-1).float() * (1.0 - (same_hcat & is_deep).any(dim=-1).float())
    v_reawaken = (same_hcat & (hist_idx >= 10)).any(dim=-1).float() * (
        1.0 - (same_hcat & (hist_idx < 10)).any(dim=-1).float()
    )

    rec_cut = min(8, max_hist)
    has_e = hist_valid[:, None, :]
    rec_has = has_e[:, :, :rec_cut].any(dim=-1)
    old_has = has_e[:, :, rec_cut:].any(dim=-1) if max_hist > rec_cut else torch.zeros_like(rec_has)
    max_rec = sim_ch[:, :, :rec_cut].masked_fill(~has_e[:, :, :rec_cut], -1.5).max(dim=-1).values
    max_old = (
        sim_ch[:, :, rec_cut:].masked_fill(~has_e[:, :, rec_cut:], -1.5).max(dim=-1).values
        if max_hist > rec_cut
        else torch.zeros_like(max_rec)
    )
    v_gap_sim = torch.where(rec_has & old_has, max_rec - max_old, torch.zeros_like(max_rec))
    cnt_all = same_hcat.float().sum(dim=-1)
    v_sat_net = ((same_hcat & is_et1).float().sum(dim=-1) - 2.0 * (same_hcat & is_deep).float().sum(dim=-1)) / (
        cnt_all + 1.0
    )

    feat_f1, feat_f4, feat_f5 = cand_num[..., 0], cand_num[..., 3], cand_num[..., 4]
    cf_diff_f1_f4 = feed_rank(feat_f1, cand_mask) - feed_rank(feat_f4, cand_mask)

    same_cat_b = (cand_cat[:, :, None] == cand_cat[:, None, :]) & cand_mask[:, :, None] & cand_mask[:, None, :]
    cat_cnt = same_cat_b.float().sum(dim=-1).clamp_min(1.0)
    multi_c = (cat_cnt > 1.5).float() * cand_mask.float()
    incat_pcts = [
        (((same_cat_b & (vec[:, None, :] < vec[:, :, None])).float().sum(dim=-1) + 0.5) / cat_cnt) * multi_c
        + 0.5 * (1.0 - multi_c)
        for vec in (feat_f1, feat_f4, feat_f5)
    ]
    diag = torch.eye(max_cand, device=dev, dtype=torch.bool)[None, :, :]
    peer_c = same_cat_b & (~diag)
    peer_cnt = peer_c.float().sum(dim=-1).clamp_min(1.0)
    dom_by = (
        peer_c
        & (feat_f1[:, None, :] > feat_f1[:, :, None])
        & (feat_f4[:, None, :] > feat_f4[:, :, None])
        & (user_cos[:, None, :] > user_cos[:, :, None])
    )
    pareto = torch.where(cat_cnt > 1.5, 1.0 - dom_by.float().sum(dim=-1) / peer_cnt, torch.full_like(feat_f1, 0.5))
    clust_075 = (peer_c & (cand_cos > 0.75)).float().sum(dim=-1) / peer_cnt * multi_c

    sat_blk = torch.stack(
        [
            v_closed_old,
            v_active_now,
            v_open_browse,
            v_reawaken,
            v_gap_sim,
            v_sat_net,
            cf_diff_f1_f4,
            *incat_pcts,
            pareto,
            clust_075,
        ],
        dim=2,
    )
    return sat_blk * cand_mask[..., None]


_COMPILED_HELPER_CACHE: dict[str, Any] = {}


def _get_compiled_helper(cache_key: str, func: Any) -> Any:
    """Lazily torch.compile a pure flat-tensor helper with cache_size_limit >= 64."""
    if cache_key not in _COMPILED_HELPER_CACHE:
        torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 64)
        torch._dynamo.config.capture_scalar_outputs = False
        _COMPILED_HELPER_CACHE[cache_key] = torch.compile(func, dynamic=True, mode='default')
    return _COMPILED_HELPER_CACHE[cache_key]


def _compute_core_4blocks_flat(
    cand_mask: Tensor,
    hist_mask: Tensor,
    hist_emb_idx: Tensor,
    hist_packed: Tensor,
    cand_num: Tensor,
    user_emb: Tensor,
    ec_emb: Tensor,
    eh_emb: Tensor,
    hist_len: Tensor,
    cand_len: Tensor,
    cand_cat: Tensor,
    sim_ch: Tensor,
    cand_cos: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Pure flat-tensor no_grad core feature builder for fast Inductor fusion (--compile-feats)."""
    base_blk, user_cos, sim_max, sim_decay, cos_mean10 = _compute_nn7d_base(
        cand_mask,
        hist_mask,
        hist_emb_idx,
        cand_num,
        user_emb,
        ec_emb,
        eh_emb,
        hist_len,
        cand_len,
        cand_cat,
        hist_packed,
        sim_ch,
        cand_cos,
    )
    kp_blk = _compute_kp_features(cand_mask, hist_mask, hist_emb_idx, hist_packed, sim_ch)
    knn_blk = _compute_knn_feed_features(
        cand_mask, cand_num, cand_cat, cand_cos, user_cos, sim_max, sim_decay, cos_mean10
    )
    sat_blk = _compute_satiation_features(
        cand_mask, hist_mask, hist_emb_idx, hist_packed, cand_cat, cand_num, sim_ch, cand_cos, user_cos
    )
    return base_blk, kp_blk, knn_blk, sat_blk


def _get_compiled_core_4blocks() -> Any:
    """Lazily torch.compile the flat no_grad feature builder with cache_size_limit >= 64."""
    return _get_compiled_helper('core_4blocks', _compute_core_4blocks_flat)


def _compute_lsim_flat(
    ec_emb: Tensor,
    eh_emb: Tensor,
    has_cemb: Tensor,
    hist_valid: Tensor,
    lsim_weight: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compute 4-head learned cosine similarities Sl [B, 4, M, H] and Scc [B, 4, M, M] in float32."""
    with torch.autocast('cuda', enabled=False):
        ec_f = ec_emb.float()
        eh_f = eh_emb.float()
        weight_f = lsim_weight.float()
        bsz, max_c, _ = ec_f.shape
        max_h = eh_f.shape[1]

        proj_cand = fn.linear(ec_f, weight_f).view(bsz, max_c, N_LSIM_HEADS, LSIM_DIM)
        proj_cand = (proj_cand / proj_cand.norm(dim=-1, keepdim=True).clamp_min(1e-6)) * has_cemb[
            ..., None, None
        ].float()

        proj_hist = fn.linear(eh_f, weight_f).view(bsz, max_h, N_LSIM_HEADS, LSIM_DIM)
        proj_hist = (proj_hist / proj_hist.norm(dim=-1, keepdim=True).clamp_min(1e-6)) * hist_valid[
            ..., None, None
        ].float()

        sl_mat = torch.einsum('bmhd,bnhd->bhmn', proj_cand, proj_hist)
        scc_mat = torch.einsum('bmhd,bnhd->bhmn', proj_cand, proj_cand)
    return sl_mat, scc_mat


def _compute_fourier_and_lsim_agg(
    cand_mask: Tensor, cand_num: Tensor, sl_mat: Tensor, has_cemb: Tensor, hist_valid: Tensor
) -> Tensor:
    """Compute 30 Fourier harmonics (k=1,2,4 on clamped f1..f5) + 8 lsim max/mean aggregates = 38 features."""
    cf_clamped = cand_num.float().clamp(0.0, 1.0)
    harmonics: list[Tensor] = []
    for freq in (1.0, 2.0, 4.0):
        angle = (2.0 * math.pi * freq) * cf_clamped
        harmonics.append(torch.sin(angle))
        harmonics.append(torch.cos(angle))
    fourier_blk = torch.cat(harmonics, dim=-1)

    sl_t = sl_mat.permute(0, 2, 3, 1)  # [B, M, H, 4]
    has_hist = hist_valid.any(dim=1)[:, None, None]
    sl_masked = sl_t.masked_fill(~hist_valid[:, None, :, None], -2.0)
    sl_max = torch.where(has_hist, sl_masked.max(dim=2).values, torch.zeros_like(sl_masked[:, :, 0, :]))
    hv_cnt = hist_valid.float().sum(dim=1).clamp_min(1.0)[:, None, None]
    sl_mean = (sl_t * hist_valid[:, None, :, None].float()).sum(dim=2) / hv_cnt
    lsim_agg = torch.cat([sl_max, sl_mean], dim=-1) * has_cemb[..., None].float()
    return torch.cat([fourier_blk, lsim_agg], dim=-1) * cand_mask[..., None].float()


def _build_f5_block_flat(f5_raw: Tensor, cand_cat: Tensor, cand_mask: Tensor, weight: Tensor) -> tuple[Tensor, Tensor]:
    """Build 36D float32 f5w feature block and feed_has_f5 indicator from flat tensors."""
    f5_f = f5_raw.float()
    has_obs = (f5_f[..., F5W_HAS_NEXT_COL] > 0.5) | (f5_f[..., F5W_HAS_PREV_COL] > 0.5)
    feed_has_f5 = (has_obs & cand_mask).any(dim=1).float()[:, None, None]
    f5_rel = [
        feat
        for col in F5W_RANK_COLS
        for feat in (feed_z(f5_f[..., col], cand_mask), feed_rank(f5_f[..., col], cand_mask))
    ]
    same_cat_f = (
        (cand_cat[:, :, None] == cand_cat[:, None, :]) & cand_mask[:, :, None] & cand_mask[:, None, :]
    ).float()
    cat_cnt = same_cat_f.sum(dim=-1).clamp_min(1.0)
    for col in F5W_CAT_COLS:
        f5_rel.append(within_cat_diff(f5_f[..., col], same_cat_f, cat_cnt, cand_mask))
    f5_blk = torch.cat([f5_f, torch.stack(f5_rel, dim=-1) * feed_has_f5], dim=-1) * feed_has_f5
    f5_blk = torch.nan_to_num(f5_blk, nan=0.0, posinf=0.0, neginf=0.0) * weight[..., None]
    return f5_blk, feed_has_f5


def _build_ab_block_flat(ab_raw: Tensor, cand_mask: Tensor, weight: Tensor) -> Tensor:
    """Build 39D float32 ab_all23 feature block from flat tensors."""
    ab_f = ab_raw.float()
    has_ab = (ab_f[..., 0] > 0.5) | (ab_f[..., AB_HAS_HIST_COL] > 0.5)
    feed_has_ab = (has_ab & cand_mask).any(dim=1).float()[:, None, None]
    ab_rel = [
        feat
        for col in AB23_RANK_COLS
        for feat in (feed_z(ab_f[..., col], cand_mask), feed_rank(ab_f[..., col], cand_mask))
    ]
    ab_blk = torch.cat([ab_f, torch.stack(ab_rel, dim=-1) * feed_has_ab], dim=-1)
    return torch.nan_to_num(ab_blk, nan=0.0, posinf=0.0, neginf=0.0) * weight[..., None]


def _build_classic_block_flat(classic_raw: Tensor, cand_mask: Tensor, weight: Tensor) -> Tensor:
    """Build 57D float32 classic41 feature block from flat tensors."""
    cls_f = classic_raw.float()
    cls_rel = [
        feat
        for col in CLASSIC_RANK_COLS
        for feat in (feed_z(cls_f[..., col], cand_mask), feed_rank(cls_f[..., col], cand_mask))
    ]
    cls_blk = torch.nan_to_num(
        torch.cat([cls_f, torch.stack(cls_rel, dim=-1)], dim=-1), nan=0.0, posinf=0.0, neginf=0.0
    )
    return cls_blk * weight[..., None]


def _build_sasha_cf_block_flat(cf_raw: Tensor, cand_mask: Tensor, weight: Tensor) -> Tensor:
    """Build 30D float32 Sasha CF18 feature block with feed_z/rank on 6 key columns."""
    cf_f = cf_raw.float()
    feed_has_cf = ((cf_f[..., 0] > 1e-6) & cand_mask).any(dim=1).float()[:, None, None]
    cf_rel = [
        feat
        for col in SASHA_CF_RANK_COLS
        for feat in (feed_z(cf_f[..., col], cand_mask), feed_rank(cf_f[..., col], cand_mask))
    ]
    blk = torch.cat([cf_f, torch.stack(cf_rel, dim=-1) * feed_has_cf], dim=-1)
    return torch.nan_to_num(blk, nan=0.0, posinf=0.0, neginf=0.0) * weight[..., None]


def _build_sasha_pop_block_flat(pop_raw: Tensor, cand_mask: Tensor, weight: Tensor) -> Tensor:
    """Build 18D float32 Sasha POP6 feature block with feed_z/rank on all 6 columns."""
    pop_f = pop_raw.float()
    feed_has_pop = ((pop_f[..., 0] > 1e-6) & cand_mask).any(dim=1).float()[:, None, None]
    pop_rel = [
        feat
        for col in SASHA_POP_RANK_COLS
        for feat in (feed_z(pop_f[..., col], cand_mask), feed_rank(pop_f[..., col], cand_mask))
    ]
    blk = torch.cat([pop_f, torch.stack(pop_rel, dim=-1) * feed_has_pop], dim=-1)
    return torch.nan_to_num(blk, nan=0.0, posinf=0.0, neginf=0.0) * weight[..., None]


def _build_sasha_x2_block_flat(x2_raw: Tensor, cand_mask: Tensor, weight: Tensor) -> tuple[Tensor, Tensor]:
    """Build 45D float32 Sasha X2[37] feature block and feed_has_x2 indicator (replaces f5w_4d)."""
    x2_f = x2_raw.float()
    feed_has_x2 = ((x2_f.abs().sum(dim=-1) > 1e-6) & cand_mask).any(dim=1).float()[:, None, None]
    x2_rel = [
        feat
        for col in SASHA_X2_RANK_COLS
        for feat in (feed_z(x2_f[..., col], cand_mask), feed_rank(x2_f[..., col], cand_mask))
    ]
    blk = torch.cat([x2_f, torch.stack(x2_rel, dim=-1) * feed_has_x2], dim=-1) * feed_has_x2
    blk = torch.nan_to_num(blk, nan=0.0, posinf=0.0, neginf=0.0) * weight[..., None]
    return blk, feed_has_x2


def _build_cand_layer_biases_flat(
    sim_with_user: Tensor,
    neg_hist: Tensor,
    sim_f32: Tensor,
    same_ch: Tensor,
    nonlatest_u: Tensor,
    sl_mat: Tensor,
    scc_mat: Tensor,
    cand_cos: Tensor,
    same_cc: Tensor,
    neg_cand: Tensor,
    gate_l: Tensor,
    alpha_l: Tensor,
    lsim_ch_l: Tensor,
    pb_w_l: Tensor,
    dup_b_l: Tensor,
    lsim_cc_l: Tensor,
    cg_w_l: Tensor,
) -> tuple[Tensor, Tensor]:
    """Build per-layer (layer_cmask, xmask) attention biases for GatedCandLayer."""
    bsz, max_cand = sim_f32.shape[:2]
    n_heads = alpha_l.shape[0]
    target_dtype = neg_hist.dtype
    xmask = alpha_l.to(target_dtype)[None, :, None, None] * sim_with_user[:, None].to(target_dtype) + neg_hist

    w_pb = pb_w_l.float()
    lsim_ch_term = torch.einsum('bkmn,hk->bhmn', sl_mat, lsim_ch_l.float())
    pb_term = (
        lsim_ch_term
        + w_pb[None, :, None, None, 0] * (sim_f32 * sim_f32)[:, None]
        + w_pb[None, :, None, None, 1] * same_ch[:, None]
        + w_pb[None, :, None, None, 2] * (sim_f32 * same_ch)[:, None]
        + gate_l.permute(0, 2, 1)[:, :, None, :].float() * sim_f32[:, None]
    )
    zero_col = torch.zeros((bsz, n_heads, max_cand, 1), device=sl_mat.device, dtype=pb_term.dtype)
    pb_pad = torch.cat([zero_col, pb_term], dim=3)
    dup_bias = dup_b_l.float()[None, :, None, None] * nonlatest_u[:, None, None, :]
    xmask = xmask + (pb_pad + dup_bias).to(target_dtype)

    w_cg = cg_w_l.float()
    lsim_cc_term = torch.einsum('bkmn,hk->bhmn', scc_mat, lsim_cc_l.float())
    cg_bias = (
        lsim_cc_term
        + w_cg[None, :, None, None, 0] * cand_cos[:, None]
        + w_cg[None, :, None, None, 1] * (cand_cos * cand_cos)[:, None]
        + w_cg[None, :, None, None, 2] * same_cc[:, None]
        + w_cg[None, :, None, None, 3] * (cand_cos * same_cc)[:, None]
    )
    layer_cmask = cg_bias.to(target_dtype) + neg_cand
    return layer_cmask, xmask


class BaseZeroV3Ranker(nn.Module):
    """Shared feature builder, 4-head lsim projections, calibrated Stage 1/2 dropout, and symmetric InfoNCE SSL."""

    core_mean: Tensor
    core_std: Tensor
    ab_mean: Tensor
    ab_std: Tensor
    classic_mean: Tensor
    classic_std: Tensor
    f5_mean: Tensor
    f5_std: Tensor
    ist_mean: Tensor
    ist_std: Tensor
    df_mean: Tensor
    df_std: Tensor
    sasha_cf_mean: Tensor
    sasha_cf_std: Tensor
    sasha_pop_mean: Tensor
    sasha_pop_std: Tensor
    sasha_x2_mean: Tensor
    sasha_x2_std: Tensor
    ist_prior: Tensor
    ist_keep_expo: Tensor

    def __init__(self, cfg: ZeroV3Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.track_density = False
        self.last_density: tuple[float, float, float, float, float, float, float, float] | None = None

        self.lsim_proj = nn.Linear(EMBEDDING_DIM, N_LSIM_HEADS * LSIM_DIM, bias=False)

        self.register_buffer('core_mean', torch.zeros(N_CORE_DENSE))
        self.register_buffer('core_std', torch.ones(N_CORE_DENSE))
        self.register_buffer('ab_mean', torch.zeros(N_AB23_DENSE))
        self.register_buffer('ab_std', torch.ones(N_AB23_DENSE))
        self.register_buffer('classic_mean', torch.zeros(N_CLASSIC_DENSE))
        self.register_buffer('classic_std', torch.ones(N_CLASSIC_DENSE))
        self.register_buffer('f5_mean', torch.zeros(N_F5W_DENSE))
        self.register_buffer('f5_std', torch.ones(N_F5W_DENSE))
        self.register_buffer('ist_mean', torch.zeros(N_IST_DENSE))
        self.register_buffer('ist_std', torch.ones(N_IST_DENSE))
        self.register_buffer('df_mean', torch.zeros(N_DF_DENSE))
        self.register_buffer('df_std', torch.ones(N_DF_DENSE))
        self.register_buffer('sasha_cf_mean', torch.zeros(N_SASHA_CF_DENSE))
        self.register_buffer('sasha_cf_std', torch.ones(N_SASHA_CF_DENSE))
        self.register_buffer('sasha_pop_mean', torch.zeros(N_SASHA_POP_DENSE))
        self.register_buffer('sasha_pop_std', torch.ones(N_SASHA_POP_DENSE))
        self.register_buffer('sasha_x2_mean', torch.zeros(N_SASHA_X2_DENSE))
        self.register_buffer('sasha_x2_std', torch.ones(N_SASHA_X2_DENSE))
        self.register_buffer('ist_prior', torch.tensor(IST_PRIOR, dtype=torch.float32), persistent=False)
        self.register_buffer('ist_keep_expo', torch.tensor(IST_KEEP_EXPO, dtype=torch.float32), persistent=False)

        self._lsim_fn: Any = _compute_lsim_flat
        self._fourier_lsim_fn: Any = _compute_fourier_and_lsim_agg
        self._f5_blk_fn: Any = _build_f5_block_flat
        self._ab_blk_fn: Any = _build_ab_block_flat
        self._classic_blk_fn: Any = _build_classic_block_flat
        self._sasha_cf_blk_fn: Any = _build_sasha_cf_block_flat
        self._sasha_pop_blk_fn: Any = _build_sasha_pop_block_flat
        self._sasha_x2_blk_fn: Any = _build_sasha_x2_block_flat

    def _compile_base_blocks(self) -> None:
        """Compile flat-tensor base feature and lsim helpers without mutating state_dict keys."""
        torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 64)
        torch._dynamo.config.capture_scalar_outputs = False
        self._lsim_fn = _get_compiled_helper('lsim', _compute_lsim_flat)
        self._fourier_lsim_fn = _get_compiled_helper('fourier_lsim', _compute_fourier_and_lsim_agg)
        self._f5_blk_fn = _get_compiled_helper('f5_blk', _build_f5_block_flat)
        self._ab_blk_fn = _get_compiled_helper('ab_blk', _build_ab_block_flat)
        self._classic_blk_fn = _get_compiled_helper('classic_blk', _build_classic_block_flat)
        self._sasha_cf_blk_fn = _get_compiled_helper('sasha_cf_blk', _build_sasha_cf_block_flat)
        self._sasha_pop_blk_fn = _get_compiled_helper('sasha_pop_blk', _build_sasha_pop_block_flat)
        self._sasha_x2_blk_fn = _get_compiled_helper('sasha_x2_blk', _build_sasha_x2_block_flat)

    def compile_hot_blocks(self) -> None:
        """Compile clean flat-tensor submodules in-place after EMA deepcopy (preserves state_dict keys)."""
        self._compile_base_blocks()

    def compute_lsim(self, batch: dict[str, Tensor], has_cemb: Tensor, hist_valid: Tensor) -> tuple[Tensor, Tensor]:
        """Compute 4-head learned cosine similarities Sl [B, 4, M, H] and Scc [B, 4, M, M] in float32."""
        sl_mat, scc_mat = self._lsim_fn(batch['Ec'], batch['Eh'], has_cemb, hist_valid, self.lsim_proj.weight)
        return sl_mat, scc_mat

    def set_block_scaling(self, stats: dict[str, tuple[Tensor, Tensor]]) -> None:
        """Store train-split standardization buffers for all active feature blocks."""
        for key, (mean_v, std_v) in stats.items():
            getattr(self, f'{key}_mean').copy_(mean_v)
            getattr(self, f'{key}_std').copy_(std_v.clamp_min(1e-3))

    def normalize_feature_blocks(
        self, blocks: dict[str, Tensor | None], feed_has_leak: Tensor
    ) -> dict[str, Tensor | None]:
        """Standardize active feature blocks with train statistics and clamp to [-6, 6]."""
        out: dict[str, Tensor | None] = {}
        for key, val in blocks.items():
            if val is None:
                out[key] = None
                continue
            mean_v = getattr(self, f'{key}_mean')
            std_v = getattr(self, f'{key}_std')
            normed = ((val - mean_v) / std_v).clamp(-6.0, 6.0)
            if key in ('f5', 'sasha_x2'):
                normed = normed * feed_has_leak
            out[key] = normed
        return out

    def _build_optional_blocks(
        self,
        cand_mask: Tensor,
        weight: Tensor,
        dropped: dict[str, Tensor | None],
    ) -> dict[str, Tensor | None]:
        """Build float32 dense feature blocks for optional towers (ab23, classic41, ist2, df, sasha cf/pop)."""
        out: dict[str, Tensor | None] = {
            'ab': None,
            'classic': None,
            'ist': None,
            'df': None,
            'sasha_cf': None,
            'sasha_pop': None,
        }
        ab_raw = dropped.get('ab')
        if self.cfg.use_ab and ab_raw is not None:
            out['ab'] = self._ab_blk_fn(ab_raw, cand_mask, weight)

        classic_raw = dropped.get('classic')
        if self.cfg.use_classic and classic_raw is not None:
            out['classic'] = self._classic_blk_fn(classic_raw, cand_mask, weight)

        ist_raw = dropped.get('ist')
        if self.cfg.use_ist and ist_raw is not None:
            ist_clamped = ist_raw.float().clamp(min=0.0, max=20.0)
            col4 = torch.where(
                ist_clamped[..., 4:5] <= 0.85,
                torch.zeros_like(ist_clamped[..., 4:5]),
                ist_clamped[..., 4:5],
            )
            col5 = torch.zeros_like(ist_clamped[..., 5:]) if self.cfg.ist_drop_expo else ist_clamped[..., 5:]
            ist_f = torch.cat([ist_clamped[..., :4], col4, col5], dim=-1)
            ist_rel = [
                feat
                for col in IST_RANK_COLS
                for feat in (feed_z(ist_f[..., col], cand_mask), feed_rank(ist_f[..., col], cand_mask))
            ]
            has_ist = ((ist_raw[..., 0].float() > 1e-5) & cand_mask).float()
            warm_share = has_ist.sum(dim=1, keepdim=True) / weight.sum(dim=1, keepdim=True).clamp_min(1.0)
            warm_rel = (has_ist - warm_share) * weight
            ist_blk = torch.cat([ist_f, torch.stack(ist_rel, dim=-1), has_ist[..., None], warm_rel[..., None]], dim=-1)
            out['ist'] = torch.nan_to_num(ist_blk, nan=0.0, posinf=0.0, neginf=0.0) * weight[..., None]

        df_raw = dropped.get('df')
        if self.cfg.use_df and df_raw is not None:
            df_f = df_raw.float()
            df_rel = [
                feed_z(df_f[..., 0], cand_mask),
                feed_rank(df_f[..., 0], cand_mask),
                feed_z(df_f[..., 1], cand_mask),
                feed_rank(df_f[..., 1], cand_mask),
            ]
            df_blk = torch.nan_to_num(
                torch.cat([df_f, torch.stack(df_rel, dim=-1)], dim=-1), nan=0.0, posinf=0.0, neginf=0.0
            )
            out['df'] = df_blk * weight[..., None]

        cf_raw = dropped.get('sasha_cf')
        if self.cfg.use_sasha_cf and cf_raw is not None:
            out['sasha_cf'] = self._sasha_cf_blk_fn(cf_raw, cand_mask, weight)

        pop_raw = dropped.get('sasha_pop')
        if self.cfg.use_sasha_pop and pop_raw is not None:
            out['sasha_pop'] = self._sasha_pop_blk_fn(pop_raw, cand_mask, weight)

        return out

    def build_feature_blocks(
        self,
        batch: dict[str, Tensor],
        dropped: dict[str, Tensor | None],
        sim_ch: Tensor,
        cand_cos: Tensor,
        sl_mat: Tensor,
    ) -> tuple[dict[str, Tensor | None], Tensor]:
        """Build float32 dense feature blocks for active towers and feed_has_leak (f5w or X2) indicator."""
        cand_mask = batch['cm']
        hist_valid = batch['hm'] & (batch['he'] >= 0)
        has_cemb = (batch['ce'] >= 0) & cand_mask
        weight = cand_mask.float()

        with torch.no_grad():
            core_fn = (
                _get_compiled_core_4blocks()
                if (self.cfg.compile_feats and sim_ch.is_cuda)
                else _compute_core_4blocks_flat
            )
            base_blk, kp_blk, knn_blk, sat_blk = core_fn(
                cand_mask,
                batch['hm'],
                batch['he'],
                batch['hx'],
                batch['cf'],
                batch['ue'],
                batch['Ec'],
                batch['Eh'],
                batch['Hb'],
                batch['Mb'],
                batch['cat'],
                sim_ch,
                cand_cos,
            )
        et_ods_blk = _compute_etype_funnel_and_ods(batch, sim_ch, use_triton=self.cfg.use_triton_kernels)
        four_lsim_blk = self._fourier_lsim_fn(cand_mask, batch['cf'], sl_mat, has_cemb, hist_valid)
        core_raw = torch.cat([base_blk, kp_blk, knn_blk, et_ods_blk, sat_blk, four_lsim_blk], dim=2)
        core = torch.nan_to_num(core_raw, nan=0.0, posinf=0.0, neginf=0.0) * weight[..., None]

        f5_blk: Tensor | None = None
        x2_blk: Tensor | None = None
        feed_has_leak = torch.zeros((cand_mask.shape[0], 1, 1), device=cand_mask.device, dtype=torch.float32)
        f5_raw = dropped.get('f5')
        x2_raw = dropped.get('sasha_x2')
        if self.cfg.use_f5 and f5_raw is not None:
            f5_blk, feed_has_leak = self._f5_blk_fn(f5_raw, batch['cat'], cand_mask, weight)
        elif self.cfg.use_sasha_x2 and x2_raw is not None:
            x2_blk, feed_has_leak = self._sasha_x2_blk_fn(x2_raw, cand_mask, weight)

        opt_blocks = self._build_optional_blocks(cand_mask, weight, dropped)
        blocks: dict[str, Tensor | None] = {'core': core, 'f5': f5_blk, 'sasha_x2': x2_blk, **opt_blocks}
        return blocks, feed_has_leak

    def _apply_calibrated_dropout(self, batch: dict[str, Tensor]) -> tuple[dict[str, Tensor], dict[str, Tensor | None]]:
        """Apply calibrated dropout: synced feed-level ab23+pop6, item-level ab/pop/cf, feed-level f5/x2."""
        dropped: dict[str, Tensor | None] = {
            'ab': batch.get('ab_raw'),
            'classic': batch.get('classic_raw'),
            'f5': batch.get('f5_raw'),
            'ist': batch.get('ist_raw'),
            'df': batch.get('df_raw'),
            'sasha_cf': batch.get('sasha_cf_raw'),
            'sasha_pop': batch.get('sasha_pop_raw'),
            'sasha_x2': batch.get('sasha_x2_raw'),
        }
        if not self.training:
            return batch, dropped

        bsz, n_cand = batch['cm'].shape
        dev = batch['cm'].device

        # Shared feed-level dropout for ab23 and pop6 (simulates cold b3 feeds)
        keep_ab_feed = torch.rand(bsz, 1, device=dev) >= self.cfg.ab_feed_drop

        ab_out = dropped['ab']
        if self.cfg.use_ab and ab_out is not None:
            ab_rate = self.cfg.ab_item_drop_min + torch.rand(bsz, 1, device=dev) * (
                self.cfg.ab_item_drop_max - self.cfg.ab_item_drop_min
            )
            keep_ab_item = torch.rand(bsz, n_cand, device=dev) >= ab_rate
            dropped['ab'] = ab_out * (keep_ab_feed & keep_ab_item)[..., None].to(ab_out.dtype)

        pop_out = dropped['sasha_pop']
        if self.cfg.use_sasha_pop and pop_out is not None:
            keep_pop_item = torch.rand(bsz, n_cand, device=dev) >= self.cfg.pop_drop
            dropped['sasha_pop'] = pop_out * (keep_ab_feed & keep_pop_item)[..., None].to(pop_out.dtype)

        scf_out = dropped['sasha_cf']
        if self.cfg.use_sasha_cf and scf_out is not None:
            keep_scf_item = torch.rand(bsz, n_cand, device=dev) >= self.cfg.cf_drop
            dropped['sasha_cf'] = scf_out * keep_scf_item[..., None].to(scf_out.dtype)

        keep_cf: Tensor | None = None
        cls_out = dropped['classic']
        if self.cfg.use_classic and cls_out is not None:
            cls_out = cls_out.clone()
            keep_cf_feed = torch.rand(bsz, 1, device=dev) >= self.cfg.classic_cf_feed_drop
            cf_rate = self.cfg.classic_cf_item_min + torch.rand(bsz, 1, device=dev) * (
                self.cfg.classic_cf_item_max - self.cfg.classic_cf_item_min
            )
            keep_cf_item = torch.rand(bsz, n_cand, device=dev) >= cf_rate
            keep_cf = (keep_cf_feed & keep_cf_item)[..., None]
            cls_out[..., :24] = cls_out[..., :24] * keep_cf.to(cls_out.dtype)
            keep_prev = (torch.rand(bsz, 1, 1, device=dev) >= self.cfg.classic_prev_feed_drop).to(cls_out.dtype)
            cls_out[..., 24:38] = cls_out[..., 24:38] * keep_prev
            dropped['classic'] = cls_out

        ist_out = dropped['ist']
        if self.cfg.use_ist and ist_out is not None:
            if keep_cf is None:
                keep_ist_feed = torch.rand(bsz, 1, device=dev) >= self.cfg.classic_cf_feed_drop
                ist_rate = self.cfg.classic_cf_item_min + torch.rand(bsz, 1, device=dev) * (
                    self.cfg.classic_cf_item_max - self.cfg.classic_cf_item_min
                )
                keep_cf = (keep_ist_feed & (torch.rand(bsz, n_cand, device=dev) >= ist_rate))[..., None]
            cold_ist = self.ist_prior.to(ist_out.dtype) + ist_out * self.ist_keep_expo.to(ist_out.dtype)
            dropped['ist'] = torch.where(keep_cf, ist_out, cold_ist)

        df_out = dropped['df']
        if self.cfg.use_df and df_out is not None:
            keep_df = (torch.rand(bsz, 1, 1, device=dev) >= self.cfg.classic_prev_feed_drop).to(df_out.dtype)
            dropped['df'] = df_out * keep_df

        f5_out = dropped['f5']
        if self.cfg.use_f5 and f5_out is not None:
            keep_f5 = (torch.rand(bsz, 1, 1, device=dev) >= self.cfg.f5_drop).to(f5_out.dtype)
            dropped['f5'] = f5_out * keep_f5

        x2_out = dropped['sasha_x2']
        if self.cfg.use_sasha_x2 and x2_out is not None:
            keep_x2 = (torch.rand(bsz, 1, 1, device=dev) >= self.cfg.x2_drop).to(x2_out.dtype)
            dropped['sasha_x2'] = x2_out * keep_x2

        if self.cfg.hist_drop > 0.0 and batch['hm'].shape[1] > 1:
            batch = self._apply_hist_dropout(batch)

        if self.track_density:
            self._record_density(batch, dropped)
        return batch, dropped

    def _apply_hist_dropout(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Randomly thin history events while preserving at least one valid event."""
        bsz, max_h = batch['hm'].shape
        dev = batch['hm'].device
        apply_hd = (torch.rand(bsz, 1, device=dev) < 0.5).float()
        rate = torch.rand(bsz, 1, device=dev) * self.cfg.hist_drop * apply_hd
        keep_h = torch.rand(bsz, max_h, device=dev) >= rate
        new_hm = batch['hm'] & keep_h
        empty = batch['hm'].any(dim=1) & (~new_hm.any(dim=1))
        first_col = torch.where(empty, batch['hm'][:, 0], new_hm[:, 0])[:, None]
        new_hm = torch.cat([first_col, new_hm[:, 1:]], dim=1)
        out = dict(batch)
        out['hm'] = new_hm
        return out

    @torch.compiler.disable
    def _record_density(self, batch: dict[str, Tensor], dropped: dict[str, Tensor | None]) -> None:
        """Record post-dropout densities (ab, leak[f5/x2], pop, cf, hist, et1_h64, et1_t64, ab13)."""
        with torch.no_grad():
            cand_mask = batch['cm']
            hist_mask = batch['hm']
            ab_out = dropped.get('ab')
            ab_nz = float((ab_out[..., 0][cand_mask] > 0.5).float().mean().item()) if ab_out is not None else 0.0
            ab13_nz = (
                float((ab_out[..., AB_HAS_HIST_COL][cand_mask] > 0.5).float().mean().item())
                if ab_out is not None
                else 0.0
            )
            f5_out = dropped.get('f5')
            x2_out = dropped.get('sasha_x2')
            if f5_out is not None:
                leak_nz = float((f5_out[..., F5W_HAS_NEXT_COL][cand_mask] > 0.5).float().mean().item())
            elif x2_out is not None:
                leak_nz = float((x2_out[..., -1][cand_mask].abs() > 1e-6).float().mean().item())
            else:
                leak_nz = 0.0
            pop_out = dropped.get('sasha_pop')
            pop_nz = float((pop_out[..., 0][cand_mask] > 1e-6).float().mean().item()) if pop_out is not None else 0.0
            scf_out = dropped.get('sasha_cf')
            scf_nz = float((scf_out[..., 0][cand_mask] > 1e-6).float().mean().item()) if scf_out is not None else 0.0
            h_nz = float(hist_mask.float().mean().item())
            etype = (batch['hx'] >> 8) & 255
            cut = min(TAIL_START_POS, hist_mask.shape[1])
            head_sum = max(float(hist_mask[:, :cut].float().sum().item()), 1.0)
            tail_sum = max(float(hist_mask[:, cut:].float().sum().item()), 1.0)
            et1_h = float(((etype[:, :cut] == 1) & hist_mask[:, :cut]).float().sum().item() / head_sum)
            et1_t = float(((etype[:, cut:] == 1) & hist_mask[:, cut:]).float().sum().item() / tail_sum)
            self.last_density = (ab_nz, ab13_nz, leak_nz, pop_nz, scf_nz, h_nz, et1_h, et1_t)

    @staticmethod
    def compute_symmetric_infonce(
        hidden: Tensor, target_emb: Tensor, target_ids: Tensor, ssl_proj: nn.Module
    ) -> Tensor:
        """Symmetric InfoNCE loss (0.5*(CE(L)+CE(L.T))) with item_id false-negative masking."""
        with torch.autocast('cuda', enabled=False):
            query = fn.normalize(ssl_proj(hidden.float()), dim=-1)
            key = fn.normalize(target_emb.float(), dim=-1)
            logits = (query @ key.T) / SSL_TEMPERATURE
            n_sel = len(target_ids)
            eye = torch.eye(n_sel, dtype=torch.bool, device=logits.device)
            false_neg = (target_ids[:, None] == target_ids[None, :]) & (target_ids[:, None] >= 0) & (~eye)
            logits = logits.masked_fill(false_neg, PADDING_LOGIT)
            labels = torch.arange(n_sel, device=logits.device)
            return 0.5 * (fn.cross_entropy(logits, labels) + fn.cross_entropy(logits.T, labels))

    @staticmethod
    def compute_symmetric_infonce_masked(
        hidden: Tensor, target_emb: Tensor, target_ids: Tensor, valid_mask: Tensor, ssl_proj: nn.Module
    ) -> Tensor:
        """Zero-sync masked symmetric InfoNCE over fixed k_cap slots with <32 valid gating."""
        with torch.autocast('cuda', enabled=False):
            query = fn.normalize(ssl_proj(hidden.float()), dim=-1)
            key = fn.normalize(target_emb.float(), dim=-1)
            logits = (query @ key.T) / SSL_TEMPERATURE
            k_cap = len(target_ids)
            eye = torch.eye(k_cap, dtype=torch.bool, device=logits.device)
            false_neg = (target_ids[:, None] == target_ids[None, :]) & (target_ids[:, None] >= 0) & (~eye)
            mask_inv = (false_neg | (~valid_mask[None, :])) & (~eye)
            labels = torch.arange(k_cap, device=logits.device)
            ce_row = fn.cross_entropy(logits.masked_fill(mask_inv, PADDING_LOGIT), labels, reduction='none')
            ce_col = fn.cross_entropy(logits.T.masked_fill(mask_inv, PADDING_LOGIT), labels, reduction='none')
            valid_f = valid_mask.float()
            n_valid = valid_f.sum()
            loss = 0.5 * ((ce_row + ce_col) * valid_f).sum() / n_valid.clamp_min(1.0)
            return loss * (n_valid >= 32.0).float()

    def _sample_ssl_mask(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Sample 15% masked eligible history positions and return (ssl_mask, rand_key)."""
        hist_mask = batch['hm']
        hist_valid = hist_mask & (batch['he'] >= 0)
        eligible = hist_valid & (hist_mask.sum(dim=1, keepdim=True) >= 4)
        rand_key = torch.rand(eligible.shape, device=hist_mask.device, dtype=torch.float32)
        ssl_mask = eligible & (rand_key < self.cfg.ssl_mask_prob)
        return ssl_mask, rand_key

    def _compute_ssl_nosync(
        self,
        encoded_hist: Tensor,
        batch: dict[str, Tensor],
        ssl_mask: Tensor,
        rand_key: Tensor,
        ssl_proj: nn.Module,
    ) -> Tensor:
        """Zero-sync topk selection of up to ssl_cap masked events + masked symmetric InfoNCE."""
        bsz, max_hist = ssl_mask.shape
        flat_score = torch.where(ssl_mask.reshape(-1), rand_key.reshape(-1) + 1.0, -1.0)
        k_cap = min(self.cfg.ssl_cap, int(bsz * max_hist))
        top_vals, flat_idx = torch.topk(flat_score, k=k_cap, sorted=False)
        valid_ssl = top_vals > 0.0
        b_idx = torch.div(flat_idx, max_hist, rounding_mode='floor')
        h_idx = flat_idx % max_hist
        return self.compute_symmetric_infonce_masked(
            encoded_hist[b_idx, h_idx], batch['Eh'][b_idx, h_idx], batch['hi'][b_idx, h_idx], valid_ssl, ssl_proj
        )


class TabrConvV32ZeroRanker(BaseZeroV3Ranker):
    """TabR-Conv V3.2-Zero: deep item/user towers, 11.3x 128D scaling, ffn_mult=4, 4-head lsim, 0% dom_tok."""

    def __init__(self, cfg: ZeroV3Config) -> None:
        super().__init__(cfg)
        dim = cfg.d_model

        self.item = build_item_tower(dim, cfg.dropout)
        self.user = build_user_tower(dim, cfg.dropout)
        self.cat = nn.Embedding(N_CATEGORIES, dim)
        self.et = nn.Embedding(16, dim)
        self.es = nn.Embedding(N_EVENT_SOURCES, dim)
        self.rec = nn.Embedding(cfg.hmax + 1, dim)
        init_small_embeddings((self.cat, self.et, self.es, self.rec))
        self.cand_missing_vec = nn.Parameter(torch.zeros(dim))
        self.hist_missing_vec = nn.Parameter(torch.zeros(dim))

        self.up = nn.Sequential(nn.Linear(2 * EMBEDDING_DIM, dim), nn.GELU(), nn.Linear(dim, dim))
        nn.init.zeros_(self.up[2].weight)
        nn.init.zeros_(self.up[2].bias)

        self.core_mlp = nn.Sequential(
            nn.Linear(N_CORE_DENSE, 2 * dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(2 * dim, dim),
            nn.LayerNorm(dim),
        )
        self.ab_tower = build_zero_tower(N_AB23_DENSE, dim, cfg.dropout) if cfg.use_ab else None
        self.classic_tower = build_zero_tower(N_CLASSIC_DENSE, dim, cfg.dropout) if cfg.use_classic else None
        self.f5_tower = build_zero_tower(N_F5W_DENSE, dim, cfg.dropout) if cfg.use_f5 else None
        self.ist_tower = build_zero_tower(N_IST_DENSE, dim, cfg.dropout) if cfg.use_ist else None
        self.df_tower = build_zero_tower(N_DF_DENSE, dim, cfg.dropout) if cfg.use_df else None
        self.sasha_cf_tower = build_zero_tower(N_SASHA_CF_DENSE, dim, cfg.dropout) if cfg.use_sasha_cf else None
        self.sasha_pop_tower = build_zero_tower(N_SASHA_POP_DENSE, dim, cfg.dropout) if cfg.use_sasha_pop else None
        self.sasha_x2_tower = build_zero_tower(N_SASHA_X2_DENSE, dim, cfg.dropout) if cfg.use_sasha_x2 else None

        self.session_conv = MultiScaleSessionConv(dim)
        self.tabr_retrieval = TabrSinkRetrieval(
            dim, num_slots=cfg.tabr_slots, drop=cfg.dropout, key_scale=cfg.tabr_key_scale
        )
        self.contrast_norm = nn.LayerNorm(3 * EMBEDDING_DIM)
        self.contrast_proj = nn.Linear(3 * EMBEDDING_DIM, dim)
        nn.init.zeros_(self.contrast_proj.weight)
        nn.init.zeros_(self.contrast_proj.bias)

        self.visit_funnel = nn.Linear(6, dim)
        self.miss_emb_tower = nn.Linear(6, dim)
        for layer in (self.visit_funnel, self.miss_emb_tower):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self._cand_bias_fn: Any = _build_cand_layer_biases_flat
        self._contrast_fn: Any = compute_click_view_contrast
        self._init_backbone_and_heads(cfg)

    def compile_hot_blocks(self) -> None:
        """Compile clean flat-tensor submodules in-place after EMA deepcopy (preserves state_dict keys)."""
        self._compile_base_blocks()
        self._cand_bias_fn = _get_compiled_helper('tabr_cand_bias', _build_cand_layer_biases_flat)
        self._contrast_fn = _get_compiled_helper('tabr_contrast', compute_click_view_contrast)
        for layer in self.hl:
            layer.compile(dynamic=True, mode='default')
        for layer in self.cl:
            layer.compile(dynamic=True, mode='default')
        for submod in (self.h2c_at, self.tabr_retrieval, self.session_conv, self.head, self.item, self.core_mlp):
            submod.compile(dynamic=True, mode='default')  # type: ignore[no-untyped-call]

    def _init_backbone_and_heads(self, cfg: ZeroV3Config) -> None:
        """Initialize h2c, gated history/candidate transformer stacks, lsim/pbias/graph biases, and heads."""
        dim = cfg.d_model
        self.hin = nn.LayerNorm(dim)
        self.cin = nn.LayerNorm(dim)
        self.h2c_n = nn.LayerNorm(dim)
        self.h2c_at = GatedAttn(dim, cfg.n_heads, cfg.dropout)
        self.ls_h2c = nn.Parameter(torch.full((dim,), cfg.layer_scale_init))

        self.hl = nn.ModuleList(
            GatedHistLayer(dim, cfg.n_heads, cfg.ffn_mult, cfg.dropout, cfg.layer_scale_init)
            for _ in range(cfg.n_hist_layers)
        )
        self.cl = nn.ModuleList(
            GatedCandLayer(dim, cfg.n_heads, cfg.ffn_mult, cfg.dropout, cfg.layer_scale_init)
            for _ in range(cfg.n_cand_layers)
        )

        self.alpha = nn.Parameter(torch.full((cfg.n_cand_layers, cfg.n_heads), 2.0))
        self.lsim_ch_w = nn.Parameter(init_lsim_cross_weights(cfg.n_cand_layers, cfg.n_heads, LSIM_INIT_ALPHA))
        self.lsim_cc_w = nn.Parameter(torch.zeros(cfg.n_cand_layers, cfg.n_heads, N_LSIM_HEADS))
        self.pb_w = nn.Parameter(torch.zeros(cfg.n_cand_layers, cfg.n_heads, 3))
        self.pb_et = nn.Embedding(16, cfg.n_cand_layers * cfg.n_heads)
        self.pb_es = nn.Embedding(N_EVENT_SOURCES, cfg.n_cand_layers * cfg.n_heads)
        self.pb_rc = nn.Embedding(8, cfg.n_cand_layers * cfg.n_heads)
        for emb in (self.pb_et, self.pb_es, self.pb_rc):
            nn.init.zeros_(emb.weight)
        self.cand_graph_weights = nn.Parameter(torch.zeros(cfg.n_cand_layers, cfg.n_heads, 4))
        self.dup_attn_bias = nn.Parameter(torch.zeros(cfg.n_cand_layers, cfg.n_heads))

        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Dropout(cfg.dropout),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(dim, 1),
        )
        self.f5_wide = nn.Linear(N_F5W_DENSE, 1, bias=False) if cfg.use_f5 else None
        self.f5_tok_skip = nn.Linear(dim, 1, bias=False) if cfg.use_f5 else None
        if self.f5_wide is not None and self.f5_tok_skip is not None:
            nn.init.zeros_(self.f5_wide.weight)
            nn.init.zeros_(self.f5_tok_skip.weight)
        self.x2_wide = nn.Linear(N_SASHA_X2_DENSE, 1, bias=False) if cfg.use_sasha_x2 else None
        self.x2_tok_skip = nn.Linear(dim, 1, bias=False) if cfg.use_sasha_x2 else None
        if self.x2_wide is not None and self.x2_tok_skip is not None:
            nn.init.zeros_(self.x2_wide.weight)
            nn.init.zeros_(self.x2_tok_skip.weight)
        self.position_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.incat_pos_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))

        self.hist_ssl_mask_vec = nn.Parameter(torch.randn(dim) * EMB_INIT_STD)
        self.ssl_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, EMBEDDING_DIM))

    @staticmethod
    def _compute_visit_funnel(batch: dict[str, Tensor], ssl_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Compute 6 intra-256 visit-funnel features [B, H, 6] and is_nonlatest mask [B, H]."""
        hist_mask = batch['hm']
        hist_item_id = batch['hi']
        etype = (batch['hx'] >> 8) & 255
        bsz, max_hist = hist_mask.shape
        dev = hist_mask.device
        if max_hist == 0:
            return torch.zeros((bsz, 0, 6), device=dev, dtype=torch.float32), torch.zeros(
                (bsz, 0), device=dev, dtype=torch.float32
            )

        same_item = (
            (hist_item_id[:, :, None] == hist_item_id[:, None, :])
            & (hist_item_id[:, :, None] >= 0)
            & hist_mask[:, :, None]
            & hist_mask[:, None, :]
        )
        if ssl_mask is not None:
            same_item = same_item & (~ssl_mask[:, :, None]) & (~ssl_mask[:, None, :])

        f0_touch = torch.log1p(same_item.sum(dim=-1).float()) / 3.0
        idx = torch.arange(max_hist, device=dev)
        exists_newer_j = idx[None, None, :] < idx[None, :, None]
        exists_older_j = idx[None, None, :] > idx[None, :, None]
        is_latest = (~(same_item & exists_newer_j).any(dim=-1) & hist_mask).float()
        is_earliest = (~(same_item & exists_older_j).any(dim=-1) & hist_mask).float()

        h_sum = hist_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        dup_ratio = (1.0 - is_latest.sum(dim=1, keepdim=True) / h_sum).clamp(min=0.0).expand_as(f0_touch)
        dup_ratio = dup_ratio * hist_mask.float()

        pos_j = idx[None, None, :].float()
        max_pos = (same_item.float() * pos_j).max(dim=-1).values
        min_pos = (same_item.float() * pos_j + (~same_item).float() * 999.0).min(dim=-1).values
        span_hpos = ((max_pos - min_pos).clamp(min=0.0) / 256.0) * hist_mask.float()
        item_has_click = (same_item & (etype[:, None, :] == 1)).any(dim=-1).float()

        vf_feats = torch.stack([f0_touch, is_latest, is_earliest, dup_ratio, span_hpos, item_has_click], dim=-1)
        is_nonlatest = ((is_latest < 0.5) & hist_mask).float()
        return vf_feats * hist_mask[..., None].float(), is_nonlatest

    @staticmethod
    def _compute_miss_emb_feats(batch: dict[str, Tensor], has_cemb: Tensor) -> Tensor:
        """Compute 6 category-fallback features [B, M, 6] for missing c_emb==-1 / h_emb==-1."""
        cand_mask = batch['cm']
        hist_mask = batch['hm']
        no_cemb = ((~has_cemb) & cand_mask).float()

        h_cnt = hist_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        h_noemb = hist_mask & (batch['he'] < 0)
        feed_hemb_miss = (h_noemb.float().sum(dim=1, keepdim=True) / h_cnt).expand_as(no_cemb) * cand_mask.float()

        h_cat = (batch['hx'] & 255).clamp(0, N_CATEGORIES - 1)
        h_et = ((batch['hx'] >> 8) & 255).clamp(0, 15)
        same_hcat = (batch['cat'][:, :, None] == h_cat[:, None, :]) & hist_mask[:, None, :] & cand_mask[:, :, None]
        cat_sh_all = same_hcat.float().sum(dim=-1) / h_cnt

        h_noemb_cnt = h_noemb.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        cat_sh_noemb = (same_hcat & h_noemb[:, None, :]).float().sum(dim=-1) / h_noemb_cnt

        h_clk = hist_mask & (h_et == 1)
        h_clk_cnt = h_clk.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        cat_clk_sh = (same_hcat & h_clk[:, None, :]).float().sum(dim=-1) / h_clk_cnt

        miss_feats = torch.stack(
            [no_cemb, feed_hemb_miss, cat_sh_all, cat_sh_noemb, cat_clk_sh, no_cemb * cat_sh_all], dim=-1
        )
        return miss_feats * cand_mask[..., None].float()

    def _encode_history(
        self,
        batch: dict[str, Tensor],
        user_tok: Tensor,
        cand_init: Tensor | None,
        h2c_mask: Tensor | None,
        ssl_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Encode [user, history] tokens via scaled 128D item tower, visit-funnel, SessionConv, h2c, and HistLayers."""
        hist_mask = batch['hm']
        bsz, max_hist = hist_mask.shape
        packed_hist = batch['hx']
        hist_valid = hist_mask & (batch['he'] >= 0)
        eh_scaled = (batch['Eh'] * EMB_SCALE).to(user_tok.dtype)
        content = self.item(eh_scaled) * hist_valid[..., None].to(user_tok.dtype) + (
            (~hist_valid)[..., None].to(user_tok.dtype) * self.hist_missing_vec
        )
        if ssl_mask is not None:
            content = torch.where(ssl_mask[..., None], self.hist_ssl_mask_vec.to(content.dtype), content)
        rec_idx = torch.arange(max_hist, device=hist_mask.device)[None, :].expand(bsz, max_hist)
        vf_feats, is_nonlatest = self._compute_visit_funnel(batch, ssl_mask=ssl_mask)
        hist_tok = (
            content
            + self.cat((packed_hist & 255).clamp(0, N_CATEGORIES - 1))
            + self.et(((packed_hist >> 8) & 255).clamp(0, 15))
            + self.es(((packed_hist >> 16) & 255).clamp(0, N_EVENT_SOURCES - 1))
            + self.rec(rec_idx.clamp(max=self.cfg.hmax))
            + self.visit_funnel(vf_feats.to(content.dtype)) * hist_mask[..., None].to(content.dtype)
        )
        hist_tok = self.session_conv(hist_tok, hist_mask)
        mem = self.hin(torch.cat([user_tok, hist_tok], dim=1))
        mem_mask = torch.cat([torch.ones(bsz, 1, dtype=torch.bool, device=hist_mask.device), hist_mask], dim=1)
        if cand_init is not None and h2c_mask is not None:
            mem = mem + self.ls_h2c * self.h2c_at(self.h2c_n(mem), cand_init, h2c_mask[:, None, None, :])
        hmask = mem_mask[:, None, None, :]
        for hist_layer in self.hl:
            mem = hist_layer(mem, hmask)
        return mem, mem_mask, is_nonlatest

    def _run_cand_stack(
        self,
        batch: dict[str, Tensor],
        cand_state: Tensor,
        mem: Tensor,
        mem_mask: Tensor,
        sim_ch: Tensor,
        cand_cos: Tensor,
        sl_mat: Tensor,
        scc_mat: Tensor,
        is_nonlatest: Tensor,
    ) -> Tensor:
        """Run GatedCandLayers with lsim Sl/Scc biases, 4-channel graph bias, pbias, and duplicate suppression."""
        cand_mask = batch['cm']
        hist_mask = batch['hm']
        bsz, max_cand = cand_mask.shape
        max_hist = hist_mask.shape[1]
        dev = cand_mask.device

        zero_u = torch.zeros(bsz, max_cand, 1, device=dev, dtype=sim_ch.dtype)
        sim_with_user = torch.cat([zero_u, sim_ch], dim=2)
        neg_hist = torch.zeros(bsz, 1, 1, 1 + max_hist, device=dev, dtype=mem.dtype).masked_fill(
            ~mem_mask[:, None, None, :], float('-inf')
        )
        nonlatest_u = torch.cat([torch.zeros(bsz, 1, device=dev, dtype=torch.float32), is_nonlatest.float()], dim=1)

        packed_hist = batch['hx']
        etype = ((packed_hist >> 8) & 255).clamp(0, 15)
        esrc = ((packed_hist >> 16) & 255).clamp(0, N_EVENT_SOURCES - 1)
        rec_idx = torch.arange(max_hist, device=dev)[None, :].expand(bsz, max_hist)
        buckets = torch.tensor([1, 3, 10, 30, 60, 100, 180], device=dev)
        rec_bucket = torch.bucketize(rec_idx.contiguous(), buckets)
        gate = (self.pb_et(etype) + self.pb_es(esrc) + self.pb_rc(rec_bucket)).view(
            bsz, max_hist, self.cfg.n_cand_layers, self.cfg.n_heads
        )
        same_ch = ((batch['cat'][:, :, None] == (packed_hist & 255)[:, None, :]) & hist_mask[:, None, :]).float()
        sim_f32 = sim_ch.float()

        same_cc = ((batch['cat'][:, :, None] == batch['cat'][:, None, :]) & cand_mask[:, None, :]).float()
        neg_cand = torch.zeros(bsz, 1, 1, max_cand, device=dev, dtype=mem.dtype).masked_fill(
            ~cand_mask[:, None, None, :], float('-inf')
        )

        for layer_idx, cand_layer in enumerate(self.cl):
            layer_cmask, xmask = self._cand_bias_fn(
                sim_with_user,
                neg_hist,
                sim_f32,
                same_ch,
                nonlatest_u,
                sl_mat,
                scc_mat,
                cand_cos,
                same_cc,
                neg_cand,
                gate[:, :, layer_idx, :],
                self.alpha[layer_idx],
                self.lsim_ch_w[layer_idx],
                self.pb_w[layer_idx],
                self.dup_attn_bias[layer_idx],
                self.lsim_cc_w[layer_idx],
                self.cand_graph_weights[layer_idx],
            )
            cand_state = cand_layer(cand_state, layer_cmask, mem, xmask)
        return cand_state

    def compute_history_ssl_loss(self, batch: dict[str, Tensor], no_sync: bool = False) -> Tensor:
        """15% masked history event symmetric InfoNCE with item_id false-negative masking."""
        ssl_mask, rand_key = self._sample_ssl_mask(batch)
        if no_sync:
            ue_scaled, has_ue = scale_user_emb(batch['ue'])
            user_tok = (self.user(ue_scaled) * has_ue)[:, None, :]
            ctx_masked, _, _ = self._encode_history(batch, user_tok, None, None, ssl_mask=ssl_mask)
            return self._compute_ssl_nosync(ctx_masked[:, 1:], batch, ssl_mask, rand_key, self.ssl_proj)

        pos_coords = torch.nonzero(ssl_mask, as_tuple=False)
        if len(pos_coords) < 32:
            return torch.zeros((), device=ssl_mask.device, dtype=torch.float32)
        ue_scaled, has_ue = scale_user_emb(batch['ue'])
        user_tok = (self.user(ue_scaled) * has_ue)[:, None, :]
        ctx_masked, _, _ = self._encode_history(batch, user_tok, None, None, ssl_mask=ssl_mask)
        if len(pos_coords) > self.cfg.ssl_cap:
            perm = torch.randperm(len(pos_coords), device=ssl_mask.device)[: self.cfg.ssl_cap]
            pos_coords = pos_coords[perm]
        b_idx, k_idx = pos_coords[:, 0], pos_coords[:, 1]
        return self.compute_symmetric_infonce(
            ctx_masked[b_idx, k_idx + 1], batch['Eh'][b_idx, k_idx], batch['hi'][b_idx, k_idx], self.ssl_proj
        )

    def _build_cand_inputs(self, batch: dict[str, Tensor]) -> dict[str, Any]:
        """Build candidate tokens, similarity matrices, and active zero-init tower outputs."""
        batch, dropped = self._apply_calibrated_dropout(batch)
        cand_mask = batch['cm']
        hist_mask = batch['hm']
        hist_valid = hist_mask & (batch['he'] >= 0)
        has_cemb = (batch['ce'] >= 0) & cand_mask

        sim_ch = torch.bmm(batch['Ec'], batch['Eh'].transpose(1, 2))
        cand_cos = torch.bmm(batch['Ec'], batch['Ec'].transpose(1, 2)).float()
        sl_mat, scc_mat = self.compute_lsim(batch, has_cemb, hist_valid)

        with torch.autocast('cuda', enabled=False):
            blocks, feed_has_leak = self.build_feature_blocks(batch, dropped, sim_ch.float(), cand_cos, sl_mat)
            normed = self.normalize_feature_blocks(blocks, feed_has_leak)
            contrast_raw = self._contrast_fn(batch['Ec'], batch['Eh'], hist_valid, batch['hx'], sim_ch, has_cemb)
            miss_feats = self._compute_miss_emb_feats(batch, has_cemb)

        ue_scaled, has_ue = scale_user_emb(batch['ue'])
        user_tok = (self.user(ue_scaled) * has_ue)[:, None, :]
        dtype = user_tok.dtype
        item_tok = self.item((batch['Ec'] * EMB_SCALE).to(dtype)) * has_cemb[..., None].to(dtype)
        cat_tok = self.cat(batch['cat'].clamp(0, N_CATEGORIES - 1))
        core_tok = self.core_mlp(normed['core'].to(dtype))  # type: ignore[union-attr]

        f5_tok = (
            self.f5_tower(normed['f5'].to(dtype)) * feed_has_leak.to(dtype)
            if (self.f5_tower is not None and normed['f5'] is not None)
            else None
        )
        x2_tok = (
            self.sasha_x2_tower(normed['sasha_x2'].to(dtype)) * feed_has_leak.to(dtype)
            if (self.sasha_x2_tower is not None and normed['sasha_x2'] is not None)
            else None
        )
        ab_tok = (
            self.ab_tower(normed['ab'].to(dtype)) if (self.ab_tower is not None and normed['ab'] is not None) else None
        )
        cls_tok = (
            self.classic_tower(normed['classic'].to(dtype))
            if (self.classic_tower is not None and normed['classic'] is not None)
            else None
        )
        ist_tok = (
            self.ist_tower(normed['ist'].to(dtype))
            if (self.ist_tower is not None and normed['ist'] is not None)
            else None
        )
        df_tok = (
            self.df_tower(normed['df'].to(dtype)) if (self.df_tower is not None and normed['df'] is not None) else None
        )
        scf_tok = (
            self.sasha_cf_tower(normed['sasha_cf'].to(dtype))
            if (self.sasha_cf_tower is not None and normed['sasha_cf'] is not None)
            else None
        )
        spop_tok = (
            self.sasha_pop_tower(normed['sasha_pop'].to(dtype))
            if (self.sasha_pop_tower is not None and normed['sasha_pop'] is not None)
            else None
        )

        base_cand = (
            item_tok
            + cat_tok
            + core_tok
            + user_tok
            + (~has_cemb)[..., None].to(dtype) * self.cand_missing_vec
            + self.miss_emb_tower(miss_feats.to(dtype)) * cand_mask[..., None].to(dtype)
        )
        for extra_tok in (f5_tok, x2_tok, ab_tok, cls_tok, ist_tok, df_tok, scf_tok, spop_tok):
            if extra_tok is not None:
                base_cand = base_cand + extra_tok

        top10 = min(10, hist_mask.shape[1])
        mean_h10 = fn.normalize((batch['Eh'][:, :top10].float() * hist_valid[:, :top10, None]).sum(dim=1), dim=-1)
        user_unit = ue_scaled / EMB_SCALE
        up_in = torch.cat(
            [batch['Ec'].float() * user_unit[:, None, :], batch['Ec'].float() * mean_h10[:, None, :]], dim=2
        )
        up_tok = self.up((up_in * EMB_SCALE).to(dtype))
        tabr_tok = self.tabr_retrieval(batch['Ec'], batch['Eh'], hist_valid, has_cemb, batch['hx'], sim_ch)
        contrast_tok = self.contrast_proj(self.contrast_norm(contrast_raw).to(dtype))

        cand_init = self.cin(base_cand)
        cand_state = self.cin(base_cand + up_tok) + tabr_tok + contrast_tok
        return {
            'batch': batch,
            'user_tok': user_tok,
            'cand_init': cand_init,
            'cand_state': cand_state,
            'sim_ch': sim_ch,
            'cand_cos': cand_cos,
            'sl_mat': sl_mat,
            'scc_mat': scc_mat,
            'f5_norm': normed['f5'],
            'f5_tok': f5_tok,
            'x2_norm': normed['sasha_x2'],
            'x2_tok': x2_tok,
            'feed_has_leak': feed_has_leak,
            'cand_mask': cand_mask,
            'scale_terms': {
                'item_tok': item_tok,
                'user_tok': user_tok.expand_as(item_tok),
                'cat': cat_tok,
                'core_mlp': core_tok,
                'ab_tower': ab_tok,
                'f5_tower': f5_tok,
                'sasha_x2_tower': x2_tok,
                'sasha_cf_tower': scf_tok,
                'sasha_pop_tower': spop_tok,
                'classic_tower': cls_tok,
                'ist_tower': ist_tok,
                'tabr_out_std': tabr_tok,
            },
        }

    def forward(self, batch: dict[str, Tensor], with_aux: bool = False) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Forward pass returning (score, pos_score, incat_score) in float32."""
        ctx = self._build_cand_inputs(batch)
        mem, mem_mask, is_nonlatest = self._encode_history(
            ctx['batch'], ctx['user_tok'], ctx['cand_init'], ctx['cand_mask']
        )
        hidden = self._run_cand_stack(
            ctx['batch'],
            ctx['cand_state'],
            mem,
            mem_mask,
            ctx['sim_ch'],
            ctx['cand_cos'],
            ctx['sl_mat'],
            ctx['scc_mat'],
            is_nonlatest,
        )
        with torch.autocast('cuda', enabled=False):
            leak_mask = ctx['feed_has_leak'].squeeze(-1).float() * ctx['cand_mask'].float()
            leak_skip = torch.zeros_like(leak_mask)
            if self.f5_wide is not None and self.f5_tok_skip is not None and ctx['f5_norm'] is not None:
                leak_skip = (
                    self.f5_wide(ctx['f5_norm'].float()).squeeze(-1)
                    + self.f5_tok_skip(ctx['f5_tok'].float()).squeeze(-1)
                ) * leak_mask
            elif self.x2_wide is not None and self.x2_tok_skip is not None and ctx['x2_norm'] is not None:
                leak_skip = (
                    self.x2_wide(ctx['x2_norm'].float()).squeeze(-1)
                    + self.x2_tok_skip(ctx['x2_tok'].float()).squeeze(-1)
                ) * leak_mask
            hidden_f = hidden.float()
            score = self.head(hidden_f).squeeze(-1).float() + leak_skip
            pos_sc = self.position_head(hidden_f).squeeze(-1).float() if with_aux else None
            incat_sc = self.incat_pos_head(hidden_f).squeeze(-1).float() if with_aux else None
        return score, pos_sc, incat_sc

    @torch.no_grad()
    def inspect_init_scales(self, batch: dict[str, Tensor]) -> dict[str, float]:
        """Measure std of cand_tok summands and TabrSinkRetrieval key_diff/output for INIT SCALE CHECK."""
        was_train = self.training
        self.eval()
        self.tabr_retrieval.track_stats = True
        try:
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=batch['Ec'].is_cuda):
                ctx = self._build_cand_inputs(batch)
        finally:
            self.tabr_retrieval.track_stats = False
        mask = ctx['cand_mask']
        out: dict[str, float] = {}
        for name, tensor in ctx['scale_terms'].items():
            if tensor is None:
                continue
            out[name] = float(tensor.float()[mask].std().item())
        out['tabr_key_diff_std'] = self.tabr_retrieval.last_key_diff_std
        if was_train:
            self.train()
        return out


def weighted_listwise_zloss_nosync(
    logits: Tensor, targets: Tensor, mask: Tensor, feed_weights: Tensor, z_loss_weight: float = 1e-4
) -> tuple[Tensor, Tensor]:
    """Zero-sync listwise click softmax + optional z-loss returning (total_loss, raw_ce_tensor) on GPU."""
    scores = logits.float().masked_fill(~mask, PADDING_LOGIT)
    pos_mask = mask & (targets > 0.5)
    neg_mask = mask & (targets <= 0.5)
    total_clicks = pos_mask.float().sum(dim=1)
    clicked = (total_clicks > 0.0) & neg_mask.any(dim=1) & (feed_weights > 0.0)
    lse_neg = torch.logsumexp(scores.masked_fill(~neg_mask, PADDING_LOGIT), dim=1)
    safe_scores = torch.where(pos_mask, scores, lse_neg[:, None])
    pos_ce = (torch.logaddexp(safe_scores, lse_neg[:, None]) - safe_scores) * pos_mask.float()
    per_feed_ce = pos_ce.sum(dim=1) / total_clicks.clamp_min(1.0)
    w_eff = feed_weights.float() * clicked.float()
    w_sum = w_eff.sum().clamp_min(1e-6)
    ce_loss = (per_feed_ce * w_eff).sum() / w_sum
    z_pen = ((lse_neg * lse_neg) * w_eff).sum() / w_sum if z_loss_weight > 0.0 else 0.0
    raw_ce = (per_feed_ce * clicked.float()).sum() / clicked.float().sum().clamp_min(1.0)
    return ce_loss + z_loss_weight * z_pen, raw_ce.detach()


def weighted_listwise_zloss(
    logits: Tensor, targets: Tensor, mask: Tensor, feed_weights: Tensor, z_loss_weight: float = 1e-4
) -> tuple[Tensor, float]:
    """Pure non-competitive listwise click softmax (positive vs negatives via logaddexp) + optional z-loss."""
    loss, raw_ce = weighted_listwise_zloss_nosync(logits, targets, mask, feed_weights, z_loss_weight)
    return loss, float(raw_ce.item())


def pairwise_pos_loss(
    pos_scores: Tensor, positions: Tensor, mask: Tensor, prand: Tensor, no_sync: bool = False
) -> Tensor:
    """Pairwise logistic loss softplus(-(z_i - z_j)) over all pos_i < pos_j pairs on production feeds (prand < 0.5)."""
    ok = mask & (positions >= 0) & (prand[:, None] < 0.5)
    pair = ok[:, :, None] & ok[:, None, :] & (positions[:, :, None] < positions[:, None, :])
    pair_cnt = pair.float().sum(dim=(1, 2))
    valid_feed = pair_cnt > 0.5
    if not no_sync and not bool(valid_feed.any()):
        return torch.zeros((), device=pos_scores.device, dtype=torch.float32)
    z_f = pos_scores.float()
    diff = (z_f[:, :, None] - z_f[:, None, :]).masked_fill(~pair, 0.0)
    per_feed = (fn.softplus(-diff) * pair.float()).sum(dim=(1, 2)) / pair_cnt.clamp_min(1.0)
    return (per_feed * valid_feed.float()).sum() / valid_feed.float().sum().clamp_min(1.0)


def incat_listwise_pos_loss(
    incat_scores: Tensor,
    positions: Tensor,
    categories: Tensor,
    mask: Tensor,
    prand: Tensor,
    temperature: float = 3.0,
    no_sync: bool = False,
) -> Tensor:
    """Within-category listwise softmax(-rank_in_cat / tau) cross-entropy on production feeds (prand < 0.5)."""
    ok = mask & (positions >= 0) & (prand[:, None] < 0.5)
    valid_pair = ok[:, :, None] & ok[:, None, :]
    same_cat = (categories[:, :, None] == categories[:, None, :]) & valid_pair
    cat_cnt = same_cat.sum(dim=-1)
    multi = ok & (cat_cnt >= 2)
    if not no_sync and not bool(multi.any()):
        return torch.zeros((), device=incat_scores.device, dtype=torch.float32)

    rank_in_cat = (same_cat & (positions[:, None, :] < positions[:, :, None])).sum(dim=-1).float()
    scores_f = incat_scores.float()
    target_logits = -rank_in_cat / temperature
    pred_mat = scores_f[:, None, :].expand_as(same_cat).masked_fill(~same_cat, PADDING_LOGIT)
    lse_pred = torch.logsumexp(pred_mat, dim=-1)
    log_p = torch.where(multi, scores_f - lse_pred, torch.zeros_like(scores_f))
    tgt_mat = target_logits[:, None, :].expand_as(same_cat).masked_fill(~same_cat, PADDING_LOGIT)
    lse_tgt = torch.logsumexp(tgt_mat, dim=-1)
    target_p = torch.where(multi, torch.exp((target_logits - lse_tgt).clamp(-80.0, 0.0)), torch.zeros_like(scores_f))
    n_multi_cats = (multi.float() / cat_cnt.float().clamp_min(1.0)).sum(dim=1)
    per_feed_ce = -(target_p * log_p).sum(dim=1) / n_multi_cats.clamp_min(1.0)
    valid_feed = (prand < 0.5).float() * (n_multi_cats > 0.5).float()
    return (per_feed_ce * valid_feed).sum() / valid_feed.sum().clamp_min(1.0)
