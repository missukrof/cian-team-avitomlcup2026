from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from recipes_0400.common.constants import AGE_PROX_TOL, NEAR_DUP_COS_THR, scored_feed_mask
from recipes_0400.common.metrics import ndcg_pessimistic_per_feed
from recipes_0400.r1_unified_fusion.model_fusion import NEG, unit_vec
from recipes_0400.r6_ensemble_submit.judge_0400 import make_six_user_halves
from recipes_0400.v2_0406.module_b_hstu_rankformer import RMSNorm, SwiGLU


def build_top40_edge_tensor(
    c_emb: torch.Tensor,
    c_cat: torch.Tensor,
    f: torch.Tensor,
    stage1_scores: torch.Tensor,
    moda: torch.Tensor | None,
    valid: torch.Tensor,
) -> torch.Tensor:
    cn = unit_vec(c_emb.float())
    cos = torch.bmm(cn, cn.transpose(1, 2))
    same_cat = (c_cat.unsqueeze(2) == c_cat.unsqueeze(1)).float()
    f4 = f[..., 3].float()
    near_dup = (
        same_cat
        * ((f4.unsqueeze(2) - f4.unsqueeze(1)).abs() <= AGE_PROX_TOL).float()
        * (cos >= NEAR_DUP_COS_THR).float()
    )

    ff = f[..., :5].float()
    df = (ff.unsqueeze(2) - ff.unsqueeze(1)).clamp(-2.0, 2.0)

    ss = stage1_scores.float()
    ds = (ss.unsqueeze(2) - ss.unsqueeze(1)).clamp(-6.0, 6.0)

    if moda is not None:
        m_sel = torch.stack([moda[..., 0], moda[..., 6], moda[..., 13], moda[..., 23]], dim=-1).float()
        dm = (m_sel.unsqueeze(2) - m_sel.unsqueeze(1)).clamp(-4.0, 4.0)
    else:
        dm = df.new_zeros(*df.shape[:3], 4)

    pair_m = (valid.unsqueeze(2) & valid.unsqueeze(1)).float().unsqueeze(-1)
    edge = (
        torch.cat(
            [
                torch.stack([cos, same_cat, near_dup], dim=-1),
                df,
                ds,
                dm,
            ],
            dim=-1,
        )
        * pair_m
    )
    return edge


class PairwiseEdgeBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, edge_dim: int, drop: float = 0.05):
        super().__init__()
        assert d % n_heads == 0
        self.d = d
        self.nh = n_heads
        self.dh = d // n_heads
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.edge_bias = nn.Sequential(nn.Linear(edge_dim, n_heads * 2), nn.SiLU(), nn.Linear(n_heads * 2, n_heads))
        self.edge_val = nn.Linear(edge_dim, d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.ffn = SwiGLU(d, mult=2.5, drop=drop)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, edge: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:

        B, K, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, K, self.nh, self.dh).transpose(1, 2)
        k = k.view(B, K, self.nh, self.dh).transpose(1, 2)
        v = v.view(B, K, self.nh, self.dh).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)
        eb = self.edge_bias(edge).permute(0, 3, 1, 2)
        logits = (logits + eb).masked_fill(~valid.unsqueeze(1).unsqueeze(2), NEG)
        attn = self.drop(F.softmax(logits.float(), dim=-1).to(x.dtype))

        agg_v = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, K, D)
        attn_mean = attn.mean(dim=1)
        edge_ctx = torch.einsum('bij,bije->bie', attn_mean, edge)
        agg = agg_v + self.edge_val(edge_ctx)

        x = x + self.drop(self.out_proj(agg))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x * valid.unsqueeze(-1).to(x.dtype)


class Top40PairwiseRerankerV2(nn.Module):
    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        d: int = 512,
        n_heads: int = 8,
        n_layers: int = 6,
        drop: float = 0.05,
    ):
        super().__init__()
        self.node_in = nn.Sequential(
            nn.Linear(node_dim, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.edge_norm = RMSNorm(edge_dim)
        self.blocks = nn.ModuleList(
            [PairwiseEdgeBlock(d, n_heads=n_heads, edge_dim=edge_dim, drop=drop) for _ in range(n_layers)]
        )
        self.final_norm = RMSNorm(d)
        self.delta_head = nn.Linear(d, 1)

        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def forward(
        self,
        node_feat: torch.Tensor,
        edge_feat: torch.Tensor,
        base_score: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        x = self.node_in(node_feat) * valid.unsqueeze(-1).to(node_feat.dtype)
        e = self.edge_norm(edge_feat)
        for blk in self.blocks:
            x = blk(x, e, valid)
        delta = self.delta_head(self.final_norm(x)).squeeze(-1)
        out = (base_score.float() + delta.float()).masked_fill(~valid, NEG)
        return out


def splice_top40_above_tail(
    c_off: np.ndarray,
    base_scores: np.ndarray,
    topk_local_idx: list[np.ndarray],
    topk_new_scores: list[np.ndarray],
    *,
    margin: float = 1e-3,
) -> np.ndarray:
    out = np.asarray(base_scores, dtype=np.float64).copy()
    nf = len(c_off) - 1
    assert len(topk_local_idx) == nf and len(topk_new_scores) == nf
    for f in range(nf):
        a, b = int(c_off[f]), int(c_off[f + 1])
        m = b - a
        idx = np.asarray(topk_local_idx[f], dtype=np.int64)
        sc_new = np.asarray(topk_new_scores[f], dtype=np.float64)
        if len(idx) == 0:
            continue
        if len(idx) >= m:
            out[a + idx] = sc_new
            continue
        in_top = np.zeros(m, dtype=bool)
        in_top[idx] = True
        tail_max = float(out[a:b][~in_top].max())
        top_min = float(sc_new.min())
        shift = (tail_max + margin - top_min) if top_min <= tail_max + margin else 0.0
        out[a + idx] = sc_new + shift
    return out


def apply_expanded_link_k_leak(
    feed_id: np.ndarray,
    user_id: np.ndarray,
    ts: np.ndarray,
    c_off: np.ndarray,
    c_items: np.ndarray,
    h_off: np.ndarray,
    h_items: np.ndarray,
    base_scores: np.ndarray,
    *,
    min_shared: int = 12,
    min_jaccard: float = 0.20,
    max_dt_sec: int = 48 * 3600,
    boost_sigma: float = 4.0,
    include_cross_uid: bool = True,
) -> tuple[np.ndarray, dict]:
    nf = len(feed_id)
    out = np.asarray(base_scores, dtype=np.float64).copy()
    sc_mask = scored_feed_mask(feed_id, user_id, ts)
    target_feeds = np.flatnonzero(sc_mask) if include_cross_uid else np.flatnonzero(sc_mask & (user_id == 0))
    if len(target_feeds) == 0:
        return out, {'scored_checked': 0, 'anon_linked': 0, 'cross_uid_linked': 0, 'boosted_rows': 0}

    h_sets: list[set[int]] = []
    item_to_feeds: dict[int, list[int]] = {}
    for f in range(nf):
        s = set(int(x) for x in h_items[int(h_off[f]) : int(h_off[f + 1])] if x > 0)
        h_sets.append(s)
        for it in s:
            item_to_feeds.setdefault(it, []).append(f)

    anon_linked = 0
    cross_uid_linked = 0
    boosted_rows = 0
    for f in target_feeds:
        sf = h_sets[f]
        if len(sf) < min_shared:
            continue
        t_f = int(ts[f])
        counts: dict[int, int] = {}
        for it in sf:
            flist = item_to_feeds.get(it)
            if flist is None or len(flist) > 1500:
                continue
            for g in flist:
                if g == f:
                    continue
                dt = int(ts[g]) - t_f
                if 0 < dt <= max_dt_sec:
                    counts[g] = counts.get(g, 0) + 1
        later_matches = []
        for g, c in counts.items():
            if c < min_shared:
                continue
            union_sz = len(sf) + len(h_sets[g]) - c
            if union_sz > 0 and (c / union_sz) >= min_jaccard:
                later_matches.append(g)
        if not later_matches:
            continue

        new_items: set[int] = set()
        for g in later_matches:
            new_items.update(h_sets[g] - sf)
        if not new_items:
            continue

        lo, hi = int(c_off[f]), int(c_off[f + 1])
        c_f = c_items[lo:hi]
        hits = np.array([int(x) in new_items for x in c_f], dtype=np.bool_)
        if hits.any():
            if int(user_id[f]) == 0:
                anon_linked += 1
            else:
                cross_uid_linked += 1
            boosted_rows += int(hits.sum())
            sd = max(float(out[lo:hi].std()), 1.0)
            out[lo:hi][hits] += boost_sigma * sd

    return out, {
        'scored_checked': int(len(target_feeds)),
        'anon_linked': anon_linked,
        'cross_uid_linked': cross_uid_linked,
        'boosted_rows': boosted_rows,
        'min_shared': min_shared,
        'min_jaccard': min_jaccard,
        'max_dt_sec': max_dt_sec,
    }


def verify_oof_six_halves_gate(
    feed_id: np.ndarray,
    user_id: np.ndarray,
    ts: np.ndarray,
    c_off: np.ndarray,
    y_val: np.ndarray,
    base_val_score: np.ndarray,
    oof_val_score: np.ndarray,
    *,
    min_halves: int = 6,
) -> dict:
    """Strict 6-half user-disjoint acceptance gate for 5-fold user-OOF val adaptation."""
    sc = scored_feed_mask(feed_id, user_id, ts)
    M = np.diff(c_off).astype(np.int64)
    code = np.repeat(np.arange(len(feed_id), dtype=np.int64), M)
    b_nd = ndcg_pessimistic_per_feed(code, y_val, base_val_score, cast_fp32=False)
    o_nd = ndcg_pessimistic_per_feed(code, y_val, oof_val_score, cast_fp32=False)
    halves = make_six_user_halves(user_id, feed_id)
    hm6 = [sc & (~h) for h in halves] + [sc & h for h in halves]
    h_deltas = [float(o_nd[m].mean() - b_nd[m].mean()) for m in hm6]
    halves_won = int(sum(d > 0.0 for d in h_deltas))
    overall_delta = float(o_nd[sc].mean() - b_nd[sc].mean())
    accepted = (overall_delta > 0.0) and (halves_won >= min_halves)
    return {
        'base_ndcg': round(float(b_nd[sc].mean()), 6),
        'oof_ndcg': round(float(o_nd[sc].mean()), 6),
        'delta': round(overall_delta, 6),
        'halves_won': halves_won,
        'min_half_delta': round(float(min(h_deltas)), 6),
        'accepted': accepted,
    }
