from __future__ import annotations

import copy
import gc
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..metrics import per_feed_ndcg_fast
from .feeds import UINT8_SCALE, FeedStore
from .histories import HistoryStore
from .model import HistoryEncoder
from .learned_metrics import LearnedMetrics
from .numeric import NUM_EMB_DEFAULTS, num_emb_hparams, numeric_input
from .pretrain import pick_device
from .averaging import avg_hparams, build_averages, swapped_weights
from .distill import kd_hparams, kd_term
from .fate import fate_hparams, fate_loss, fresh_linear
from .mhm import MHM_MAX_TOKENS, masked_item_infonce, mhm_hparams, sample_history_mask
from .next_item import NXT_SEED, next_item_loss, nxt_hparams, pooled_history
from .recent_ssl import PW_SEED, RecentHead, pw_hparams, rc_hparams, recent_objective
from .semantic_id import SemanticIdInput, sid_hparams, sid_on
from .production import POS_DEFAULTS, POS_MODES, PositionTower, pos_hparams, production_order_loss
from .tricks import click_loss, rdrop_kl, tricks_hparams, tricks_on, truncate_history
from .package import (
    KDH_SEED,
    Z_SEED,
    ContrastiveProj,
    build_optimizer,
    contrastive_loss,
    corrupt_batch,
    diversity_penalty,
    drop_history_events_v2,
    ranknet_loss,
    sam_perturb,
    sam_restore,
    z_hparams,
)

N_CATS = 128


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


class MLP(nn.Sequential):
    def __init__(self, dims: list[int], dropout: float):
        layers: list[nn.Module] = []
        for a, b in zip(dims[:-2], dims[1:-1]):
            layers += [nn.Linear(a, b), nn.GELU(), nn.Dropout(dropout)]
        layers.append(nn.Linear(dims[-2], dims[-1]))
        super().__init__(*layers)

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        """Activations entering the last Linear (self[-1](self.hidden(x)) == self(x))."""
        for layer in list(self)[:-1]:
            x = layer(x)
        return x


class FeedRanker(nn.Module):
    def __init__(
        self,
        n_num: int,
        d: int = 128,
        cat_dim: int = 16,
        hidden: tuple[int, ...] = (512, 256),
        dropout: float = 0.1,
        num_emb: str = 'linear',
        num_bins: int = 32,
        num_dim: int = 16,
        num_sigma: float = 1.0,
        pos_mode: str = 'input',
        aux_head: bool = False,
        tok_dim: int = 64,
        tok_layers: int = 1,
        tok_heads: int = 4,
        columns: list[str] | None = None,
        fate_k: int = 0,
        sid: dict | None = None,
        kd_head: bool = False,
        cl_dim: int = 0,
    ):
        """num_*: how the numeric codes enter (nn/numeric.py): one shared Linear (linear, the original model), a
        piecewise-linear embedding per feature (ple), periodic embeddings per feature (plr) or feature-group tokens mixed by a small
        transformer (tokens: needs `columns`, the feature names; tok_* size the token mixer).
        pos_mode (nn/production.py): pos_rel as an input (input, the original model), in an additive training-only tower
        (tower) or not used (none). aux_head: a second output on the head's last hidden layer for the production order.
        fate_k > 0 (stage Y, nn/fate.py): K item-fate outputs on the same hidden layer, created from their own generator - every other
        weight starts as in the model without them. sid (stage S, nn/semantic_id.py): {levels, k, dim, vocab, prefix_bits} - learned
        identities of the candidates (semantic-ID code tables, frequent-item table) added to the item vector through a projection that
        starts at zero; drawn from their own generator, so every other weight starts as in the model without them."""
        super().__init__()
        if pos_mode not in POS_MODES:
            raise ValueError(f'pos_mode must be one of {POS_MODES}, got {pos_mode!r}')
        if aux_head and pos_mode == 'input':
            raise ValueError(
                'aux_head needs pos_mode tower or none: with the position as an input the head would copy it'
            )
        self.pos_input = pos_mode == 'input'
        names = None if columns is None else list(columns) + (['pos_rel'] if self.pos_input else [])
        if names is not None and len(names) != n_num + self.pos_input:
            raise ValueError(f'{len(columns)} column names for {n_num} numeric features')
        self.num = numeric_input(
            n_num + self.pos_input,
            d,
            num_emb,
            num_bins,
            num_dim,
            num_sigma,
            names=names,
            tok_dim=tok_dim,
            tok_layers=tok_layers,
            tok_heads=tok_heads,
            dropout=dropout,
        )
        self.cat = nn.Embedding(N_CATS, cat_dim)
        self.item = nn.Linear(128, d)
        self.user = nn.Linear(128, d)
        self.in_dim = d + cat_dim + 3 * d
        self.head = MLP([self.in_dim, *hidden, 1], dropout)
        self.pos_tower = PositionTower() if pos_mode == 'tower' else None
        self.aux_out = nn.Linear(self.head[-1].in_features, 1) if aux_head else None
        self.mhm_proj = None
        if fate_k < 0:
            raise ValueError(f'fate_k must be >= 0, got {fate_k}')

        self.fate_out = fresh_linear(self.head[-1].in_features, fate_k) if fate_k else None
        self.nxt_out = None
        self.rc_head = None

        self.sid_in = SemanticIdInput(d, **sid) if sid else None

        self.kd_out = fresh_linear(self.head[-1].in_features, 1, seed=KDH_SEED) if kd_head else None
        self.cl_proj = ContrastiveProj(self.head[-1].in_features, cl_dim) if cl_dim else None

    def candidate_vectors(self, x, pos_rel, cat, item_e, user_e, sid=None) -> torch.Tensor:
        """x [B,L,F], pos_rel [B,L], cat [B,L] long, item_e [B,L,128] unit, user_e [B,128] unit -> [B, L, in_dim].
        pos_rel is ignored unless the model takes the position as an input. sid: the batch's {"codes", "items"} (FeedBatcher(sid=True))
        when the model has the semantic-ID block - its learned identity is added to the item vector."""
        num = self.num(torch.cat([x, pos_rel.unsqueeze(-1)], -1) if self.pos_input else x)
        it = self.item(item_e)
        if self.sid_in is not None:
            if sid is None:
                raise ValueError(
                    "the model has the semantic-ID block but the batch carries no 'sid': build the batcher with sid=True on a "
                    'store with attach_sid'
                )
            it = it + self.sid_in(sid.get('codes'), sid.get('items')).to(it.dtype)
        us = self.user(user_e).unsqueeze(1).expand_as(it)
        return torch.cat([num, self.cat(cat), it, us, it * us], -1)

    def forward(self, x, pos_rel, cat, item_e, user_e, sid=None) -> torch.Tensor:
        return self.head(self.candidate_vectors(x, pos_rel, cat, item_e, user_e, sid)).squeeze(-1)

    def representation(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        """[B, L, head input] - what the MLP head scores."""
        return self.candidate_vectors(b['x'], b['pos_rel'], b['cat'], b['item_e'], b['user_e'], b.get('sid'))

    @staticmethod
    def fp32_out(layer: nn.Linear, hidden: torch.Tensor) -> torch.Tensor:
        """[B, L] output of a final Linear computed in fp32 even under bf16 autocast (): a bf16 score keeps 8 mantissa bits,
        so scores of one feed collide (a tower model, scored in one pass, had 23% of val rows in within-feed ties) and NDCG then
        depends on how ties are broken. The trunk stays in bf16; without autocast this is exactly layer(hidden)."""
        return FeedRanker.fp32_linear(layer, hidden).squeeze(-1)

    @staticmethod
    def fp32_linear(layer: nn.Linear, hidden: torch.Tensor) -> torch.Tensor:
        """[..., out] = layer(hidden) in fp32 under bf16 autocast (see fp32_out), without squeezing the output dimension."""
        dev = hidden.device.type
        if dev in ('cuda', 'cpu'):
            with torch.autocast(device_type=dev, enabled=False):
                return layer(hidden.float())
        return layer(hidden)

    def score(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        """The ranking score (relevance; with pos_mode input it depends on the filled position)."""
        return self.fp32_out(self.head[-1], self.head.hidden(self.representation(b)))

    def _heads(self, hidden: torch.Tensor) -> dict[str, torch.Tensor | None]:
        return {
            'score': self.fp32_out(self.head[-1], hidden),
            'aux': None if self.aux_out is None else self.fp32_out(self.aux_out, hidden),
            'fate': None if self.fate_out is None else self.fp32_linear(self.fate_out, hidden),
            'kdh': None if self.kd_out is None else self.fp32_out(self.kd_out, hidden),
            'hidden': hidden if self.cl_proj is not None else None,
        }

    def outputs(self, b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """{"score": [B, L], "aux": [B, L] production-order score or None, "fate": [B, L, K] item-fate outputs or None, "kdh": [B, L]
        KD-head score or None, "hidden": the last hidden layer (contrastive models) or None}: one pass through the shared trunk."""
        if self.aux_out is None and self.fate_out is None and self.kd_out is None and self.cl_proj is None:
            return {'score': self.score(b), 'aux': None, 'fate': None, 'kdh': None, 'hidden': None}
        return self._heads(self.head.hidden(self.representation(b)))

    def click_logits(self, score: torch.Tensor, b: dict[str, torch.Tensor], pos_dropout: float = 0.0) -> torch.Tensor:
        """Training logits of the click loss: the score plus, with the position tower, the exposure term of the displayed
        position; observation dropout zeroes that term for a random share pos_dropout of the candidates."""
        if self.pos_tower is None:
            return score
        g = self.pos_tower(b['pos_rel'], b['m'], b.get('valid')).to(score.dtype)
        if self.training and pos_dropout > 0:
            g = g * (torch.rand_like(g) >= pos_dropout)
        return score + g


class HistoryFeedRanker(FeedRanker):
    """Stage B (H3): one transformer over [history events; candidates]. History tokens attend to history,
    candidates attend to history and to each other; candidate states join the candidate vector in the MLP head."""

    def __init__(
        self,
        n_num: int,
        d: int = 128,
        cat_dim: int = 16,
        hidden: tuple[int, ...] = (512, 256),
        dropout: float = 0.1,
        n_layers: int = 2,
        n_heads: int = 4,
        max_hist: int = 64,
        num_emb: str = 'linear',
        num_bins: int = 32,
        num_dim: int = 16,
        num_sigma: float = 1.0,
        pos_mode: str = 'input',
        aux_head: bool = False,
        mhm: bool = False,
        tok_dim: int = 64,
        tok_layers: int = 1,
        tok_heads: int = 4,
        columns: list[str] | None = None,
        cv_bias: int = 0,
        fate_k: int = 0,
        nxt: bool = False,
        sid: dict | None = None,
        rc: bool = False,
        kd_head: bool = False,
        cl_dim: int = 0,
        lm: dict | None = None,
    ):
        """lm (stage TM, nn/learned_metrics.py): {P, r, att, feat} - learned similarity metrics of the content vectors: their cosines as
        candidate -> history attention logits and as summaries in the candidate token; zero / own-generator init, created last, so the
        model starts as exactly the one without them. None = off.
        rc (stage W, nn/recent_ssl.py): the head of the within-category recent-event objective (its own pass; the ranking score never reads it); created
        last from its own generator, so the other weights start as without it.
        nxt (stage Q, nn/next_item.py): a Linear head on the masked mean of the history states predicts the direction of the person's
        next novel items (extras/next_item.py); created last from its own generator, so the other weights start as without it.
        cv_bias C > 0 (stage V, nn/attn_bias.py): the attention logit of a candidate on a history event gets + w_h . f, f [C] = the
        co-visitation channels of that (candidate, event) pair (0 where they do not link), w [heads, C] learned, zero at init - the model
        starts exactly as the one without the bias. Shared by the layers (one attention mask). fate_k: see FeedRanker."""
        super().__init__(
            n_num,
            d,
            cat_dim,
            hidden,
            dropout,
            num_emb,
            num_bins,
            num_dim,
            num_sigma,
            pos_mode,
            aux_head,
            tok_dim,
            tok_layers,
            tok_heads,
            columns,
            fate_k=fate_k,
            sid=sid,
            kd_head=kd_head,
            cl_dim=cl_dim,
        )
        if cv_bias < 0:
            raise ValueError(f'cv_bias must be >= 0 channels, got {cv_bias}')
        self.encoder = HistoryEncoder(d=d, n_layers=n_layers, n_heads=n_heads, max_len=max_hist, dropout=dropout)
        self.cand_proj = nn.Sequential(nn.Linear(self.in_dim, d), nn.LayerNorm(d))
        self.cand_type = nn.Parameter(torch.zeros(d))
        self.head = MLP([self.in_dim + d, *hidden, 1], dropout)
        if aux_head:
            self.aux_out = nn.Linear(self.head[-1].in_features, 1)
        self.n_heads = n_heads
        if mhm:
            self.mhm_mask = nn.Parameter(torch.empty(d).normal_(std=0.02))
            self.mhm_proj = nn.Linear(d, 128)
            self.mhm_log_tau = nn.Parameter(torch.tensor(-2.3))

        self.cvb_w = nn.Parameter(torch.zeros(n_heads, cv_bias)) if cv_bias else None
        self.nxt_out = fresh_linear(d, 128, seed=NXT_SEED) if nxt else None
        self.rc_head = RecentHead(d) if rc else None
        self.lm = LearnedMetrics(n_heads, d, **lm) if lm else None

    def outputs(self, b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """FeedRanker.outputs plus "nxt" [B, 128] (next-novel-item direction) when the model has the stage-Q head."""
        if self.nxt_out is None:
            return super().outputs(b)
        cv, states, hs = self._encode(b)
        out = self._heads(self.head.hidden(torch.cat([cv, states], -1)))
        out['nxt'] = self.fp32_linear(self.nxt_out, pooled_history(hs, b['h_valid']))
        return out

    def attention_mask(
        self,
        b: dict[str, torch.Tensor],
        allowed: torch.Tensor,
        Lh: int,
        Lc: int,
        dtype: torch.dtype,
        extra: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """[B * heads, S, S] mask of the joint encoder from allowed [B, S, S] (True = may attend): bool (True = blocked) without the
        co-visitation bias; with it a float mask - -inf where blocked, else 0 plus, for a candidate query on a history key, w_h . f
        (b["cvb"] [B, Lc, Lh, C], FeedBatcher(cv_bias=True)). The bias is computed elementwise in fp32 (no autocast cast of the weights)."""
        if self.cvb_w is None and extra is None:
            return (~allowed).repeat_interleave(self.n_heads, dim=0)
        B = allowed.shape[0]
        S = Lh + Lc
        fm = torch.zeros(B, self.n_heads, S, S, dtype=torch.float32, device=allowed.device)
        if extra is not None:
            fm[:, :, Lh:, :Lh] = extra.float()
        if self.cvb_w is None:
            fm = fm.masked_fill(~allowed[:, None], float('-inf'))
            return fm.reshape(B * self.n_heads, S, S).to(dtype)
        if 'cvb' not in b:
            raise ValueError(
                "the model has the co-visitation attention bias but the batch has no 'cvb': build the batcher with cv_bias=True "
                'on a store with attach_cv_bias'
            )
        f = b['cvb']
        if tuple(f.shape) != (B, Lc, Lh, self.cvb_w.shape[1]):
            raise ValueError(f'cvb batch of shape {tuple(f.shape)}, the model needs {(B, Lc, Lh, self.cvb_w.shape[1])}')
        bias = (f.float().unsqueeze(1) * self.cvb_w.float()[None, :, None, None, :]).sum(-1)
        fm[:, :, Lh:, :Lh] = fm[:, :, Lh:, :Lh] + bias
        fm = fm.masked_fill(~allowed[:, None], float('-inf'))
        return fm.reshape(B * self.n_heads, S, S).to(dtype)

    def load_pretrained_encoder(self, path: Path) -> None:
        ck = torch.load(path, map_location='cpu')
        missing, unexpected = self.encoder.load_state_dict(ck['state_dict'], strict=False)
        if unexpected:
            raise ValueError(f'unexpected keys in pretrained encoder: {unexpected}')

    def representation(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        cv, states, _ = self._encode(b)
        return torch.cat([cv, states], -1)

    def _encode(self, b: dict[str, torch.Tensor], hist_mask: torch.Tensor | None = None):
        """(candidate vectors [B, Lc, in_dim], candidate states [B, Lc, d], history states [B, Lh, d]). hist_mask [B, Lh] bool:
        those history events enter with the learned mask vector instead of their item content (MHM training only)."""
        cv = self.candidate_vectors(b['x'], b['pos_rel'], b['cat'], b['item_e'], b['user_e'], b.get('sid'))
        cand_tok = self.cand_proj(cv) + self.cand_type
        lm_bias = None
        if self.lm is not None:
            cp, S_lm, hv_lm = self.lm.geometry(b['item_e'], b['h_e'], b['h_valid'], hist_mask)
            if self.lm.out_w is not None:
                cand_tok = cand_tok + self.lm.inject(self.lm.features(cp, S_lm, hv_lm, b)).to(cand_tok.dtype)
            if self.lm.att is not None:
                lm_bias = self.lm.bias(S_lm)
        if hist_mask is None:
            hist_tok = self.encoder.tokens(b['h_e'], b['h_type'], b['h_source'], b['h_cat'])
        else:
            enc = self.encoder
            content = enc.item_proj(b['h_e'])
            content = torch.where(hist_mask.unsqueeze(-1), self.mhm_mask.to(content.dtype), content)
            pos = torch.arange(content.shape[1], device=content.device)
            hist_tok = enc.in_norm(
                content
                + enc.type_emb(b['h_type'])
                + enc.source_emb(b['h_source'])
                + enc.cat_emb(b['h_cat'])
                + enc.pos_emb(pos)[None]
            )
        B, Lh, Lc = hist_tok.shape[0], hist_tok.shape[1], cand_tok.shape[1]
        seq = torch.cat([hist_tok, cand_tok], 1)
        valid = torch.cat([b['h_valid'], b['valid']], 1)
        is_hist_q = torch.zeros(Lh + Lc, dtype=torch.bool, device=seq.device)
        is_hist_q[:Lh] = True

        allowed = valid[:, None, :] & (~is_hist_q[None, :, None] | is_hist_q[None, None, :])
        allowed = allowed | ~valid[:, :, None]
        mask = self.attention_mask(b, allowed, Lh, Lc, seq.dtype, lm_bias)
        h = self.encoder.encoder(seq, mask=mask)
        return cv, self.encoder.out_norm(h[:, Lh:]), self.encoder.out_norm(h[:, :Lh])

    def recent_scores(
        self, hb: dict[str, torch.Tensor], q_e: torch.Tensor, q_cat: torch.Tensor, q_ok: torch.Tensor
    ) -> torch.Tensor:
        """Stage W (nn/recent_ssl.py): fp32 scores [Bq, Q] of candidate-like tokens - content q_e [Bq, Q, 128] + category q_cat - that
        attend to the (truncated) histories hb and to themselves only, through the shared encoder; history queries see history only."""
        if self.rc_head is None:
            raise ValueError('recent_scores: the model was built without rc')
        enc = self.encoder
        hist_tok = enc.tokens(hb['h_e'], hb['h_type'], hb['h_source'], hb['h_cat'])
        content = self.rc_head.norm(enc.item_proj(q_e) + enc.cat_emb(q_cat.clamp(0, N_CATS - 1)))
        seq = torch.cat([hist_tok, content + self.cand_type], 1)
        Lh, S = hist_tok.shape[1], hist_tok.shape[1] + content.shape[1]
        hv = hb['h_valid']
        keys = torch.cat([hv, torch.zeros_like(q_ok)], 1)
        is_q = torch.cat([torch.zeros_like(hv), q_ok], 1)
        allowed = keys[:, None, :] | (torch.eye(S, dtype=torch.bool, device=seq.device)[None] & is_q[:, :, None])
        allowed = allowed | ~torch.cat([hv, q_ok], 1)[:, :, None]
        h = enc.encoder(seq, mask=(~allowed).repeat_interleave(self.n_heads, dim=0))
        st = enc.out_norm(h[:, Lh:])
        dev = st.device.type
        with torch.autocast(device_type=dev, enabled=False) if dev in ('cuda', 'cpu') else _null():
            return self.rc_head.mlp(torch.cat([st, content], -1).float()).squeeze(-1)

    def outputs_mhm(
        self, b: dict[str, torch.Tensor], rate: float, max_tokens: int = MHM_MAX_TOKENS
    ) -> dict[str, torch.Tensor]:
        """Training pass with masked history modelling: {"score", "aux", "mhm"} from ONE forward over the masked history
        (the candidates see the masked history too - event dropout); "mhm" = InfoNCE of the masked events (nn/mhm.py)."""
        if self.mhm_proj is None:
            raise ValueError('outputs_mhm: the model was built without mhm')
        mask = sample_history_mask(b['h_valid'], rate, max_tokens)
        cv, states, hist_states = self._encode(b, mask)
        out = self._heads(self.head.hidden(torch.cat([cv, states], -1)))
        out['mhm'] = masked_item_infonce(
            self.mhm_proj(hist_states[mask]), b['h_e'][mask], b['h_tok'][mask], self.mhm_log_tau
        )
        return out


def random_display_positions(lengths: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Relative positions for rows grouped by feed (feed i has lengths[i] consecutive rows): within each feed a uniformly random
    permutation of k/(m-1), k = 0..m-1 (a single-row feed gets 0). Marginally uniform per candidate, no two candidates share a slot."""
    lengths = np.asarray(lengths, dtype=np.int64)
    n = int(lengths.sum())
    feed = np.repeat(np.arange(len(lengths)), lengths)
    order = np.lexsort((rng.random(n), feed))
    rank = np.empty(n, np.int64)
    rank[order] = np.arange(n) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    return (rank / np.maximum(lengths[feed] - 1, 1)).astype(np.float32)


def listwise_loss(scores: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Softmax cross-entropy per feed, averaged over the feed's positives (ListMLE for one positive), mean over feeds."""
    logp = F.log_softmax(scores.masked_fill(~valid, -1e4), dim=-1)
    pos = (target > 0) & valid
    n_pos = pos.sum(-1)
    has = n_pos > 0
    per_feed = -(logp * pos.float()).sum(-1)[has] / n_pos[has].float()
    return per_feed.mean()


def within_category_loss(
    scores: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, cat: torch.Tensor
) -> torch.Tensor:
    """Softmax cross-entropy of each positive against the listed candidates of ITS OWN category only (: ~70% of the
    shortfall is the choice inside the clicked category, where the model leans on similarity to the history). Mean over the
    positives whose category has >= 2 listed candidates, then over the feeds that have one; a batch without any adds 0."""
    s = scores.masked_fill(~valid, -1e4)
    same = (cat[:, :, None] == cat[:, None, :]) & valid[:, None, :] & valid[:, :, None]
    lse = torch.logsumexp(s[:, None, :].expand(-1, s.shape[1], -1).masked_fill(~same, -1e4), dim=-1)
    use = (target > 0) & valid & (same.sum(-1) >= 2)
    n = use.sum(-1)
    has = n > 0
    if not bool(has.any()):
        return scores.sum() * 0.0
    return (((lse - s) * use).sum(-1)[has] / n[has]).mean()


class FeedBatcher:
    """Pads a set of feeds into dense tensors on the device; int8 tables stay on the device. With a HistoryStore
    aligned to the FeedStore (same feed order) the batch also carries the history tokens; with per-row teacher log-probabilities
    (nn/distill.py, the store's row order) it carries them as "teacher"."""

    def __init__(
        self,
        store: FeedStore,
        device: torch.device,
        hist: HistoryStore | None = None,
        masked_columns: list[str] | None = None,
        release_host: bool = False,
        teacher: np.ndarray | None = None,
        cv_bias: bool = False,
        fate: bool = False,
        nxt: bool = False,
        sid: bool = False,
    ):
        """release_host: drop the stores' numpy embedding tables once they are copied to the device (the batcher only
        reads the device copies). On MPS this halves the RAM taken by the tables (1 M feeds: ~4 GB); on CPU the tensor
        shares the numpy buffer, so releasing is free. The stores' emb fields become None (do not save them afterwards).
        cv_bias: batches carry "cvb" [B, Lc, Lh, C] - the co-visitation channels of every (candidate, history column) pair from the
        store's attached CvBias (nn/attn_bias.py attach_cv_bias); needs the history store, whose window the columns index.
        fate: batches carry "fate" [B, L, K] - the item-fate targets of the store's attached FateTargets (extras/item_fate.py
        attach_fate; NaN = no label, pads NaN).
        nxt: batches carry "nxt" [B, 128] - the next-novel-item targets of the store's attached NextTargets (extras/next_item.py
        attach_next; NaN rows = no target).
        sid: batches carry "sid" = {"codes" [B, L, levels] long (0 = missing, else code + 1), "items" [B, L] long (0 = cold)} from the
        store's attached SidCodes (extras/semantic_id.py attach_sid) - the stage-S input block."""
        self.s, self.dev, self.h = store, device, hist
        self.fate = None
        self.nxt = None
        self.sid = None
        if sid:
            sc = getattr(store, 'sid', None)
            if sc is None:
                raise ValueError(
                    'sid: the feed store has no attached semantic-ID codes (extras/semantic_id.py attach_sid)'
                )
            if store.emb is None or sc.codes.shape[0] != store.emb.shape[0] or sc.items.shape != (len(store.target),):
                raise ValueError('sid: the attached codes do not match the store (embedding-table rows / store rows)')
            self.sid = sc
        if nxt:
            nt = getattr(store, 'next', None)
            if nt is None:
                raise ValueError(
                    'nxt: the feed store has no attached next-item targets (extras/next_item.py attach_next)'
                )
            if nt.values.shape != (store.n_feeds, 128):
                raise ValueError(f'next-item targets of shape {nt.values.shape} for a store of {store.n_feeds} feeds')
            self.nxt = nt.values
        if fate:
            ft = getattr(store, 'fate', None)
            if ft is None:
                raise ValueError(
                    'fate: the feed store has no attached item-fate targets (extras/item_fate.py attach_fate)'
                )
            if ft.values.shape != (len(store.target), len(ft.channels)):
                raise ValueError(f'fate targets of shape {ft.values.shape} for a store of {len(store.target)} rows')
            self.fate = ft.values
        self.mask_idx = np.array([store.columns.index(c) for c in (masked_columns or [])], dtype=np.int64)
        if hist is not None and (len(hist.feed_id) != store.n_feeds or not np.array_equal(hist.feed_id, store.feed_id)):
            raise ValueError('history store is not aligned with the feed store (feed_id order differs)')
        self.cvb = None
        if cv_bias:
            if hist is None:
                raise ValueError('cv_bias needs the history store (the bias columns index its window)')
            if getattr(store, 'cvb', None) is None:
                raise ValueError(
                    'cv_bias: the feed store has no attached attention bias (nn/attn_bias.py attach_cv_bias)'
                )
            if store.cvb.n_rows != len(store.target) or store.cvb.max_len != hist.max_len:
                raise ValueError(
                    f'attention bias of {store.cvb.n_rows} rows / window {store.cvb.max_len} for a store of {len(store.target)} rows '
                    f'and a history window of {hist.max_len}'
                )
            self.cvb = store.cvb
        if teacher is not None and teacher.shape != (len(store.target),):
            raise ValueError(f'teacher has {teacher.shape} values for {len(store.target)} store rows')
        self.teacher = teacher
        self.emb = self._to_device(store, 'emb', release_host)
        self.user_emb = torch.from_numpy(store.user_emb).to(device)
        if hist is not None:
            self.h_emb = self._to_device(hist, 'emb', release_host)

    def with_teacher(self, teacher: np.ndarray) -> 'FeedBatcher':
        """A copy that also carries per-row teacher labels; the device tables are shared (no second copy, works after
        release_host)."""
        if teacher.shape != (len(self.s.target),):
            raise ValueError(f'teacher has {teacher.shape} values for {len(self.s.target)} store rows')
        b = copy.copy(self)
        b.teacher = teacher
        return b

    def _to_device(self, owner, name: str, release: bool) -> torch.Tensor:
        table = getattr(owner, name)
        if table is None:
            raise ValueError(f'{type(owner).__name__}.{name} was released by an earlier batcher; reload the store')
        t = torch.from_numpy(table).to(self.dev)
        if release:
            setattr(owner, name, None)
            gc.collect()
        return t

    def prepare(
        self, feeds: np.ndarray, pos_fill: float | None = None, pos_rng: np.random.Generator | None = None
    ) -> dict:
        """CPU part of a batch (numpy gathers; safe to run in a prefetch thread). On CUDA the arrays come back as pinned
        tensors so the host-to-device copies in materialize() are asynchronous.
        pos_fill: every candidate gets this relative position (inference convention). pos_rng: every feed gets a random
        permutation of the relative positions 0, 1/(m-1), ..., 1 - the random display order of val/test (B9), used when
        fine-tuning on val where the true display positions are unknown. Neither: the stored train positions."""
        if pos_fill is not None and pos_rng is not None:
            raise ValueError('pos_fill and pos_rng are mutually exclusive')
        s = self.s
        feeds = np.asarray(feeds, dtype=np.int64)
        starts = s.offsets[feeds]
        lengths = s.offsets[feeds + 1] - starts
        n = int(lengths.sum())
        li = np.arange(n) - np.repeat(np.cumsum(lengths) - lengths, lengths)
        rows = np.repeat(starts, lengths) + li
        bi = np.repeat(np.arange(len(feeds)), lengths)
        xs = s.x[rows].astype(np.float32)
        if s.x.dtype == np.uint8:
            xs *= np.float32(1.0 / UINT8_SCALE)
        if s.x_extra is not None:
            xs = np.concatenate([xs, s.x_extra[rows].astype(np.float32)], axis=1)
        if len(self.mask_idx):
            xs[:, self.mask_idx] = 0.0
        if pos_fill is not None:
            pos_values = np.full(n, pos_fill, np.float32)
        elif pos_rng is not None:
            pos_values = random_display_positions(lengths, pos_rng)
        else:
            pos_values = s.pos_rel[rows].astype(np.float32)
        arrays = {
            'bi': bi,
            'li': li,
            'x': xs,
            'pos_rel': pos_values,
            'cat': np.clip(s.cat[rows], 0, N_CATS - 1).astype(np.int64),
            'tok': s.item_tok[rows].astype(np.int64),
            'target': s.target[rows].astype(np.int64),
            'feeds': feeds,
            'm': s.m[feeds].astype(np.int64),
        }
        if self.teacher is not None:
            arrays['teacher'] = np.asarray(self.teacher[rows], dtype=np.float32)
        if self.fate is not None:
            arrays['fate'] = np.asarray(self.fate[rows], dtype=np.float32)
        if self.nxt is not None:
            arrays['nxt'] = np.asarray(self.nxt[feeds], dtype=np.float32)
        if self.sid is not None:
            tok = s.item_tok[rows].astype(np.int64)
            codes = self.sid.codes[np.maximum(tok, 0)].astype(np.int64) + 1
            codes[tok < 0] = 0
            arrays['sid_codes'] = codes
            arrays['sid_items'] = self.sid.items[rows].astype(np.int64)
        if self.h is not None:
            h = self.h
            arrays.update(
                {
                    'h_tok': h.tok[feeds].astype(np.int64),
                    'h_type': h.etype[feeds].astype(np.int64),
                    'h_source': h.source[feeds].astype(np.int64),
                    'h_cat': h.cat[feeds].astype(np.int64),
                }
            )
        if self.cvb is not None:
            k, col, val = self.cvb.gather(rows)
            arrays.update({'cvb_bi': bi[k], 'cvb_li': li[k], 'cvb_col': col, 'cvb_val': val})
        pin = self.dev.type == 'cuda'
        tensors = {k: (torch.from_numpy(v).pin_memory() if pin else torch.from_numpy(v)) for k, v in arrays.items()}
        return {'t': tensors, 'rows': rows, 'B': len(feeds), 'L': int(lengths.max())}

    def materialize(self, prep: dict) -> dict[str, torch.Tensor]:
        """Device part of a batch: copies (non-blocking on CUDA), embedding gathers and padding to [B, L]."""
        dev, nb = self.dev, self.dev.type == 'cuda'
        t = {k: v.to(dev, non_blocking=nb) for k, v in prep['t'].items()}
        B, L = prep['B'], prep['L']
        idx = (t['bi'], t['li'])

        def scatter(values: torch.Tensor, dtype, fill=0) -> torch.Tensor:
            out = torch.full((B, L, *values.shape[1:]), fill, dtype=dtype, device=dev)
            out[idx] = values.to(dtype)
            return out

        tok = t['tok']
        item_e = F.normalize(self.emb[tok.clamp(min=0)].float(), dim=-1) * (tok >= 0).unsqueeze(-1).float()
        valid = torch.zeros(B, L, dtype=torch.bool, device=dev)
        valid[idx] = True
        out = {
            'x': scatter(t['x'], torch.float32),
            'pos_rel': scatter(t['pos_rel'], torch.float32),
            'cat': scatter(t['cat'], torch.long),
            'item_e': scatter(item_e, torch.float32),
            'user_e': F.normalize(self.user_emb[t['feeds']].float(), dim=-1),
            'valid': valid,
            'target': scatter(t['target'], torch.long),
            'm': t['m'],
            'rows': prep['rows'],
            'idx': idx,
            'feeds': t['feeds'],
        }
        if 'teacher' in t:
            out['teacher'] = scatter(t['teacher'], torch.float32)
        if 'fate' in t:
            out['fate'] = scatter(t['fate'], torch.float32, fill=float('nan'))
        if 'nxt' in t:
            out['nxt'] = t['nxt'].float()
        if 'sid_codes' in t:
            out['sid'] = {'codes': scatter(t['sid_codes'], torch.long), 'items': scatter(t['sid_items'], torch.long)}
        if self.h is not None:
            h_tok = t['h_tok']
            out.update(
                {
                    'h_e': F.normalize(self.h_emb[h_tok.clamp(min=0)].float(), dim=-1)
                    * (h_tok >= 0).unsqueeze(-1).float(),
                    'h_type': t['h_type'],
                    'h_source': t['h_source'],
                    'h_cat': t['h_cat'],
                    'h_valid': h_tok >= 0,
                    'h_tok': h_tok,
                }
            )
        if 'cvb_val' in t:
            cvb = torch.zeros(B, L, self.h.max_len, self.cvb.n_channels, dtype=torch.float32, device=dev)
            cvb[t['cvb_bi'], t['cvb_li'], t['cvb_col']] = t['cvb_val']
            out['cvb'] = cvb
        return out

    def batch(
        self, feeds: np.ndarray, pos_fill: float | None = None, pos_rng: np.random.Generator | None = None
    ) -> dict[str, torch.Tensor]:
        """One padded batch on the device (prepare + materialize in the calling thread)."""
        return self.materialize(self.prepare(feeds, pos_fill, pos_rng))


def drop_history_events(b: dict[str, torch.Tensor], p: float, gen: torch.Generator) -> dict[str, torch.Tensor]:
    """Noisy-student noise (training only): every valid history event is dropped with probability p - masked out of the
    attention keys and its content zeroed - independently per event. A feed may lose its whole history (the model handles
    an empty history). Returns a new dict; the batch itself is not modified."""
    if p <= 0 or 'h_valid' not in b:
        return b
    keep = torch.rand(b['h_valid'].shape, generator=gen, device=gen.device) >= p
    out = dict(b)
    out['h_valid'] = b['h_valid'] & keep.to(b['h_valid'].device)
    out['h_e'] = b['h_e'] * out['h_valid'].unsqueeze(-1).to(b['h_e'].dtype)
    return out


class UnlabeledBatcher:
    """Batches of feeds from several stores (val / test feeds with teacher labels and no clicks, transductive distillation):
    an item of a batch list is (store index, feed indices); prepare / materialize / batch dispatch to that store's batcher,
    so Prefetcher works unchanged."""

    def __init__(self, batchers: list['FeedBatcher']):
        if any(b.teacher is None for b in batchers):
            raise ValueError('every unlabeled store needs teacher labels')
        self.batchers = batchers

    def prepare(self, item) -> tuple[int, dict]:
        k, feeds = item
        return k, self.batchers[k].prepare(feeds)

    def materialize(self, prep) -> dict[str, torch.Tensor]:
        k, p = prep
        return self.batchers[k].materialize(p)

    def batch(self, item) -> dict[str, torch.Tensor]:
        return self.materialize(self.prepare(item))


def unlabeled_batches(
    sizes: list[np.ndarray], n: int, batch_feeds: int, rng: np.random.Generator
) -> list[tuple[int, np.ndarray]]:
    """n batches of `batch_feeds` feeds; each batch comes from one store, chosen with probability proportional to its number of
    feeds (sizes[k] = the store's usable feed indices), feeds drawn without replacement inside the batch."""
    w = np.array([len(f) for f in sizes], dtype=np.float64)
    if n <= 0 or w.sum() == 0:
        return []
    ks = rng.choice(len(sizes), size=n, p=w / w.sum())
    return [(int(k), rng.choice(sizes[k], size=min(batch_feeds, len(sizes[k])), replace=False)) for k in ks]


class Prefetcher:
    """Iterates device batches while a background thread prepares the next `depth` batches on the CPU (numpy gathers
    release the GIL), so batch assembly overlaps the model step. depth 0 = plain sequential iteration. The order of
    batches and of any random draws is the same as sequential (one producer thread)."""

    def __init__(self, batcher: FeedBatcher, feed_batches: list[np.ndarray], depth: int = 2, **prepare_kwargs):
        self.b, self.batches, self.depth, self.kw = batcher, feed_batches, depth, prepare_kwargs

    def __iter__(self):
        if self.depth <= 0:
            for fb in self.batches:
                yield self.b.batch(fb, **self.kw)
            return
        import queue
        import threading

        q: queue.Queue = queue.Queue(maxsize=self.depth)
        stop = threading.Event()
        done = object()

        def produce():
            try:
                for fb in self.batches:
                    if stop.is_set():
                        return
                    q.put(self.b.prepare(fb, **self.kw))
                q.put(done)
            except BaseException as e:
                q.put(e)

        th = threading.Thread(target=produce, daemon=True)
        th.start()
        try:
            while True:
                item = q.get()
                if item is done:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield self.b.materialize(item)
        finally:
            stop.set()
            while th.is_alive():
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                th.join(timeout=0.05)


def resolve_amp(setting, device: torch.device) -> bool:
    """bf16 autocast switch: 'auto' = on for CUDA with bf16 support (Ampere+), off elsewhere; True/'on' / False/'off' force it."""
    if isinstance(setting, bool):
        return setting
    setting = str(setting).lower()
    if setting in ('on', 'true', '1'):
        return True
    if setting in ('off', 'false', '0'):
        return False
    if setting != 'auto':
        raise ValueError(f'amp must be auto/on/off, got {setting!r}')
    return device.type == 'cuda' and torch.cuda.is_bf16_supported()


@torch.no_grad()
def score_store(
    model: FeedRanker,
    batcher: FeedBatcher,
    feeds: np.ndarray | None = None,
    fills: list[float] | None = (0.0,),
    batch_feeds: int = 32,
    amp: bool = False,
    prefetch: int = 0,
    output: str = 'score',
    sort_by_length: bool = False,
) -> np.ndarray:
    """Scores for every row of the store's chosen feeds, averaged over the pos_rel fills; rows not chosen stay NaN.
    Each batch is assembled once; only the position input changes between fills (pads keep position 0). A model without
    the position input (pos_mode tower / none) gives the same score for every fill, so it is scored once.
    sort_by_length: batches of feeds of similar length (the result is the same up to float rounding: every feed is scored on its own,
    padding is masked); with every train candidate stored (feeds of 1..300 rows) unsorted batches are ~3.7x padding.
    fills=None: one pass at the stored positions (train: the production display; the teacher scores of nn/distill.py).
    output: "score" (the ranking score), "aux" (the production-order head of an aux_head model) or "click" (the click logit of the
    training loss at the stored positions: score + the position tower's exposure term for a tower model, the score at the stored
    position for a position-input model; needs fills=None)."""
    if output not in ('score', 'aux', 'click', 'kdh'):
        raise ValueError(f'output must be score, aux, click or kdh, got {output!r}')
    if output == 'aux' and model.aux_out is None:
        raise ValueError('output aux: the model has no production-order head')
    if output == 'kdh' and model.kd_out is None:
        raise ValueError('output kdh: the model has no KD head (stage Z kd_head)')
    if output == 'click' and fills is not None:
        raise ValueError('output click is the logit at the stored display positions: pass fills=None')
    model.eval()
    s = batcher.s
    out = np.full(len(s.target), np.nan, np.float32)
    feeds = np.arange(s.n_feeds) if feeds is None else np.asarray(feeds)
    stored = fills is None
    if not stored and len(fills) == 0:
        raise ValueError('fills must be None (stored positions) or non-empty')
    fills = [None] if stored else (list(fills) if model.pos_input else list(fills)[:1])
    if sort_by_length:
        feeds = feeds[np.argsort(np.diff(s.offsets)[feeds], kind='stable')]
    batches = [feeds[b : b + batch_feeds] for b in range(0, len(feeds), batch_feeds)]
    kw = {} if stored else {'pos_fill': float(fills[0])}
    for t in Prefetcher(batcher, batches, depth=prefetch, **kw):
        acc = None
        for v in fills:
            if v is not None:
                t['pos_rel'] = torch.where(
                    t['valid'], torch.full_like(t['pos_rel'], float(v)), torch.zeros_like(t['pos_rel'])
                )
            with torch.autocast(device_type=batcher.dev.type, dtype=torch.bfloat16, enabled=amp):
                if output == 'score':
                    sc = model.score(t)
                elif output in ('aux', 'kdh'):
                    sc = model.outputs(t)[output]
                else:
                    sc = model.click_logits(model.score(t), t).float()
            sc = sc.float()[t['idx']]
            acc = sc if acc is None else acc + sc
        out[t['rows']] = (acc / len(fills)).cpu().numpy()
    return out


@torch.no_grad()
def score_fate(
    model: FeedRanker,
    batcher: FeedBatcher,
    feeds: np.ndarray | None = None,
    batch_feeds: int = 32,
    amp: bool = False,
    prefetch: int = 0,
) -> np.ndarray:
    """[N, K] item-fate outputs of the store's chosen feeds (logits of the binary channels, standardised values of the regression ones);
    rows not chosen stay NaN. The head needs pos_mode tower / none, so the stored positions are irrelevant (pos_rel is not an input)."""
    if model.fate_out is None:
        raise ValueError('score_fate: the model has no item-fate head')
    if model.pos_input:
        raise ValueError('score_fate: a position-input model would read the stored display positions')
    model.eval()
    s = batcher.s
    out = np.full((len(s.target), model.fate_out.out_features), np.nan, np.float32)
    feeds = np.arange(s.n_feeds) if feeds is None else np.asarray(feeds)
    batches = [feeds[b : b + batch_feeds] for b in range(0, len(feeds), batch_feeds)]
    for t in Prefetcher(batcher, batches, depth=prefetch, pos_fill=0.0):
        with torch.autocast(device_type=batcher.dev.type, dtype=torch.bfloat16, enabled=amp):
            f = model.outputs(t)['fate']
        out[t['rows']] = f.float()[t['idx']].cpu().numpy()
    return out


def length_bucketed_batches(
    order: np.ndarray, lengths: np.ndarray, batch_feeds: int, rng: np.random.Generator, pool_batches: int = 50
) -> list[np.ndarray]:
    """Batches of feeds of similar length from a shuffled feed order ("sortish" sampling): the order is cut into pools of
    pool_batches * batch_feeds feeds, each pool is sorted by length and cut into batches, and the batches are shuffled. Every feed is
    used once and the number of batches equals that of plain batching (only the last pool is partial). With every train candidate
    stored (1..300 rows per feed, mean 78) a random batch of 256 feeds is padded to ~289 rows - 3.7x the real rows; sorted pools
    bring the padding to a few per cent."""
    pool = pool_batches * batch_feeds
    batches = []
    for a in range(0, len(order), pool):
        chunk = order[a : a + pool]
        chunk = chunk[np.argsort(lengths[chunk], kind='stable')]
        batches += [chunk[b : b + batch_feeds] for b in range(0, len(chunk), batch_feeds)]
    return [batches[i] for i in rng.permutation(len(batches))]


def ndcg_of(store: FeedStore, feeds: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    rows = np.concatenate([np.arange(store.offsets[g], store.offsets[g + 1]) for g in feeds])
    feed_of_row = np.repeat(store.feed_id[feeds], np.diff(store.offsets)[feeds])
    _, per = per_feed_ndcg_fast(feed_of_row, store.target[rows], scores[rows])
    return float(per.mean()), float(per.std() / np.sqrt(len(per)))


def warmup_phase(
    model: nn.Module,
    tb: 'FeedBatcher',
    train_idx: np.ndarray,
    pool: list[tuple],
    ph: dict,
    oh: dict,
    opt: torch.optim.Optimizer,
    batch_feeds: int,
    dev: torch.device,
    amp: bool,
    prefetch: int,
    seed: int,
    log_every: int,
) -> dict:
    """Stage PW (nn/recent_ssl.py PW_DEFAULTS): ph["pw_steps"] steps of the recent-event objective ALONE - on a train batch every step and,
    every ph["pw_extra_every"] steps, also on a batch of label-free feeds drawn from `pool` = [(batcher, allowed feed indices, name)]
    (the store in proportion to its allowed feeds, then the feeds); `opt` is the phase's own optimizer (one-cycle schedule over the
    phase). No click, teacher or position label is read (recent_objective uses histories, candidates' content and categories).
    Randomness: own numpy / torch generators (batches, targets, negatives); the GLOBAL torch generators (dropout) are put back as they
    were, so the ranking run that follows draws exactly what the run without the phase draws - only its starting weights differ.
    Returns {"steps", "seconds", "log", "extra_batches"}."""
    steps = int(ph['pw_steps'])
    cpu_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(dev) if dev.type == 'cuda' else None
    gen = torch.Generator(device=dev).manual_seed(seed + PW_SEED)
    rng = np.random.default_rng(seed + PW_SEED + 1)
    pct = min(0.5, max(0.05, 2.0 / max(steps, 1)))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=opt.param_groups[0]['lr'], total_steps=max(steps, 4), pct_start=pct
    )
    batches: list[np.ndarray] = []
    while len(batches) < steps:
        order = train_idx[rng.permutation(len(train_idx))]
        batches += [order[b : b + batch_feeds] for b in range(0, len(order), batch_feeds)]
    del batches[steps:]
    pool_p = np.array([len(f) for _, f, _ in pool], dtype=np.float64)
    pool_p = pool_p / pool_p.sum() if len(pool) else pool_p
    used = [0] * len(pool)
    log, win, xwin, t0 = [], [], [], time.time()

    def mean_of(w):
        ls, ns = torch.stack([v for v, _ in w]).float(), torch.stack([n_ for _, n_ in w]).float()
        return round(float((ls * ns).sum() / ns.sum().clamp(min=1)), 4), round(float(ns.mean()), 1)

    model.train()
    for k, t in enumerate(Prefetcher(tb, batches, depth=prefetch)):
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
            loss, n = recent_objective(model, t, oh, gen)
        win.append((loss.detach(), n.detach()))
        if pool and ph['pw_extra_every'] and k % ph['pw_extra_every'] == 0:
            j = 0 if len(pool) == 1 else int(rng.choice(len(pool), p=pool_p))
            xb, xf, _ = pool[j]
            used[j] += 1
            tx = xb.batch(np.sort(rng.choice(xf, size=min(batch_feeds, len(xf)), replace=False)), pos_fill=0.0)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                x_loss, x_n = recent_objective(model, tx, oh, gen)
            loss = loss + x_loss
            xwin.append((x_loss.detach(), x_n.detach()))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (k + 1) % log_every == 0 or k + 1 == steps:
            rec = {'step': k + 1, 'seconds': round(time.time() - t0)}
            txt = ''
            for name, w in (('rc_loss', win), ('rc_extra_loss', xwin)):
                if w:
                    rec[name], rec[name + '_targets'] = mean_of(w)
                    txt += f' {name.replace("_loss", "")} {rec[name]:.4f} ({rec[name + "_targets"]:.0f})'
            log.append(rec)
            print(f'  warm-up step {k + 1}/{steps}{txt} {rec["seconds"]}s', flush=True)
            win, xwin = [], []
    opt.zero_grad(set_to_none=True)
    torch.random.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, dev)
    return {
        'steps': steps,
        'seconds': round(time.time() - t0),
        'log': log,
        'extra_batches': {name: int(u) for (_, _, name), u in zip(pool, used)},
    }


def train_ranker(
    train: FeedStore,
    val: FeedStore,
    es_feeds: np.ndarray,
    report: dict[str, np.ndarray],
    fills: list[float],
    d: int = 128,
    hidden: tuple[int, ...] = (512, 256),
    dropout: float = 0.1,
    epochs: int = 2,
    batch_feeds: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    eval_every: int = 1000,
    device: str = 'auto',
    seed: int = 0,
    max_steps: int | None = None,
    hist_train: HistoryStore | None = None,
    hist_val: HistoryStore | None = None,
    n_layers: int = 2,
    n_heads: int = 4,
    init_encoder: Path | None = None,
    masked_columns: list[str] | None = None,
    release_host: bool = False,
    amp: bool = False,
    prefetch: int = 0,
    score_batch_feeds: int = 32,
    num_emb: dict | None = None,
    position: dict | None = None,
    averaging: dict | None = None,
    distill: dict | None = None,
    teacher_logp: np.ndarray | None = None,
    mhm: dict | None = None,
    cat_weight: float = 0.0,
    unlabeled: list[dict] | None = None,
    u_weight: float = 0.5,
    u_batch_feeds: int = 64,
    hist_drop: float = 0.0,
    tricks: dict | None = None,
    val_clicks: dict | None = None,
    length_buckets: bool = False,
    train_feeds: np.ndarray | None = None,
    cv_bias: int = 0,
    feed_weight: np.ndarray | None = None,
    fate: dict | None = None,
    nxt: dict | None = None,
    sid: dict | None = None,
    rc: dict | None = None,
    z: dict | None = None,
    rc_extra: list[dict] | None = None,
    pw: dict | None = None,
    pw_extra: list[dict] | None = None,
    lm: dict | None = None,
    sampled_support: np.ndarray | None = None,
    full_click_denominator: bool = False,
) -> tuple[FeedRanker, dict]:
    """Train on `train`, early-stop on val feeds `es_feeds` (NDCG, marginalised), return the best model and a report
    with NDCG for every feed set in `report` (name -> val feed indices). With history stores the stage-B model is used.
    num_emb: numeric-input settings {num_emb, num_bins, num_dim, num_sigma} (nn/numeric.py); None = linear.
    position: {pos_mode, pos_dropout, aux_weight, aux_depth} (nn/production.py); None = position input, no aux loss.
    aux_weight > 0 adds the production-order head and loss; the report then also has the head's NDCG (aux_<set>) and
    val scores (aux_val_scores). Early stopping and the main scores use the ranking score only.
    averaging: {ema_decays, swa_starts, final} (nn/averaging.py); None = the best val-A-es checkpoint, as before. With averages
    (or final != best) the returned model is the `final` weight set and result["variants"] holds every other candidate
    (best, last, each average): its state, val scores, val-A-es and the report sets, all from the same trajectory. Their
    val-A-es is also logged at every evaluation (avg_es); selection never uses it.
    distill: {teacher, kd_weight, kd_temp, kd_target, kd_transform, kd_margin} (nn/distill.py) with teacher_logp = the teacher's per-row
    log-probabilities on `train` (store row order): loss = (1 - w) * listwise + w * KL(teacher labels || student) on the click logits
    (kd_target click) or on the position-free score (kd_target relevance, tower / none students); teacher labels = softmax at T
    (kd_transform softmax, KL scaled by T^2) or SDR's affine labels with margin c (kd_transform affine); the KL loss is logged
    (kd_loss). None or weight 0 = the click loss alone, as before.
    mhm: {mhm_weight, mhm_rate} (nn/mhm.py, history models only): + w * InfoNCE of masked history events, logged as mhm_loss;
    None or weight 0 = as before.
    cat_weight > 0: + w * within_category_loss on the click logits (each positive against its own category's candidates), logged
    as cat_loss; 0 = as before.
    unlabeled (transductive distillation, noisy student): [{"store", "hist", "teacher", "feeds"}] - feeds without clicks (val / test)
    with the teacher's per-row log-probabilities; every step adds one batch of `u_batch_feeds` of them and + u_weight * the KD loss
    on the student's position-free score (needs a relevance teacher), logged as u_loss. A store that IS `val` reuses the val batcher.
    hist_drop > 0: every history event of the training batches (labelled and unlabeled) is dropped with this probability (student
    noise; scoring and early stopping see the full history). None / 0 = as before.
    tricks: training-signal variants of nn/tricks.py (clean lists, hard-negative weight, separate positives, lambda pairs, recency and
    focal feed weights, history truncation, R-Drop); None / all off = the plain listwise click loss, as before.
    val_clicks: {"feeds", "weight", "batch_feeds"} - labelled val feeds trained on alongside train (their clicks are unbiased and closest
    to test in time): every step + weight * listwise loss of a random batch of them on the position-free score (val has no display
    positions). The caller keeps the evaluated feeds out of `feeds` (cross-fitting by halves); None = as before.
    length_buckets: train batches of feeds of similar length (length_bucketed_batches) - for a store with every candidate, where random
    batches are mostly padding; False = random batches, as before.
    feed_weight (I403): per train feed (store order) weight of its click loss (normalised in the batch like the tricks' weights); None = off.
    train_feeds: increasing feed indices of `train` - the run sees only these feeds (stage R, : train cut at an earlier day,
    so that val lies as far from the train end as Private does); every epoch is one pass over them, the recency weight counts days from
    their last day. The store is not copied (batches index it). None = every feed, as before (the same batch order).
    cv_bias C > 0 (stage V, nn/attn_bias.py): the history model gets the co-visitation attention bias with C channels; every store it
    sees (train, val, unlabeled) must carry an attached CvBias with C channels and the history window; 0 = as before.
    fate: {fate_weight, huber_beta[, weights]} (stage Y, nn/fate.py): with fate_weight > 0 the train store must carry item-fate targets
    (extras/item_fate.py attach_fate); the model gets K item-fate outputs on the shared last hidden layer and the loss + w * fate_loss
    on the train batches (logged as fate_loss and per channel); the report then has the head's val outputs (fate_val_scores [N, K]).
    Needs pos_mode tower / none (the head must not read the display position). None / weight 0 = as before.
    nxt: {nxt_weight, nxt_tau} (stage Q, nn/next_item.py): with nxt_weight > 0 the train store must carry next-novel-item targets
    (extras/next_item.py attach_next) and the model must be the history model; loss + w * in-batch InfoNCE of the head on the pooled
    history states (logged as nxt_loss). Not combined with masked history modelling. None / weight 0 = as before.
    rc: {rc_weight, ...} (stage W, nn/recent_ssl.py; history model only): + w * the within-category recent-event objective on a separate
    pass over every train batch and, with rc_extra_every R > 0, + w * the same on a random batch of val feeds every R steps (histories
    and candidates only - no val label is read), logged as rc_loss / rc_val_loss; rc_off_frac f > 0: both are off for the last share f
    of the steps (two-phase schedule). None / weight 0 = as before.
    rc_extra (stage NT): the label-free stores of those extra batches, [{"store": FeedStore, "hist": HistoryStore, "name": str}] - e.g.
    val and test; an extra batch first draws its store with probability proportional to the store's feeds, then the feeds. `val`
    itself may be one of them (its batcher is shared). None = val only, exactly stage W (no extra random draw). No label of these
    stores is read (recent_objective uses histories, candidates' content and categories only). A spec may carry "feeds" - the allowed
    feed indices of its store (e.g. named people only); the store's weight in the draw is then the number of allowed feeds.
    sid: {levels, k, dim, items, prefix_bits} (stage S, nn/semantic_id.py): with levels > 0 or items the candidates get a learned identity
    from their semantic-ID codes / the frequent-item vocabulary, added to the item vector (zero at init); every store the model sees
    (train, val, unlabeled) must carry attached SidCodes (extras/semantic_id.py attach_sid) with the same codebooks. None = as before.
    z: stage Z (nn/package.py; ) recipe changes - kd_head (the teacher term on its own output; the report then has
    kdh_val_scores), hd2 (hd_sample / hd_item / hd_keep_last: history dropout), opt muon, fc_rate / fc_emb (feature
    corruption of the training view), cl_weight (+ w * contrast between two corrupted views), z_off_frac (fc / cl off for the last share
    of the steps), div_weight (+ w * cosine to the teacher's order), sam_rho / sam_every (periodic sharpness-aware step), rn (RankNet click
    loss). None / all off = as before (bitwise: the extra generator is drawn from only by the options that use it).
    pw: {pw_steps, pw_extra_every, pw_lr, pw_frac} (stage PW, nn/recent_ssl.py; history model only): pw_steps > 0 runs a WARM-UP PHASE
    before the ranking run (warmup_phase): the stage-W objective alone on train batches and, every pw_extra_every steps, on label-free
    batches of `pw_extra` = [{"store", "hist", "name"[, "feeds"]}] ("feeds": the allowed feed indices of the store, e.g. without the
    anonymous feeds; None = all) - default val. The objective's own settings are those of `rc` (rc_kmax, rc_min_len, ...; rc_weight may
    be 0) with rc_frac = pw_frac. The ranking run then starts from the phase's weights with a new optimizer, schedule and weight
    averages, and draws the same random numbers as the run without the phase. result["pw"] holds the phase's log. None / 0 = as before."""
    zh = z_hparams(z)
    use_fc = zh['fc_rate'] > 0 or zh['fc_emb'] > 0
    use_cl = zh['cl_weight'] > 0
    sp = sid_hparams(sid)
    use_sid = sid_on(sp)
    sid_spec = None
    if use_sid:
        for name, st in [('train', train), ('val', val)] + [
            (f'unlabeled {i}', u['store']) for i, u in enumerate(unlabeled or [])
        ]:
            sc = getattr(st, 'sid', None)
            if sc is None:
                raise ValueError(
                    f'sid: the {name} store has no attached semantic-ID codes (extras/semantic_id.py attach_sid)'
                )
            if sp['levels'] not in (0, sc.levels) or sc.k != sp['k'] or sc.vocab != train.sid.vocab:
                raise ValueError(
                    f"sid: the {name} store's codes ({sc.levels} levels, k {sc.k}, vocabulary {sc.vocab}) do not fit the model "
                    f'({sp["levels"]} levels, k {sp["k"]}, vocabulary {train.sid.vocab})'
                )
        sid_spec = {
            'levels': sp['levels'],
            'k': sp['k'],
            'dim': sp['dim'],
            'vocab': train.sid.vocab if sp['items'] else 0,
            'prefix_bits': sp['prefix_bits'],
        }
    nh = nxt_hparams(nxt)
    rh = rc_hparams(rc)
    use_rc = rh['rc_weight'] > 0
    if use_rc and hist_train is None:
        raise ValueError('rc_weight > 0 needs the history model')
    if rc_extra is not None:
        if not use_rc or not rh['rc_extra_every']:
            raise ValueError(
                "rc_extra needs rc_weight > 0 and rc_extra_every > 0 (the stores feed the objective's extra batches)"
            )
        if not rc_extra:
            raise ValueError('rc_extra is empty: pass None for the stage-W default (val)')
        for spec in rc_extra:
            st, hs = spec['store'], spec.get('hist')
            if hs is None:
                raise ValueError(f'rc_extra store {spec.get("name", "?")}: the objective needs its history store')
            if list(st.columns) != list(train.columns):
                raise ValueError(f"rc_extra store {spec.get('name', '?')}: its columns differ from the train store's")
            if st.n_feeds < 1:
                raise ValueError(f'rc_extra store {spec.get("name", "?")} has no feeds')
            fs = spec.get('feeds')
            if fs is not None and (not len(fs) or int(np.min(fs)) < 0 or int(np.max(fs)) >= st.n_feeds):
                raise ValueError(
                    f'rc_extra store {spec.get("name", "?")}: allowed feeds empty or outside 0..{st.n_feeds - 1}'
                )
    ph = pw_hparams(pw)
    use_pw = ph['pw_steps'] > 0
    if use_pw and hist_train is None:
        raise ValueError('pw_steps > 0 needs the history model')
    if pw_extra is not None:
        if not use_pw or not ph['pw_extra_every']:
            raise ValueError(
                "pw_extra needs pw_steps > 0 and pw_extra_every > 0 (the stores feed the phase's extra batches)"
            )
        if not pw_extra:
            raise ValueError('pw_extra is empty: pass None for the default (val)')
        for spec in pw_extra:
            st, hs = spec['store'], spec.get('hist')
            if hs is None:
                raise ValueError(f'pw_extra store {spec.get("name", "?")}: the objective needs its history store')
            if list(st.columns) != list(train.columns):
                raise ValueError(f"pw_extra store {spec.get('name', '?')}: its columns differ from the train store's")
            fs = spec.get('feeds')
            if st.n_feeds < 1 or (
                fs is not None and (not len(fs) or int(np.min(fs)) < 0 or int(np.max(fs)) >= st.n_feeds)
            ):
                raise ValueError(
                    f'pw_extra store {spec.get("name", "?")}: no feeds, or allowed feeds outside 0..{st.n_feeds - 1}'
                )
    use_nxt = nh['nxt_weight'] > 0
    if use_nxt and getattr(train, 'next', None) is None:
        raise ValueError(
            'nxt_weight > 0 needs next-item targets attached to the train store (extras/next_item.py attach_next)'
        )
    if use_nxt and hist_train is None:
        raise ValueError('nxt_weight > 0 needs the history model (the head reads the history states)')
    fa = fate_hparams(fate)
    use_fate = fa['fate_weight'] > 0
    ft = getattr(train, 'fate', None) if use_fate else None
    if use_fate and ft is None:
        raise ValueError(
            'fate_weight > 0 needs item-fate targets attached to the train store (extras/item_fate.py attach_fate)'
        )
    if use_fate and fa.get('weights') is not None and len(fa['weights']) != len(ft.channels):
        raise ValueError(f'{len(fa["weights"])} fate channel weights for {len(ft.channels)} channels')
    if cv_bias:
        if hist_train is None:
            raise ValueError('cv_bias needs the history model (hist_train / hist_val)')
        for name, st in [('train', train), ('val', val)] + [
            (f'unlabeled {i}', u['store']) for i, u in enumerate(unlabeled or [])
        ]:
            if getattr(st, 'cvb', None) is None or st.cvb.n_channels != cv_bias:
                raise ValueError(
                    f'cv_bias {cv_bias}: the {name} store has no attached attention bias with {cv_bias} channels'
                )
    if train_feeds is not None:
        train_feeds = np.asarray(train_feeds, dtype=np.int64)
        if (
            not len(train_feeds)
            or train_feeds[0] < 0
            or train_feeds[-1] >= train.n_feeds
            or bool(np.any(np.diff(train_feeds) <= 0))
        ):
            raise ValueError(f'train_feeds must be non-empty, increasing and within 0..{train.n_feeds - 1}')
    n_train = train.n_feeds if train_feeds is None else len(train_feeds)
    tr = tricks_hparams(tricks)
    use_tricks = tricks_on(tr) or feed_weight is not None
    if feed_weight is not None:
        feed_weight = np.asarray(feed_weight, dtype=np.float32)
        if feed_weight.shape != (train.n_feeds,) or not np.isfinite(feed_weight).all() or (feed_weight < 0).any():
            raise ValueError(f'feed_weight needs {train.n_feeds} finite non-negative values, got {feed_weight.shape}')
    if cat_weight < 0:
        raise ValueError(f'cat_weight must be >= 0, got {cat_weight}')
    if not 0.0 <= hist_drop < 1.0:
        raise ValueError(f'hist_drop must be in [0, 1), got {hist_drop}')
    if unlabeled and (u_weight <= 0 or u_batch_feeds < 1):
        raise ValueError(f'unlabeled feeds need u_weight > 0 and u_batch_feeds >= 1, got {u_weight}, {u_batch_feeds}')
    dev = pick_device(device)
    if dev.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ne = num_emb_hparams(num_emb or {})
    if num_emb and set(num_emb) - set(NUM_EMB_DEFAULTS):
        raise ValueError(f'unknown num_emb keys: {sorted(set(num_emb) - set(NUM_EMB_DEFAULTS))}')
    if position and set(position) - set(POS_DEFAULTS):
        raise ValueError(f'unknown position keys: {sorted(set(position) - set(POS_DEFAULTS))}')
    po = pos_hparams(position or {})
    if not 0.0 <= po['pos_dropout'] < 1.0 or po['aux_weight'] < 0 or po['aux_depth'] < 1:
        raise ValueError(f'need 0 <= pos_dropout < 1, aux_weight >= 0, aux_depth >= 1, got {po}')
    if po['pos_dropout'] > 0 and po['pos_mode'] != 'tower':
        raise ValueError('pos_dropout applies to the position tower: use pos_mode tower')
    if (zh['kd_head'] or zh['div_weight'] > 0 or zh['kd_off_frac'] > 0) and not (
        distill and distill.get('kd_weight', 0) > 0
    ):
        raise ValueError('stage Z kd_head / div_weight / kd_off_frac need a teacher (kd_weight > 0)')
    if zh['kd_head'] and po['pos_mode'] == 'input':
        raise ValueError(
            'stage Z kd_head reads the shared hidden layer: with the display position as an input it would read the '
            'production order - use pos_mode tower or none'
        )
    if zh['rn'] and feed_weight is not None:
        raise ValueError('feed_weight weighs the listwise click loss: not combined with the RankNet loss (z rn)')
    if zh['rn'] and tricks:
        raise ValueError('stage Z rn (RankNet click loss) is not combined with the tricks click loss')
    if use_fate and po['pos_mode'] == 'input':
        raise ValueError(
            'the item-fate head reads the shared hidden layer: with the display position as an input it would read the '
            'production order - use pos_mode tower or none'
        )
    kd = kd_hparams(distill)
    use_kd = kd['kd_weight'] > 0
    if tr['teacher_focal'] > 0 and not use_kd:
        raise ValueError(
            "teacher_focal weighs feeds by the KD teacher's mass on the clicks: it needs a teacher with kd_weight > 0"
        )
    if use_kd and teacher_logp is None:
        raise ValueError("kd_weight > 0 needs teacher_logp (the teacher's log-probabilities on the train rows)")
    if use_kd and kd['kd_target'] == 'relevance' and po['pos_mode'] == 'input':
        raise ValueError(
            'kd_target relevance distils the position-free score: the student needs pos_mode tower or none'
        )
    if unlabeled and not (use_kd and kd['kd_target'] == 'relevance'):
        raise ValueError(
            'unlabeled feeds are distilled on the position-free score: they need a relevance teacher (kd_weight > 0)'
        )
    mh = mhm_hparams(mhm)
    use_mhm = mh['mhm_weight'] > 0
    if use_mhm and hist_train is None:
        raise ValueError('masked history modelling needs the history stores (stage B)')
    if (use_rc or use_pw) and (use_mhm or use_nxt):
        raise ValueError('the recent-event objective is not combined with mhm / nxt')
    if use_mhm and use_nxt:
        raise ValueError('the next-item head is not combined with masked history modelling (separate passes)')
    arch = {
        **ne,
        'pos_mode': po['pos_mode'],
        'aux_head': po['aux_weight'] > 0,
        'columns': train.columns,
        'fate_k': len(ft.channels) if use_fate else 0,
        'sid': sid_spec,
        'kd_head': zh['kd_head'],
        'cl_dim': zh['cl_dim'] if use_cl else 0,
    }
    if hist_train is not None:
        model = HistoryFeedRanker(
            train.n_num,
            d=d,
            hidden=hidden,
            dropout=dropout,
            n_layers=n_layers,
            n_heads=n_heads,
            max_hist=hist_train.max_len,
            **arch,
            mhm=use_mhm,
            cv_bias=cv_bias,
            nxt=use_nxt,
            rc=use_rc or use_pw,
            lm=lm,
        )
        if init_encoder is not None:
            model.load_pretrained_encoder(init_encoder)
    else:
        if lm:
            raise ValueError('the learned metrics (lm) need the history model (history stores)')
        model = FeedRanker(train.n_num, d=d, hidden=hidden, dropout=dropout, **arch)
    if po.get('pos_end'):
        if po['pos_mode'] != 'tower':
            raise ValueError('pos_end is an input of the position tower: use pos_mode tower')
        model.pos_tower = PositionTower(pos_end=True)
    model = model.to(dev)

    if sampled_support is not None:
        if sampled_support.dtype != np.bool_ or sampled_support.shape != train.target.shape:
            raise ValueError('sampled_support must be a boolean mask aligned to train candidates')
        if not np.array_equal(np.diff(train.offsets), train.m) or np.any(train.target[~sampled_support] > 0):
            raise ValueError('paired denominators need complete feeds and all clicks in the control')
        if use_tricks or z or not use_kd:
            raise ValueError('paired denominators require the plain listwise distillation recipe')
    elif full_click_denominator:
        raise ValueError('a full-denominator comparison needs the matched control mask')
    tb = FeedBatcher(
        train,
        dev,
        hist_train,
        masked_columns,
        release_host,
        teacher=teacher_logp if use_kd else None,
        cv_bias=bool(cv_bias),
        fate=use_fate,
        nxt=use_nxt,
        sid=use_sid,
    )
    vb = FeedBatcher(val, dev, hist_val, masked_columns, release_host, cv_bias=bool(cv_bias), sid=use_sid)

    rc_pool = [(vb, val.n_feeds, 'val')]
    if rc_extra is not None:
        rc_pool = [
            (
                vb
                if spec['store'] is val
                else FeedBatcher(
                    spec['store'], dev, spec['hist'], masked_columns, False, cv_bias=bool(cv_bias), sid=use_sid
                ),
                spec['store'].n_feeds if spec.get('feeds') is None else np.asarray(spec['feeds'], dtype=np.int64),
                spec.get('name', 'val' if spec['store'] is val else f'store{i}'),
            )
            for i, spec in enumerate(rc_extra)
        ]
    rc_pool_p = np.array([n if np.isscalar(n) else len(n) for _, n, _ in rc_pool], dtype=np.float64)
    rc_pool_p /= rc_pool_p.sum()
    rc_pool_used = [0] * len(rc_pool)
    ub, u_sizes = None, []
    if unlabeled:
        ubs = []
        for spec in unlabeled:
            if spec['store'] is val:
                ubs.append(vb.with_teacher(spec['teacher']))
            else:
                ubs.append(
                    FeedBatcher(
                        spec['store'],
                        dev,
                        spec.get('hist'),
                        masked_columns,
                        False,
                        teacher=spec['teacher'],
                        cv_bias=bool(cv_bias),
                        sid=use_sid,
                    )
                )
            u_sizes.append(np.asarray(spec['feeds'], dtype=np.int64))
        ub = UnlabeledBatcher(ubs)
    noise_gen = torch.Generator(device=dev).manual_seed(seed + 7919)
    rc_gen = torch.Generator(device=dev).manual_seed(seed + 32452843)
    rc_rng = np.random.default_rng(seed + 49979687)
    trick_gen = torch.Generator(device=dev).manual_seed(seed + 15485863)
    feed_day = torch.from_numpy(train.day.astype(np.float32)).to(dev) if tr['recency_tau'] > 0 else None
    feed_w_all = torch.from_numpy(feed_weight).to(dev) if feed_weight is not None else None
    last_day = (
        float((train.day if train_feeds is None else train.day[train_feeds]).max()) if tr['recency_tau'] > 0 else 0.0
    )
    hard_col = None
    if tr['hard_neg_weight'] != 0:
        if tr['hard_neg_col'] not in train.columns:
            raise ValueError(f'hard_neg_col {tr["hard_neg_col"]!r} is not a feature column of the train store')
        hard_col = train.columns.index(tr['hard_neg_col'])
    u_rng = np.random.default_rng(seed + 104729)
    vc_rng = np.random.default_rng(seed + 1299709)
    if val_clicks is not None and (
        val_clicks['weight'] <= 0 or val_clicks['batch_feeds'] < 1 or not len(val_clicks['feeds'])
    ):
        raise ValueError(f'val_clicks needs weight > 0, batch_feeds >= 1 and feeds, got {val_clicks}')
    pw_res = None
    if use_pw:
        by_store = {id(val): vb}
        for (xb_, _, _), spec in zip(rc_pool, rc_extra or []):
            by_store[id(spec['store'])] = xb_
        pw_pool = []
        if ph['pw_extra_every']:
            for i, spec in enumerate(
                pw_extra if pw_extra is not None else [{'name': 'val', 'store': val, 'hist': hist_val}]
            ):
                xb_ = by_store.get(id(spec['store']))
                if xb_ is None:
                    xb_ = FeedBatcher(
                        spec['store'], dev, spec['hist'], masked_columns, False, cv_bias=bool(cv_bias), sid=use_sid
                    )
                fs = spec.get('feeds')
                pw_pool.append(
                    (
                        xb_,
                        np.arange(spec['store'].n_feeds) if fs is None else np.asarray(fs, dtype=np.int64),
                        spec.get('name', f'store{i}'),
                    )
                )
        pw_res = warmup_phase(
            model,
            tb,
            np.arange(train.n_feeds) if train_feeds is None else train_feeds,
            pw_pool,
            ph,
            rc_hparams({**(rc or {}), 'rc_frac': ph['pw_frac']}),
            build_optimizer(model, zh, ph['pw_lr'] or lr, weight_decay),
            batch_feeds,
            dev,
            amp,
            prefetch,
            seed,
            eval_every,
        )
    opt = build_optimizer(model, zh, lr, weight_decay)
    z_gen = torch.Generator(device=dev).manual_seed(seed + Z_SEED)
    z_params = list(model.parameters())
    cl_window: list[float] = []
    div_window: list[float] = []
    steps_per_epoch = -(-n_train // batch_feeds)
    total = steps_per_epoch * epochs if max_steps is None else min(max_steps, steps_per_epoch * epochs)

    pct = min(0.5, max(0.05, 2.0 / max(total, 1)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(total, 4), pct_start=pct)
    best, best_state, best_step, step, t0, window, log = -1.0, None, 0, 0, time.time(), [], []
    aux_window: list[float] = []
    kd_window: list[float] = []
    mhm_window: list[float] = []
    cat_window: list[float] = []
    u_window: list[float] = []
    fate_window: list[torch.Tensor] = []
    fate_ch_window: list[tuple] = []
    nxt_window: list[tuple] = []
    rc_window: list[tuple] = []
    rcv_window: list[tuple] = []
    drop_window: list[dict] = []
    av = avg_hparams(averaging)
    avgs = build_averages(model, total, av['ema_decays'], av['swa_starts'])
    track = bool(avgs) or av['final'] != 'best'

    def evaluate_es() -> float:
        nonlocal best, best_state, best_step
        v, _ = ndcg_of(val, es_feeds, score_store(model, vb, es_feeds, fills, score_batch_feeds, amp, prefetch))
        if v > best:
            best, best_step = v, step
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        log.append(
            {
                'step': step,
                'loss': round(float(np.mean(window)) if window else float('nan'), 4),
                'val_a_es': round(v, 5),
                'seconds': round(time.time() - t0),
            }
        )
        aux_txt = ''
        if aux_window:
            log[-1]['aux_loss'] = round(float(np.mean(aux_window)), 4)
            aux_txt = f' aux {log[-1]["aux_loss"]:.4f}'
        if kd_window:
            log[-1]['kd_loss'] = round(float(np.mean(kd_window)), 4)
            aux_txt += f' kd {log[-1]["kd_loss"]:.4f}'
        if mhm_window:
            log[-1]['mhm_loss'] = round(float(np.mean(mhm_window)), 4)
            aux_txt += f' mhm {log[-1]["mhm_loss"]:.4f}'
        if cat_window:
            log[-1]['cat_loss'] = round(float(np.mean(cat_window)), 4)
            aux_txt += f' cat {log[-1]["cat_loss"]:.4f}'
        if u_window:
            log[-1]['u_loss'] = round(float(np.mean(u_window)), 4)
            aux_txt += f' u {log[-1]["u_loss"]:.4f}'
        if cl_window:
            log[-1]['cl_loss'] = round(float(np.mean(cl_window)), 4)
            aux_txt += f' cl {log[-1]["cl_loss"]:.4f}'
        if div_window:
            log[-1]['div_cos'] = round(float(np.mean(div_window)), 4)
            aux_txt += f' div {log[-1]["div_cos"]:.4f}'
        if fate_window:
            log[-1]['fate_loss'] = round(float(torch.stack(fate_window).mean()), 4)
            pk = torch.stack([p for p, _ in fate_ch_window]).float().cpu().numpy()
            has = torch.stack([n_ > 0 for _, n_ in fate_ch_window]).cpu().numpy()
            per = {
                c.name: (round(float(pk[has[:, k], k].mean()), 4) if has[:, k].any() else None)
                for k, c in enumerate(ft.channels)
            }
            log[-1]['fate_channels'] = per
            aux_txt += (
                f' fate {log[-1]["fate_loss"]:.4f} ('
                + ' '.join(f'{n} {v:.3f}' for n, v in per.items() if v is not None)
                + ')'
            )
        if nxt_window:
            ls = torch.stack([v for v, _ in nxt_window]).float()
            ns = torch.stack([n_ for _, n_ in nxt_window]).float()
            log[-1]['nxt_loss'] = round(float((ls * ns).sum() / ns.sum().clamp(min=1)), 4)
            log[-1]['nxt_feeds_per_step'] = round(float(ns.mean()), 2)
            aux_txt += f' nxt {log[-1]["nxt_loss"]:.4f} ({log[-1]["nxt_feeds_per_step"]:.1f}/step)'
        for name, win in (('rc_loss', rc_window), ('rc_val_loss', rcv_window)):
            if win:
                ls = torch.stack([v for v, _ in win]).float()
                ns = torch.stack([n_ for _, n_ in win]).float()
                log[-1][name] = round(float((ls * ns).sum() / ns.sum().clamp(min=1)), 4)
                log[-1][name + '_targets'] = round(float(ns.mean()), 1)
                aux_txt += f' {name.replace("_loss", "")} {log[-1][name]:.4f} ({log[-1][name + "_targets"]:.0f})'
        if drop_window:
            clicks = sum(d['clicks'] for d in drop_window)
            ld = [d['loss_dropped'] for d in drop_window if d['dropped'] > 0]
            lk = [d['loss_kept'] for d in drop_window if np.isfinite(d['loss_kept'])]
            log[-1]['drop'] = {
                'share': round(sum(d['dropped'] for d in drop_window) / max(clicks, 1), 4),
                'loss_dropped': round(float(np.mean(ld)), 3) if ld else None,
                'loss_kept': round(float(np.mean(lk)), 3) if lk else None,
            }
            aux_txt += f' drop {log[-1]["drop"]["share"]:.3f}'
            drop_window.clear()
        avg_txt = ''
        if any(a.n for a in avgs):
            avg_es = {}
            for a in avgs:
                if a.n:
                    with swapped_weights(model, a.state_dict(model)):
                        avg_es[a.name] = round(
                            ndcg_of(
                                val, es_feeds, score_store(model, vb, es_feeds, fills, score_batch_feeds, amp, prefetch)
                            )[0],
                            5,
                        )
            log[-1]['avg_es'] = avg_es
            avg_txt = ' | ' + ' '.join(f'{k} {x:.5f}' for k, x in avg_es.items())
        print(
            f'  step {step}/{total} loss {log[-1]["loss"]:.4f}{aux_txt} val-A-es {v:.5f} (best {best:.5f} @ {best_step}){avg_txt} '
            f'{log[-1]["seconds"]}s',
            flush=True,
        )
        model.train()
        return v

    model.train()
    for epoch in range(epochs):
        order = rng.permutation(train.n_feeds) if train_feeds is None else train_feeds[rng.permutation(n_train)]
        if length_buckets:
            batches = length_bucketed_batches(order, np.diff(train.offsets), batch_feeds, rng)[: max(0, total - step)]
        else:
            batches = [order[b : b + batch_feeds] for b in range(0, len(order), batch_feeds)][: max(0, total - step)]
        u_iter = (
            iter(Prefetcher(ub, unlabeled_batches(u_sizes, len(batches), u_batch_feeds, u_rng), depth=prefetch))
            if ub
            else None
        )
        for t in Prefetcher(tb, batches, depth=prefetch):
            t = drop_history_events(t, hist_drop, noise_gen)
            if tr['hist_trunc'] > 0:
                t = truncate_history(t, tr['hist_trunc'], trick_gen)

            if zh['hd_sample'] > 0:
                t = drop_history_events_v2(t, zh['hd_item'], zh['hd_sample'], zh['hd_keep_last'], z_gen)
            z_phase = use_fc and step < total * (1.0 - zh['z_off_frac'])
            t_clean = t
            if z_phase:
                t = corrupt_batch(t, zh['fc_rate'], zh['fc_emb'], z_gen)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                out = model.outputs_mhm(t, mh['mhm_rate']) if use_mhm else model.outputs(t)
                logits = model.click_logits(out['score'], t, po['pos_dropout'])
            supervision = t['valid']
            if sampled_support is not None:
                supervision = torch.zeros_like(t['valid'])
                supervision[t['idx']] = torch.as_tensor(sampled_support[t['rows']], device=dev)
            if zh['rn']:
                loss = ranknet_loss(logits.float(), t['target'], t['valid'])
            elif use_tricks:
                dstats: dict = {}
                fw = None if feed_w_all is None else feed_w_all[t['feeds']]
                loss = click_loss(
                    logits.float(),
                    t,
                    tr,
                    feed_day,
                    last_day,
                    hard_col,
                    progress=step / max(total, 1),
                    stats=dstats,
                    feed_w=fw,
                )
                if dstats:
                    drop_window.append(dstats)
                if tr['rdrop'] > 0:
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                        logits2 = model.click_logits(model.outputs(t)['score'], t, po['pos_dropout'])
                    loss = 0.5 * (
                        loss
                        + click_loss(
                            logits2.float(),
                            t,
                            tr,
                            feed_day,
                            last_day,
                            hard_col,
                            progress=step / max(total, 1),
                            feed_w=fw,
                        )
                    ) + tr['rdrop'] * rdrop_kl(logits.float(), logits2.float(), t['valid'])
            else:
                click_valid = t['valid'] if full_click_denominator else supervision
                loss = listwise_loss(logits.float(), t['target'], click_valid)
            kd_on = use_kd and not (zh['kd_off_frac'] > 0 and step >= total * (1.0 - zh['kd_off_frac']))
            if kd_on:
                if zh['kd_head']:
                    kd_logits = (
                        out['kdh']
                        if kd['kd_target'] == 'relevance'
                        else model.click_logits(out['kdh'], t, po['pos_dropout'])
                    )
                else:
                    kd_logits = out['score'] if kd['kd_target'] == 'relevance' else logits
                kd_loss = kd_term(kd_logits.float(), t['teacher'], supervision, kd, t['cat'])
                loss = (1.0 - kd['kd_weight']) * loss + kd['kd_weight'] * kd_loss
                kd_window.append(float(kd_loss.detach()))
            if use_kd and zh['div_weight'] > 0:
                d_cos = diversity_penalty(out['score'], t['teacher'], t['valid'])
                loss = loss + zh['div_weight'] * d_cos
                div_window.append(float(d_cos.detach()))
            if use_cl and z_phase:
                t2 = corrupt_batch(t_clean, zh['fc_rate'], zh['fc_emb'], z_gen)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                    out2 = model.outputs(t2)
                c_loss = contrastive_loss(
                    model.cl_proj(out['hidden']), model.cl_proj(out2['hidden']), t['valid'], zh['cl_tau']
                )
                loss = loss + zh['cl_weight'] * c_loss
                cl_window.append(float(c_loss.detach()))
            if use_mhm:
                loss = loss + mh['mhm_weight'] * out['mhm'].float()
                mhm_window.append(float(out['mhm'].detach()))
            if u_iter is not None:
                tu = drop_history_events(next(u_iter), hist_drop, noise_gen)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                    u_score = model.outputs(tu)['score']
                u_loss = kd_term(u_score.float(), tu['teacher'], tu['valid'], kd, tu['cat'])
                loss = loss + u_weight * u_loss
                u_window.append(float(u_loss.detach()))
            if val_clicks is not None:
                vf = vc_rng.choice(
                    val_clicks['feeds'], size=min(val_clicks['batch_feeds'], len(val_clicks['feeds'])), replace=False
                )
                tv = vb.batch(np.sort(vf), pos_fill=0.0)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                    v_score = model.outputs(tv)['score']
                loss = loss + val_clicks['weight'] * listwise_loss(v_score.float(), tv['target'], tv['valid'])
            if cat_weight > 0:
                cat_loss = within_category_loss(logits.float(), t['target'], t['valid'], t['cat'])
                loss = loss + cat_weight * cat_loss
                cat_window.append(float(cat_loss.detach()))
            if out['aux'] is not None:
                aux_loss = production_order_loss(out['aux'].float(), t['pos_rel'], t['m'], supervision, po['aux_depth'])
                loss = loss + po['aux_weight'] * aux_loss
                aux_window.append(float(aux_loss.detach()))
            if use_fate:
                f_loss, f_per, f_n = fate_loss(
                    out['fate'], t['fate'], t['valid'], ft.losses, fa.get('weights'), fa['huber_beta']
                )
                loss = loss + fa['fate_weight'] * f_loss
                fate_window.append(f_loss.detach())
                fate_ch_window.append((f_per, f_n))
            if use_nxt:
                n_loss, n_n = next_item_loss(out['nxt'], t['nxt'], nh['nxt_tau'])
                loss = loss + nh['nxt_weight'] * n_loss
                nxt_window.append((n_loss.detach(), n_n.detach()))

            if use_rc and step < total * (1.0 - rh['rc_off_frac']):
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                    r_loss, r_n = recent_objective(model, t, rh, rc_gen)
                loss = loss + rh['rc_weight'] * r_loss
                rc_window.append((r_loss.detach(), r_n.detach()))
                if rh['rc_extra_every'] and step % rh['rc_extra_every'] == 0:
                    j = 0 if len(rc_pool) == 1 else int(rc_rng.choice(len(rc_pool), p=rc_pool_p))
                    xb, xn, _ = rc_pool[j]
                    rc_pool_used[j] += 1
                    vf = np.sort(
                        rc_rng.choice(xn, size=min(batch_feeds, xn if np.isscalar(xn) else len(xn)), replace=False)
                    )
                    tvb = xb.batch(vf, pos_fill=0.0)
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                        rv_loss, rv_n = recent_objective(model, tvb, rh, rc_gen)
                    loss = loss + rh['rc_weight'] * rv_loss
                    rcv_window.append((rv_loss.detach(), rv_n.detach()))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if zh['sam_rho'] > 0 and step % zh['sam_every'] == 0:
                moves = sam_perturb(z_params, zh['sam_rho'])
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                    out_s = model.outputs(t)
                    logits_s = model.click_logits(out_s['score'], t, po['pos_dropout'])
                loss_s = (
                    ranknet_loss(logits_s.float(), t['target'], t['valid'])
                    if zh['rn']
                    else listwise_loss(logits_s.float(), t['target'], t['valid'])
                )
                if kd_on:
                    src_s = out_s['kdh'] if zh['kd_head'] else out_s['score']
                    kd_s = src_s if kd['kd_target'] == 'relevance' else model.click_logits(src_s, t, po['pos_dropout'])
                    loss_s = (1.0 - kd['kd_weight']) * loss_s + kd['kd_weight'] * kd_term(
                        kd_s.float(), t['teacher'], t['valid'], kd, t['cat']
                    )
                loss_s.backward()
                sam_restore(moves)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            for a in avgs:
                a.update(model, step)
            window.append(float(loss.detach()))
            if step % eval_every == 0:
                evaluate_es()
                window, aux_window, kd_window, mhm_window, cat_window, u_window = [], [], [], [], [], []
                fate_window, fate_ch_window, nxt_window, rc_window, rcv_window = [], [], [], [], []
                cl_window, div_window = [], []
        if step >= total:
            break
    if step % eval_every != 0 or not log:
        evaluate_es()
    states = {'best': best_state}
    if track:
        states['last'] = {k: t.detach().clone() for k, t in model.state_dict().items()}
        states.update({a.name: a.state_dict(model) for a in avgs})
    model.load_state_dict(states[av['final']])
    model.eval()
    scores = score_store(model, vb, None, fills, score_batch_feeds, amp, prefetch)
    result = {
        'best_step': best_step,
        'val_a_es': best,
        'log': log,
        'seconds': round(time.time() - t0),
        'val_scores': scores,
    }
    if pw_res is not None:
        result['pw'] = pw_res
    if rc_extra is not None:
        result['rc_extra_batches'] = {name: int(n) for (_, _, name), n in zip(rc_pool, rc_pool_used)}
    for name, feeds in report.items():
        result[name], result[f'{name}_se'] = ndcg_of(val, feeds, scores)
    if track:
        result['final'] = av['final']
        if av['final'] != 'best':
            result['val_a_es'] = ndcg_of(val, es_feeds, scores)[0]
        result['variants'] = {}
        for cand, state in states.items():
            if cand == av['final']:
                continue
            with swapped_weights(model, state):
                s = score_store(model, vb, None, fills, score_batch_feeds, amp, prefetch)
            var = {'state': state, 'val_scores': s, 'val_a_es': ndcg_of(val, es_feeds, s)[0]}
            for name, feeds in report.items():
                var[name], var[f'{name}_se'] = ndcg_of(val, feeds, s)
            result['variants'][cand] = var
    if model.aux_out is not None:
        aux = score_store(model, vb, None, fills, score_batch_feeds, amp, prefetch, output='aux')
        result['aux_val_scores'] = aux
        for name, feeds in report.items():
            result[f'aux_{name}'], result[f'aux_{name}_se'] = ndcg_of(val, feeds, aux)
    if model.kd_out is not None:
        result['kdh_val_scores'] = score_store(model, vb, None, fills, score_batch_feeds, amp, prefetch, output='kdh')
    if model.fate_out is not None:
        result['fate_val_scores'] = score_fate(model, vb, None, score_batch_feeds, amp, prefetch)
        result['fate_channels'] = [c.name for c in ft.channels]
    return model, result


def _sync(dev: torch.device) -> None:
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    elif dev.type == 'mps':
        torch.mps.synchronize()


def benchmark_steps(
    model: FeedRanker,
    batcher: FeedBatcher,
    n_feeds: int,
    batch_feeds: int,
    steps: int,
    amp: bool,
    prefetch: int,
    seed: int = 0,
    warmup: int = 10,
) -> dict:
    """Wall time of `steps` training steps (forward, fp32 loss, backward, AdamW) after `warmup` steps; the device is
    synchronised before reading the clock. For choosing batch size / amp / prefetch on a new machine."""
    dev = batcher.dev
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.train()
    feeds = rng.permutation(n_feeds)
    need = (steps + warmup) * batch_feeds
    order = np.resize(feeds, need)
    batches = [order[i : i + batch_feeds] for i in range(0, need, batch_feeds)]
    t0, rows = None, 0
    for k, t in enumerate(Prefetcher(batcher, batches, depth=prefetch)):
        if k == warmup:
            _sync(dev)
            t0, rows = time.time(), 0
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
            scores = model.score(t)
        loss = listwise_loss(scores.float(), t['target'], t['valid'])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        rows += len(t['rows'])
    _sync(dev)
    sec = time.time() - t0
    return {
        'batch_feeds': batch_feeds,
        'amp': amp,
        'prefetch': prefetch,
        's_per_step': sec / steps,
        'feeds_per_s': steps * batch_feeds / sec,
        'rows_per_step': rows / steps,
    }


def scores_frame(store: FeedStore, scores: np.ndarray) -> pl.DataFrame:
    feed_of_row = np.repeat(store.feed_id, np.diff(store.offsets))
    return pl.DataFrame({'feed_id': feed_of_row, 'item_id': store.item_id, 'score': scores.astype(np.float32)})


def save_ranker(model: FeedRanker, path: Path, hparams: dict) -> None:
    torch.save({'state_dict': model.state_dict(), 'hparams': hparams}, path)


def load_ranker_checkpoint(path: Path) -> tuple[dict, dict]:
    """(hparams, state_dict) of an nn-train / nn-finetune checkpoint, on CPU."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    return ck['hparams'], ck['state_dict']


def ranker_from_hparams(hp: dict, state: dict | None = None, max_hist: int | None = None) -> FeedRanker:
    """Rebuild the architecture recorded in the checkpoint hparams (history model needs the history store length).
    Checkpoints written before the numeric-input / position options carry no num_* / pos_mode / aux_head keys and are
    rebuilt with the linear input and the position input."""
    arch = {
        **num_emb_hparams(hp),
        'pos_mode': pos_hparams(hp)['pos_mode'],
        'aux_head': bool(hp.get('aux_head', False)),
        'columns': hp.get('columns'),
        'fate_k': int(hp.get('fate_k', 0)),
        'sid': hp.get('sid'),
        'kd_head': bool(hp.get('kd_head', False)),
        'cl_dim': int(hp.get('cl_dim', 0)),
    }
    if hp.get('history'):
        if max_hist is None:
            raise ValueError("history model: pass max_hist (the history store's max_len)")
        model = HistoryFeedRanker(
            hp['n_num'],
            d=hp['d'],
            dropout=hp['dropout'],
            n_layers=hp['layers'],
            n_heads=hp['heads'],
            max_hist=max_hist,
            **arch,
            mhm=bool(hp.get('mhm', False)),
            cv_bias=int(hp.get('cv_bias', 0)),
            nxt=bool(hp.get('nxt', False)),
            rc=bool(hp.get('rc', False)),
            lm=hp.get('lm'),
        )
    else:
        model = FeedRanker(hp['n_num'], d=hp['d'], dropout=hp['dropout'], **arch)
    if pos_hparams(hp).get('pos_end') and arch['pos_mode'] == 'tower':
        model.pos_tower = PositionTower(pos_end=True)
    if state is not None:
        model.load_state_dict(state)
    return model
