from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from avito_ranker_v2.model import unit

from .e4 import E4, attention_mask, calendar_phase, numeric_encoding
from .model import NEG
from .s9 import sibling_features

N_TYPES = 3
COSINE, SAME, SAME_COSINE = 0, 1, 2


def token_types(n_history: int, n_candidates: int, device) -> torch.Tensor:
    return torch.cat(
        [
            torch.zeros(1, dtype=torch.long, device=device),
            torch.ones(n_history, dtype=torch.long, device=device),
            torch.full((n_candidates,), 2, dtype=torch.long, device=device),
        ]
    )


class TypedRelationBias(nn.Module):
    """Per layer, per ordered token-type pair: head bias = W[layer, a, b] @ relation channels + offset[layer, a, b].
    form='shared' ties W and the offset across the nine type pairs (ablation: one geometry for every pair)."""

    def __init__(self, layers: int, heads: int, channels: int, form: str = 'typed', cosine_init: float = 2.0):
        super().__init__()
        if form not in ('typed', 'shared'):
            raise ValueError("relation form must be 'typed' or 'shared'")
        self.form, self.heads = form, heads
        pairs = N_TYPES * N_TYPES if form == 'typed' else 1
        weight = torch.zeros(layers, pairs, heads, channels)
        weight[..., COSINE] = cosine_init
        self.weight = nn.Parameter(weight)
        self.offset = nn.Parameter(torch.zeros(layers, pairs, heads))

    def forward(self, relations: torch.Tensor, sizes: tuple[int, int, int]) -> torch.Tensor:
        """relations [B, N, N, R] -> biases of ALL layers [B, N, N, layers x H] in one pass over the relations
        (one projection per type pair instead of one per pair and layer); layer i is bias[..., i*H:(i+1)*H]."""
        layers, pairs, heads, channels = self.weight.shape
        weight = self.weight.transpose(0, 1).reshape(pairs, layers * heads, channels).to(relations.dtype)
        offset = self.offset.transpose(0, 1).reshape(pairs, layers * heads).to(relations.dtype)
        if self.form == 'shared':
            return F.linear(relations, weight[0], offset[0])
        bounds = [0, sizes[0], sizes[0] + sizes[1], sum(sizes)]
        rows = []
        for a in range(N_TYPES):
            block = relations[:, bounds[a] : bounds[a + 1]]
            cols = [
                F.linear(block[:, :, bounds[c] : bounds[c + 1]], weight[a * N_TYPES + c], offset[a * N_TYPES + c])
                for c in range(N_TYPES)
            ]
            rows.append(torch.cat(cols, dim=2))
        return torch.cat(rows, dim=1)

    def layer(self, biases: torch.Tensor, i: int) -> torch.Tensor:
        """[B, N, N, layers x H] -> [B, H, N, N] of layer i"""
        return biases[..., i * self.heads : (i + 1) * self.heads].permute(0, 3, 1, 2)


class JointRanker(E4):
    is_content = True

    def __init__(self, *, relation_form: str = 'typed', content_sibling: bool = False, **cfg):
        cfg = dict(cfg)
        cfg['decoder_layers'] = 0
        if not cfg.get('calibrated'):
            raise ValueError('JX uses the calibrated E4 inputs (--calibrated)')
        if not cfg.get('metrics') or not cfg.get('metric_dim'):
            raise ValueError('JX needs learned low-rank metrics (--metrics K --metric_dim D)')
        if (
            cfg.get('nearest')
            or cfg.get('cross_relations')
            or cfg.get('slate_geometry')
            or cfg.get('separate_order_head')
        ):
            raise ValueError(
                'JX replaces nearest attention, cross relations, slate geometry and the separate order MLP'
            )
        super().__init__(**cfg)
        self.cfg.update(arch='jx', relation_form=relation_form)
        self.relations = TypedRelationBias(self.n_layers, self.heads, 3 + self.cfg['metrics'], relation_form)
        self.sib = None
        if content_sibling:
            self.cfg['content_sibling'] = True
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(15485863)
                self.sib = nn.Sequential(nn.Linear(self.cfg['n_x'] + 3, 64), nn.GELU(), nn.Linear(64, self.d))
            nn.init.zeros_(self.sib[2].weight)
            nn.init.zeros_(self.sib[2].bias)

    @classmethod
    def from_cfg(cls, cfg):
        keys = (
            'n_x',
            'd',
            'heads',
            'layers',
            'dropout',
            'lmax',
            'metrics',
            'nearest',
            'metric_bias',
            'aux',
            'item_mlp',
            'metric_dim',
            'numeric_encoding',
            'time_context',
            'calibrated',
            'relation_form',
            'feature_mixer',
            'hyper',
            'content_sibling',
            'intents',
            'domain',
            'mass_flags',
            'xhist',
        )
        return cls(**{key: cfg[key] for key in keys if key in cfg})

    def pair_relations(
        self, b: dict, user: torch.Tensor, history: torch.Tensor, candidates: torch.Tensor
    ) -> torch.Tensor:
        """[B, N, N, 3 + K] float32 channels for every ordered token pair; zero wherever a token has no content / category"""
        hist_any = b.get('h_any', b['h_valid'])
        content = torch.cat([user.unsqueeze(1), history, candidates], dim=1)
        cosine = content.bmm(content.transpose(1, 2))
        no_category = torch.full_like(b['c_cat'][:, :1], -1)
        category = torch.cat(
            [
                no_category,
                b['h_cat'].masked_fill(~hist_any, -1),
                b['c_cat'].masked_fill(~b['c_valid'], -1),
            ],
            dim=1,
        )
        same = ((category[:, :, None] == category[:, None, :]) & (category[:, :, None] >= 0)).float()
        channels = [cosine, same, cosine * same]
        for k in range(self.metric.shape[0]):
            projected = self.project(content, k)
            channels.append(projected.bmm(projected.transpose(1, 2)))
        return torch.stack(channels, dim=-1)

    def forward(self, b, use_pos=False, return_aux=False):
        valid = b['c_valid']
        history_valid = b.get('h_any', b['h_valid'])
        with torch.autocast(device_type=valid.device.type, enabled=False):
            fx, ce, he, sim, _ = self.features(b, calibrated=True)
            u = unit(b['u'].float())
            if self.cfg['numeric_encoding']:
                fx = torch.cat([fx, numeric_encoding(b['xc'], valid)], dim=-1)
            density = valid.sum(1, keepdim=True).float().log1p() / 4
            feed_context = torch.stack([density.expand_as(valid), (~b['c_has']).float()], dim=-1)
            fx = torch.cat([fx, feed_context.masked_fill(~valid.unsqueeze(-1), 0.0)], dim=-1)
            relations = self.pair_relations(b, u, he, ce)
            sib = (
                sibling_features(b['xc'][..., : self.cfg['n_x']], b['c_cat'], ce, b['c_has'], valid)
                if self.sib is not None
                else None
            )
        mem, x, xf = self.tokens(b, fx, ce, he, u, sim, **self.data_inputs(b))
        if sib is not None:
            x = x + self.sib(sib).to(x.dtype)
        if self.calendar is not None:
            time = self.calendar(calendar_phase(b['timestamp'])).to(mem.dtype)
            mem = torch.cat([mem[:, :1] + time[:, None], mem[:, 1:]], dim=1)
        mem, x = self.memory_in_norm(mem), self.candidate_in_norm(x)
        z = torch.cat([mem, x], dim=1)
        sizes = (1, history_valid.shape[1], valid.shape[1])
        keys = torch.cat([valid.new_ones(valid.shape[0], 1), history_valid, valid], dim=1)
        biases = self.relations(relations.to(z.dtype), sizes)
        del relations
        for i, block in enumerate(self.blocks):
            z = block(z, attention_mask(self.relations.layer(biases, i), keys, z.dtype))
        y = self.out_norm(z[:, 1 + sizes[1] :])
        return self.score_heads(b, y, xf, use_pos, return_aux, user=z[:, 0])

    def score_heads(self, b, y, xf, use_pos, return_aux, user=None):
        """The calibrated E4 heads (e4.E4.forward, calibrated branch) on the joint candidate outputs."""
        valid, cat = b['c_valid'], b['c_cat']
        if getattr(self, '_keep_y', False):
            self._last_y = y
        masked_y = y.float() * valid.unsqueeze(-1)
        mean = masked_y.sum(1, keepdim=True) / valid.sum(1).clamp_min(1)[:, None, None]
        head_input = self.h_norm(torch.cat([y, (y - mean).to(y.dtype), xf.to(y.dtype)], dim=-1))

        hid = (
            self.personal_mlp(head_input, user) if self.cfg.get('hyper') and user is not None else self.mlp(head_input)
        )
        group = cat.unsqueeze(-1).expand_as(y)
        sums = masked_y.new_zeros(y.shape[0], self.cat.num_embeddings, self.d).scatter_add(1, group, masked_y)
        counts = torch.zeros_like(sums[..., 0]).scatter_add(1, cat, valid.float()).gather(1, cat)
        residual = y.float() - sums.gather(1, group) / counts.clamp_min(1).unsqueeze(-1)
        score = self.rank_heads(b, hid, use_pos, False)
        score = torch.where(valid, score + self.category_head(residual.to(y.dtype)).squeeze(-1), score)
        if self.intents is not None and user is not None:
            base = score.float().masked_fill(~valid, NEG)
            score = (self.intents(score, hid, user, valid) + torch.logsumexp(base, dim=1, keepdim=True)).masked_fill(
                ~valid, NEG
            )
        if return_aux:
            order = self.aux_out(y).squeeze(-1).masked_fill(~valid, NEG) if self.aux_out is not None else None
            return score, order
        return score
