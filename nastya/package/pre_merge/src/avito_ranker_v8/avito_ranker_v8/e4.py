from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from avito_ranker_v2.model import Store, unit

from .agepop import META as AGE_META, Q as AGE_Q
from .crosspop import COUNTS
from .future import COLUMNS as FUTURE_COLUMNS, FILE as FUTURE_FILE
from .domain import X_SRC, DataCond, cond_kwargs
from .e7 import IntentMixer
from .gen import GenHead
from .e7v2 import MaskedHeads, TopRefiner, member_scores
from .model import NEG, Block, SFR
from .s9 import BlockGains, CategoryHead, GroupTokenTower, HierSlate, feature_groups, n_sibling, sibling_features


class E4Store(Store):
    """Raw f1–f5 and optional causal statistics. Context is recomputed after masking on device.
    pop_age (E4-AGE, I463): ages of the causal POP6 caches of agepop.py. Train feeds read crosspop_a{a}.npy with an age a drawn per
    (feed, epoch) among the ages that leave >= 2 days of data before the cut; val / test read crosspop_k{pop_k}(_alt).npy. Batches then
    carry pop_age (days from the cut to the feed) and pop_cover (days in the table)."""

    def __init__(
        self,
        path,
        *args,
        crosspop=False,
        pop_age=None,
        pop_k=0,
        future=False,
        offset=None,
        order_w=None,
        anchor=None,
        domain=None,
        dom_eval=1.0,
        xhist=None,
        xlen=128,
        xcand=None,
        **kwargs,
    ):
        super().__init__(path, *args, **kwargs)

        self.dom, self.has_dom, self.dom_eval = None, bool(domain), float(dom_eval)
        if domain and self.is_train:
            self.dom = np.load(path / f'dom_{domain}.npy').astype(np.float32)
            if (
                self.dom.shape != (len(self.feed_id),)
                or not np.isfinite(self.dom).all()
                or self.dom.min() < 0
                or self.dom.max() > 1
            ):
                raise ValueError(f'{path}: dom_{domain} must hold one probability per feed')

        self.xcand = None
        if xcand:
            self.xcand = np.load(path / f'xcand_{xcand}.npy', mmap_mode='r')
            if self.xcand.ndim != 2 or self.xcand.shape[0] != len(self.item):
                raise ValueError(f'{path}: xcand_{xcand} rows do not match the candidate store')

        self.X = None
        if xhist:
            with np.load(path / f'xhist_{xhist}.npz') as x:
                self.x_off, self.x_eidx, self.x_cat, self.x_typ = (
                    x['x_off'].astype(np.int64),
                    x['eidx'],
                    x['cat'],
                    x['typ'],
                )
            if self.x_off.shape != (len(self.feed_id) + 1,) or self.x_off[-1] != len(self.x_eidx):
                raise ValueError(f'{path}: xhist_{xhist} does not match the feeds of the store')
            self.xlen, self.lmax = int(xlen), int(args[0] if args else kwargs.get('lmax', 256))
            self.X = np.minimum(np.diff(self.x_off), self.xlen).astype(self.L.dtype)
            from avito_ranker_v2 import common as C

            self.x_emb = C.emb_table('train')
        self.anchor = None
        if anchor:
            self.anchor = np.load(path / f'anchor_{anchor}.npy', mmap_mode='r')
            if self.anchor.shape != (len(self.item),):
                raise ValueError(f'{path}: anchor_{anchor} rows do not match the candidate store')
        self.order_w = None
        if order_w:
            self.order_w = np.load(path / f'order_w_{order_w}.npy').astype(np.float32)
            if (
                self.order_w.shape != (len(self.feed_id),)
                or not np.isfinite(self.order_w).all()
                or self.order_w.min() < 0
            ):
                raise ValueError(f'{path}: order_w_{order_w} must hold one finite non-negative weight per feed')
        self.offset = None
        if offset:
            self.offset = np.load(path / f'offset_{offset}.npy', mmap_mode='r')
            if self.offset.shape != (len(self.item),):
                raise ValueError(f'{path}: offset_{offset} rows do not match the candidate store')
        self.n_x = 5 + (self.stats.n_stats if self.stats is not None else 0)
        self.future = None
        if future:
            self.future = np.load(path / FUTURE_FILE, mmap_mode='r')
            if self.future.shape != (len(self.item), len(FUTURE_COLUMNS)):
                raise ValueError(f'{path}: future rows do not match the candidate store')
            self.n_x += len(FUTURE_COLUMNS)
        self.crosspop = self.crosspop_alt = None
        self.pop_age = None
        if pop_age and not crosspop:
            raise ValueError('pop_age needs crosspop')
        if crosspop and pop_age:
            meta = json.loads((path.parent / AGE_META).read_text())
            self.pop_first, self.pop_last = int(meta['first_day']), int(meta['last_day'])
            self.pop_age = np.asarray(sorted(int(a) for a in pop_age), np.int64)
            if self.is_train:
                missing = set(self.pop_age.tolist()) - set(meta['ages'])
                if missing:
                    raise ValueError(f'agepop caches were built without ages {sorted(missing)}')
                self.pop_cache = {int(a): np.load(path / f'crosspop_a{a}.npy', mmap_mode='r') for a in self.pop_age}
                self.crosspop = self.pop_cache[int(self.pop_age[0])]
            else:
                self.pop_k = int(pop_k)
                self.crosspop = np.load(path / f'crosspop_k{self.pop_k}.npy', mmap_mode='r')
                self.crosspop_alt = np.load(path / f'crosspop_k{self.pop_k}_alt.npy', mmap_mode='r')
        elif crosspop:
            self.crosspop = np.load(path / 'crosspop.npy', mmap_mode='r')
            if not self.is_train:
                self.crosspop_alt = np.load(path / 'crosspop_alt.npy', mmap_mode='r')
        if crosspop:
            shape = (len(self.item), len(COUNTS))
            caches = [self.crosspop, self.crosspop_alt, *getattr(self, 'pop_cache', {}).values()]
            if any(c is not None and c.shape != shape for c in caches):
                raise ValueError(f'{path}: crosspop rows do not match the candidate store')
            self.n_x += len(COUNTS)

    @staticmethod
    def _pop(values):
        return (values.astype(np.float32) / AGE_Q).astype(np.float16) if values.dtype == np.uint8 else values

    def feed_ages(self, idx, epoch=0):
        """(age, cover) per feed: days from the POP6 cut to the feed and days covered by the table"""
        day = self.day[idx].astype(np.int64)
        if not self.is_train:
            ref = self.pop_last - self.pop_k
            return (day - ref).astype(np.float32), np.full(len(idx), ref - self.pop_first + 1, np.float32)
        di = day - self.pop_first
        eligible = np.maximum(np.searchsorted(self.pop_age, di - 1, side='right'), 1)
        h = (
            self.feed_id[idx].astype(np.uint64) * np.uint64(2654435761)
            + np.uint64(epoch + 1) * np.uint64(40503)
            + np.uint64(self.seed) * np.uint64(977)
        ) >> np.uint64(7)
        age = self.pop_age[(h % eligible.astype(np.uint64)).astype(np.int64)]
        return age.astype(np.float32), np.maximum(di - age + 1, 0).astype(np.float32)

    def xc_batch(self, idx, ci, cv, epoch=0):
        raw = self.f[ci]
        parts = [raw]
        if self.stats is not None:
            parts.append(self.stats.features(self.item[ci], self.day[idx], self.delta(idx, epoch), cv))
        if self.future is not None:
            parts.append(np.where(cv[..., None], self.future[ci], 0).astype(np.float16))
        if self.crosspop is not None:
            if self.pop_age is not None and self.is_train:
                age, _ = self.feed_ages(idx, epoch)
                pop = np.zeros(ci.shape + (len(COUNTS),), np.uint8)
                for a in np.unique(age).astype(np.int64):
                    sel = age == a
                    pop[sel] = self.pop_cache[int(a)][ci[sel]]
                parts.append(self._pop(pop))
            else:
                parts.append(self._pop(self.crosspop[ci]))
        return np.concatenate(parts, axis=-1) if len(parts) > 1 else raw

    def batch_np(self, idx, epoch=0):
        out = super().batch_np(idx, epoch)
        out['timestamp'] = self.ts[idx].astype(np.int64)
        if self.offset is not None:
            valid = out['c_valid']
            ci = np.where(valid, self.c_off[idx, None] + np.arange(valid.shape[1]), 0)
            out['offset'] = np.where(valid, self.offset[ci].astype(np.float32), 0.0).astype(np.float32)
        if self.crosspop_alt is not None:
            valid = out['c_valid']
            ci = np.where(valid, self.c_off[idx, None] + np.arange(valid.shape[1]), 0)
            out['xc_alt'] = np.concatenate([out['xc'][..., : -len(COUNTS)], self._pop(self.crosspop_alt[ci])], axis=-1)
        if self.pop_age is not None:
            out['pop_age'], out['pop_cover'] = self.feed_ages(idx, epoch)
        if self.order_w is not None:
            out['ow'] = self.order_w[idx]
        if self.anchor is not None:
            valid = out['c_valid']
            ci = np.where(valid, self.c_off[idx, None] + np.arange(valid.shape[1]), 0)
            out['anc'] = np.where(valid, self.anchor[ci].astype(np.float32), 0.0).astype(np.float32)
        if self.has_dom:
            out['dom'] = self.dom[idx] if self.dom is not None else np.full(len(idx), self.dom_eval, np.float32)
        if self.xcand is not None:
            valid = out['c_valid']
            ci = np.where(valid, self.c_off[idx, None] + np.arange(valid.shape[1]), 0)
            out['xk'] = np.where(valid[..., None], np.asarray(self.xcand[ci], np.float32), 0.0).astype(np.float32)
        if self.X is not None:
            self.append_recovered(out, idx)
        return out

    def append_recovered(self, out, idx):
        """E11 xhist: the feed's recovered events go right after its visible window (they are older than all of it), source code
        X_SRC; h_pos = slot index for the recency tables (visible k, recovered lmax + j), h_x = «recovered» mask"""
        idx = np.asarray(idx)
        L, X, B, Lm = self.L[idx].astype(np.int64), self.X[idx].astype(np.int64), len(idx), out['h_any'].shape[1]
        Lx = max(Lm, int((L + X).max()))
        rows = np.repeat(np.arange(B), X)
        j = np.arange(int(X.sum())) - np.repeat(np.cumsum(X) - X, X)
        cols, src = L[rows] + j, self.x_off[idx][rows] + j
        e = self.x_eidx[src]

        def widen(a, fill, values):
            new = np.full((B, Lx) + a.shape[2:], fill, a.dtype)
            new[:, :Lm] = a
            new[rows, cols] = values
            return new

        out['h_emb'] = widen(out['h_emb'], 0, self.x_emb[np.maximum(e, 0)])
        out['h_valid'] = widen(out['h_valid'], False, e >= 0)
        out['h_any'] = widen(out['h_any'], False, True)
        out['h_cat'] = widen(out['h_cat'], 0, self.x_cat[src].astype(np.int64))
        out['h_typ'] = widen(out['h_typ'], 0, self.x_typ[src].astype(np.int64))
        out['h_src'] = widen(out['h_src'], 0, X_SRC)
        pos = np.broadcast_to(np.minimum(np.arange(Lx), self.lmax - 1), (B, Lx)).copy()
        pos[rows, cols] = self.lmax + j
        out['h_pos'] = pos
        out['h_x'] = widen(np.zeros((B, Lm), np.bool_), False, True)


def attention_mask(bias, valid, dtype):
    bias = bias.to(dtype).masked_fill(~valid[:, None, None, :], -torch.inf)

    pad = -bias.shape[-1] % 8
    return F.pad(bias, (0, pad))[..., : bias.shape[-1]] if pad else bias


class DecoderBlock(nn.Module):
    def __init__(self, d, heads, dropout, metric_bias):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.query_norm = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)
        self.cross_scale = nn.Parameter(torch.full((heads,), 2.0)) if metric_bias else None
        self.register_parameter('relation', None)
        self.category_scale = nn.Parameter(torch.zeros(heads))
        self.set_block = Block(d, heads, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mem, mem_valid, similarity, valid, same_category, relations=None, ff_gain=None):
        b, m, d = x.shape
        h, dh = self.heads, d // self.heads
        q = self.q(self.query_norm(x)).reshape(b, m, h, dh).transpose(1, 2)
        k, v = self.kv(mem).reshape(b, mem.shape[1], 2, h, dh).permute(2, 0, 3, 1, 4)
        cross = (
            similarity[:, None].to(q.dtype) * self.cross_scale[None, :, None, None].to(q.dtype)
            if self.cross_scale is not None
            else q.new_zeros(())
        )
        if self.relation is not None:
            cross = cross + F.linear(relations, self.relation).movedim(-1, 1).to(q.dtype)
        context = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attention_mask(cross, mem_valid, q.dtype),
            dropout_p=self.dropout if self.training else 0.0,
        )
        x = x + self.drop(self.out(context.transpose(1, 2).reshape(b, m, d)))
        bias = same_category[:, None].to(q.dtype) * self.category_scale[None, :, None, None].to(q.dtype)
        return self.set_block(x, attention_mask(bias, valid, q.dtype), ff_gain)


class FeatureMixer(nn.Module):
    """RankMixer-style candidate feature tower (ByteDance 2507.15551), E5 stage 2 (I473). The candidate feature vector [..., n_in]
    is cut into T equal tokens (zero-padded), each token has its own projection to dt; then `layers` blocks of
    (parameter-free token mixing: every token is split into T heads and head j of token i goes to token j) and a per-token FFN
    with separate weights per token, both pre-norm residual; flatten -> LayerNorm -> d. Replaces the shared 2-layer f_mlp, whose one
    hidden layer mixes all ~100 features at once. Per candidate only: no interaction across candidates or feeds."""

    def __init__(self, n_in: int, d: int, tokens: int = 8, layers: int = 2, dt: int = 64):
        super().__init__()
        if tokens < 2 or dt % tokens:
            raise ValueError('feature mixer needs >= 2 tokens and dt divisible by the token count')
        self.T, self.dt = tokens, dt
        self.chunk = -(-n_in // tokens)
        self.pad = tokens * self.chunk - n_in
        self.inp = nn.Parameter(torch.randn(tokens, self.chunk, dt) / self.chunk**0.5)
        self.inb = nn.Parameter(torch.zeros(tokens, dt))
        self.norm1 = nn.ModuleList([nn.LayerNorm(dt) for _ in range(layers)])
        self.norm2 = nn.ModuleList([nn.LayerNorm(dt) for _ in range(layers)])
        self.w1 = nn.ParameterList([nn.Parameter(torch.randn(tokens, dt, 4 * dt) / dt**0.5) for _ in range(layers)])
        self.b1 = nn.ParameterList([nn.Parameter(torch.zeros(tokens, 4 * dt)) for _ in range(layers)])
        self.w2 = nn.ParameterList(
            [nn.Parameter(torch.randn(tokens, 4 * dt, dt) * 0.02 / (2 * layers) ** 0.5) for _ in range(layers)]
        )
        self.b2 = nn.ParameterList([nn.Parameter(torch.zeros(tokens, dt)) for _ in range(layers)])
        self.out = nn.Sequential(nn.LayerNorm(tokens * dt), nn.Linear(tokens * dt, d))

    def mix(self, h):
        lead = h.shape[:-2]
        h = h.reshape(*lead, self.T, self.T, self.dt // self.T).transpose(-3, -2)
        return h.reshape(*lead, self.T, self.dt)

    def forward(self, x):
        x = F.pad(x, (0, self.pad)).reshape(*x.shape[:-1], self.T, self.chunk)
        h = torch.einsum('...tc,tcd->...td', x, self.inp.to(x.dtype)) + self.inb.to(x.dtype)
        for n1, n2, w1, b1, w2, b2 in zip(self.norm1, self.norm2, self.w1, self.b1, self.w2, self.b2):
            h = h + self.mix(n1(h))
            u = F.gelu(torch.einsum('...td,tdh->...th', n2(h), w1.to(h.dtype)) + b1.to(h.dtype))
            h = h + torch.einsum('...th,thd->...td', u, w2.to(h.dtype)) + b2.to(h.dtype)
        return self.out(h.flatten(-2))


class E4(SFR):
    def __init__(
        self,
        *,
        decoder_layers=2,
        slate_geometry=False,
        item_mlp=False,
        cross_relations=False,
        separate_order_head=False,
        metric_dim=0,
        numeric_encoding=False,
        time_context=False,
        calibrated=False,
        pop_age=False,
        feature_mixer=0,
        offset=None,
        hyper=0,
        intents=0,
        refine_k=0,
        refine_layers=2,
        ens_heads=0,
        ens_keep=0.75,
        sibling=False,
        group_tokens=0,
        hier_slate=False,
        hyper_blocks=0,
        cat_head=False,
        gen_head=None,
        domain=False,
        mass_flags=False,
        xcand=0,
        xhist=0,
        **cfg,
    ):
        cfg = dict(cfg)
        metric_bias = cfg.pop('metric_bias', True)
        cfg.pop('cos_bias', None)
        super().__init__(cos_bias=False, metric_bias=False, **cfg)
        if separate_order_head and self.aux_out is None:
            raise ValueError('a separate order head requires auxiliary supervision')
        if calibrated and (separate_order_head or slate_geometry):
            raise ValueError('calibrated E4 supplies its own order head and slate features')
        self.cfg.update(
            decoder_layers=decoder_layers,
            metric_bias=metric_bias,
            slate_geometry=slate_geometry,
            item_mlp=item_mlp,
            cross_relations=cross_relations,
            separate_order_head=separate_order_head,
            metric_dim=metric_dim,
            numeric_encoding=numeric_encoding,
            time_context=time_context,
            calibrated=calibrated,
            pop_age=bool(pop_age),
            feature_mixer=int(feature_mixer),
            offset=offset,
        )
        if metric_dim:
            if not self.cfg['metrics'] or not 0 < metric_dim <= 128:
                raise ValueError('metric_dim needs learned metrics and a width in [1, 128]')
            projection = torch.empty(self.cfg['metrics'], 128, metric_dim)
            for matrix in projection:
                nn.init.orthogonal_(matrix)
            self.metric = nn.Parameter(projection)

        self.order_norm = deepcopy(self.h_norm) if separate_order_head else None
        self.order_mlp = deepcopy(self.mlp) if separate_order_head else None
        if item_mlp:
            self.e_in = nn.Sequential(
                nn.LayerNorm(128, elementwise_affine=False),
                nn.Linear(128, 2 * self.d),
                nn.GELU(),
                nn.Linear(2 * self.d, self.d),
            )
        if calibrated:
            self.e_in = nn.Sequential(
                nn.LayerNorm(128, elementwise_affine=False),
                nn.Linear(128, 3 * self.d),
                nn.GELU(),
                nn.Linear(3 * self.d, 2 * self.d),
                nn.GELU(),
                nn.Linear(2 * self.d, self.d),
            )
            self.candidate_in_norm = nn.LayerNorm(self.d)
            self.memory_in_norm = nn.LayerNorm(self.d)
            self.n_feat += self.cfg['n_x'] - 5 + 12 * self.cfg['metrics'] + 2
            if self.aux_out is not None:
                self.aux_out = nn.Sequential(nn.Linear(self.d, self.d), nn.GELU(), nn.Linear(self.d, 1))
        if slate_geometry:
            self.n_feat += 2 + 4 * (1 + int(self.metric is not None)) + self.cfg['n_x'] - 5
        if numeric_encoding:
            self.n_feat += 30
        if pop_age:
            self.n_feat += 2
        if slate_geometry or numeric_encoding or calibrated or pop_age:
            self.f_mlp[0] = nn.Linear(self.n_feat, 2 * self.d)
        self.memory_norm = nn.LayerNorm(self.d)
        self.decoder = nn.ModuleList(
            [DecoderBlock(self.d, self.heads, self.cfg['dropout'], metric_bias) for _ in range(decoder_layers)]
        )
        if cross_relations:
            n_relations = 3 + max(0, self.cfg['metrics'] - 1)

            for block in self.decoder:
                block.relation = nn.Parameter(torch.zeros(self.heads, n_relations))
        self.category_head = nn.Linear(self.d, 1, bias=False)
        nn.init.zeros_(self.category_head.weight)
        for block in self.decoder:
            for layer in (block.out, block.set_block.o, block.set_block.ff[2]):
                nn.init.normal_(layer.weight, std=0.02 / (3 * decoder_layers) ** 0.5)
                nn.init.zeros_(layer.bias)
        self.calendar = nn.Linear(4, self.d, bias=False) if time_context else None
        if self.calendar is not None:
            nn.init.zeros_(self.calendar.weight)
        if feature_mixer:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(7919 + int(feature_mixer))
                self.f_mlp = FeatureMixer(self.n_feat, self.d, tokens=int(feature_mixer))
        if hyper:
            if not 1 <= int(hyper) <= 64:
                raise ValueError('hyper rank must be in [1, 64]')
            self.cfg['hyper'] = int(hyper)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(104729 + int(hyper))
                self.hyper_in = nn.Sequential(nn.LayerNorm(self.d), nn.Linear(self.d, int(hyper)), nn.Tanh())
                self.hyper_g1 = nn.Linear(int(hyper), self.mlp[0].out_features)
                self.hyper_g2 = nn.Linear(int(hyper), self.mlp[3].out_features)
            for layer in (self.hyper_g1, self.hyper_g2):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        self.intents = None
        if intents:
            if not calibrated:
                raise ValueError('intents needs the calibrated E4')
            self.cfg['intents'] = int(intents)
            self.intents = IntentMixer(int(intents), self.d, self.mlp[3].out_features)

        self.refine = self.ens = None
        self._member_scores = None
        if refine_k or ens_heads:
            if not calibrated:
                raise ValueError('refine / ensemble need the calibrated E4')
        if refine_k:
            self.cfg.update(refine_k=int(refine_k), refine_layers=int(refine_layers))
            self.refine = TopRefiner(self.d, int(refine_k), int(refine_layers), self.heads)
        if ens_heads:
            self.cfg.update(ens_heads=int(ens_heads), ens_keep=float(ens_keep))
            self.ens = MaskedHeads(int(ens_heads), self.mlp[0].out_features, self.mlp[3].out_features, float(ens_keep))

        self.hier = self.block_gains = self.cat_logit = None
        if sibling or group_tokens or hier_slate or hyper_blocks or cat_head:
            if not calibrated:
                raise ValueError('S9 modules need the calibrated E4')
        if sibling and not group_tokens:
            raise ValueError('sibling inputs enter through the group-token tower (group_tokens)')
        if group_tokens and feature_mixer:
            raise ValueError('group_tokens and feature_mixer both replace the feature MLP')
        if sibling:
            self.cfg['sibling'] = True
        if group_tokens:
            self.cfg['group_tokens'] = int(group_tokens)
            groups = feature_groups(
                self.cfg['n_x'], self.cfg['metrics'], numeric_encoding, bool(pop_age), bool(sibling)
            )
            if groups['_total'] != self.n_feat + (n_sibling(self.cfg['n_x']) if sibling else 0):
                raise ValueError('S9 feature groups do not match the E4 feature layout')
            self.f_mlp = GroupTokenTower(groups, self.d, dt=int(group_tokens))
        if hier_slate:
            self.cfg['hier_slate'] = True
            self.hier = nn.ModuleList([HierSlate(self.d, self.heads, seed=i) for i in range(decoder_layers)])
        if hyper_blocks:
            self.cfg['hyper_blocks'] = int(hyper_blocks)
            self.block_gains = BlockGains(self.d, int(hyper_blocks), decoder_layers, 4 * self.d)
        if cat_head:
            self.cfg['cat_head'] = True
            self.cat_logit = CategoryHead(self.d)

        self.gen = None
        self._gen_ctx = None
        if gen_head:
            self.cfg['gen_head'] = gen_head
            self.gen = GenHead(self.d, gen_head)

        self.cond = None
        xcand = 0 if self.is_content else int(xcand or 0)
        if domain or mass_flags or xcand or xhist:
            if not calibrated:
                raise ValueError('E11 data inputs need the calibrated E4')
            for key, value in (
                ('domain', bool(domain)),
                ('mass_flags', bool(mass_flags)),
                ('xcand', xcand),
                ('xhist', int(xhist)),
            ):
                if value:
                    self.cfg[key] = value
            self.cond = DataCond(self.d, **cond_kwargs(self.cfg, content=self.is_content))

    is_content = False

    def data_inputs(self, b):
        """E11 hooks of SFR.tokens: (feature-token term, user-token term, recency vectors) - all None without the data inputs"""
        if self.cond is None:
            return {}
        return {
            'xf_add': self.cond.cand_add(b),
            'user_add': self.cond.user_add(b),
            'rec': self.cond.positions(b, self.rec.weight),
        }

    def personal_gains(self, user):
        """G1 gains (1 + G1 a, 1 + G2 a), each [B, 1, width], a = tanh(A LN(user))"""
        a = self.hyper_in(user)
        return (1 + self.hyper_g1(a)).unsqueeze(1), (1 + self.hyper_g2(a)).unsqueeze(1)

    def personal_mlp(self, h, user):
        """MLP head with per-user gains: GELU(L1 h) * (1 + G1 a), then GELU(L2 .) * (1 + G2 a), a = tanh(A LN(user)) (G1, I513)."""
        a = self.hyper_in(user)
        g1 = (1 + self.hyper_g1(a)).unsqueeze(1)
        g2 = (1 + self.hyper_g2(a)).unsqueeze(1)
        m = self.mlp
        h1 = m[1](m[0](h))
        h2 = m[4](m[3](m[2](h1 * g1.to(h1.dtype))))
        return h2 * g2.to(h2.dtype)

    @classmethod
    def from_cfg(cls, cfg):
        keys = (
            'n_x',
            'd',
            'heads',
            'layers',
            'decoder_layers',
            'dropout',
            'lmax',
            'metrics',
            'nearest',
            'metric_bias',
            'aux',
            'slate_geometry',
            'item_mlp',
            'cross_relations',
            'separate_order_head',
            'metric_dim',
            'numeric_encoding',
            'time_context',
            'calibrated',
            'pop_age',
            'feature_mixer',
            'offset',
            'hyper',
            'intents',
            'refine_k',
            'refine_layers',
            'ens_heads',
            'ens_keep',
            'sibling',
            'group_tokens',
            'hier_slate',
            'hyper_blocks',
            'cat_head',
            'gen_head',
            'domain',
            'mass_flags',
            'xcand',
            'xhist',
        )
        return cls(**{key: cfg[key] for key in keys if key in cfg})

    def forward(self, b, use_pos=False, return_aux=False):
        """offset (RES-0, I478): the click score is offset + residual; the offset is a fixed per-row log-probability of another model
        (offset_<name>.npy of the store), the network learns only what it misses. The order head is not shifted."""
        out = self._forward(b, use_pos, return_aux)
        if not self.cfg.get('offset'):
            return out
        if 'offset' not in b:
            raise ValueError(f'model with offset {self.cfg["offset"]} needs batches from a store opened with offset=')
        valid = b['c_valid']
        shift = lambda s: torch.where(valid, s + b['offset'].to(s.dtype), s)
        return (shift(out[0]), out[1]) if return_aux else shift(out)

    def _forward(self, b, use_pos=False, return_aux=False):
        valid, history_valid = b['c_valid'], b.get('h_any', b['h_valid'])
        calibrated = self.cfg['calibrated']
        with torch.autocast(device_type=valid.device.type, enabled=False):
            fx, ce, he, sim, _, *extra = self.features(
                b,
                cross_relations=self.cfg['cross_relations'],
                calibrated=calibrated,
            )
            u = unit(b['u'].float())
            metric_user = self.project(u, 0) if self.metric is not None else u
            metric_cand = self.project(ce, 0) if self.metric is not None else ce
            if self.cfg['slate_geometry']:
                learned = metric_cand if self.metric is not None else None
                fx = torch.cat([fx, slate_features(b, ce, learned)], dim=-1)
            if self.cfg['numeric_encoding']:
                fx = torch.cat([fx, numeric_encoding(b['xc'], valid)], dim=-1)
            if calibrated:
                density = valid.sum(1, keepdim=True).float().log1p() / 4
                feed_context = torch.stack([density.expand_as(valid), (~b['c_has']).float()], dim=-1)
                fx = torch.cat([fx, feed_context.masked_fill(~valid.unsqueeze(-1), 0.0)], dim=-1)
            if self.cfg['pop_age']:
                age = torch.stack([b['pop_age'].float() / 10, b['pop_cover'].float() / 14], dim=-1)
                age = age[:, None, :].expand(*valid.shape, 2)
                fx = torch.cat([fx, age.masked_fill(~valid.unsqueeze(-1), 0.0)], dim=-1)
            if self.cfg.get('sibling'):
                fx = torch.cat([fx, sibling_features(b['xc'], b['c_cat'], ce, b['c_has'], valid)], dim=-1)
            sim = torch.cat([(metric_cand * metric_user[:, None]).sum(-1, keepdim=True), sim], dim=-1)
        mem, x, xf = self.tokens(b, fx, ce, he, u, sim[..., 1:], **self.data_inputs(b))
        if self.calendar is not None:
            time = self.calendar(calendar_phase(b['timestamp'])).to(mem.dtype)
            mem = torch.cat([mem[:, :1] + time[:, None], mem[:, 1:]], dim=1)
        if calibrated:
            mem = self.memory_in_norm(mem)
            x = self.candidate_in_norm(x)
        mem_valid = F.pad(history_valid, (1, 0), value=True)
        mem_mask = attention_mask(mem.new_zeros(()), mem_valid, mem.dtype)
        for block in self.blocks:
            mem = block(mem, mem_mask)
        mem = self.memory_norm(mem)

        self._gen_ctx = (mem[:, 0], ce) if self.gen is not None and self.training else None
        cat = b['c_cat']
        same_category = cat[:, :, None] == cat[:, None, :]
        relations = extra[0] if extra else None
        gains = self.block_gains(mem[:, 0]) if self.block_gains is not None else [None] * len(self.decoder)
        for i, block in enumerate(self.decoder):
            x = block(x, mem, mem_valid, sim, valid, same_category, relations, gains[i])
            if self.hier is not None:
                x = self.hier[i](x, cat, valid)
        y = self.out_norm(x)
        if getattr(self, '_keep_y', False):
            self._last_y = y
        masked_y = y.float() * valid.unsqueeze(-1)
        mean = masked_y.sum(1, keepdim=True) / valid.sum(1).clamp_min(1)[:, None, None]
        head_input = torch.cat([y, (y - mean).to(y.dtype), xf.to(y.dtype)], dim=-1)
        hids = None
        if self.ens is not None:
            gains = self.personal_gains(mem[:, 0]) if self.cfg.get('hyper') else (None, None)
            hids = self.ens.members(self.mlp, self.h_norm(head_input), *gains)
            hid = None
        elif self.cfg.get('hyper'):
            hid = self.personal_mlp(self.h_norm(head_input), mem[:, 0])
        else:
            hid = self.mlp(self.h_norm(head_input))

        group = cat.unsqueeze(-1).expand_as(y)
        sums = masked_y.new_zeros(y.shape[0], self.cat.num_embeddings, self.d).scatter_add(1, group, masked_y)
        counts = torch.zeros_like(sums[..., 0]).scatter_add(1, cat, valid.float()).gather(1, cat)
        residual = y.float() - sums.gather(1, group) / counts.clamp_min(1).unsqueeze(-1)
        category_score = self.category_head(residual.to(y.dtype)).squeeze(-1)
        if calibrated:
            if hids is not None:
                members, score = member_scores(lambda h: self.rank_heads(b, h, use_pos, False), hids, valid)
                self._member_scores = (
                    [torch.where(valid, m + category_score, m) for m in members] if self.training else None
                )
            else:
                score = self.rank_heads(b, hid, use_pos, False)
            score = torch.where(valid, score + category_score, score)
            if self.cat_logit is not None:
                score = torch.where(valid, score + self.cat_logit(y, mem[:, 0], cat, valid).to(score.dtype), score)
            if self.refine is not None:
                score = self.refine(score, y, cat, valid)
            if self.intents is not None:
                ihid = hid if hid is not None else torch.stack([h.float() for h in hids]).mean(0)
                score = self.intents(score, ihid, mem[:, 0], valid)
            if return_aux:
                order = self.aux_out(y).squeeze(-1).masked_fill(~valid, NEG) if self.aux_out is not None else None
                return score, order
            return score
        order_hid = self.order_mlp(self.order_norm(head_input)) if return_aux and self.order_mlp is not None else None
        output = self.rank_heads(b, hid, use_pos, return_aux, aux_hid=order_hid)
        if return_aux:
            score, aux = output
            return torch.where(valid, score + category_score, score), aux
        return torch.where(valid, output + category_score, output)


def calendar_phase(timestamp):
    """Encode local time of day and day of week without exposing the training date."""
    local_time = timestamp + 3 * 3600
    hour_phase = local_time.remainder(86400).float() * (torch.pi / 43200)
    week_phase = (local_time // 86400).remainder(7).float() * (2 * torch.pi / 7)
    return torch.stack([hour_phase.sin(), hour_phase.cos(), week_phase.sin(), week_phase.cos()], dim=-1)


def slate_features(b, content, learned):
    """Describe competitors visible to this step, excluding padding, masked candidates and self."""
    valid = b['c_valid']
    cat = b['c_cat']
    visible = valid[:, None, :] & ~torch.eye(valid.shape[1], dtype=torch.bool, device=valid.device)
    same = visible & (cat[:, :, None] == cat[:, None, :])
    f = b['xc'].float()
    relative = f[..., [0, 2]]
    count = same.sum(-1, keepdim=True)
    mean = same.float().bmm(relative) / count.clamp_min(1)
    parts = [torch.where(count > 0, relative - mean, 0.0)]
    embedded = valid & b['c_has']
    peers = visible & embedded[:, None, :]
    category_peers = same & embedded[:, None, :]
    spaces = (content,) if learned is None else (content, learned)
    for space in spaces:
        affinity = space.bmm(space.transpose(1, 2))
        for mask in (peers, category_peers):
            n = mask.sum(-1)
            avg = affinity.masked_fill(~mask, 0.0).sum(-1) / n.clamp_min(1)
            peak = torch.where(n > 0, affinity.masked_fill(~mask, -2.0).amax(-1), 0.0)
            parts.extend([(avg * embedded).unsqueeze(-1), (peak * embedded).unsqueeze(-1)])
    stats = f[..., 5:]
    include = valid.unsqueeze(-1)
    n = include.sum(1, keepdim=True).clamp_min(1)
    offset = stats - stats.masked_fill(~include, 0).sum(1, keepdim=True) / n
    spread = (offset.square().masked_fill(~include, 0).sum(1, keepdim=True) / n).clamp_min(0.0025).sqrt()
    parts.append((offset / spread).clamp(-8, 8))
    return torch.cat(parts, dim=-1).masked_fill(~include, 0.0)


def numeric_encoding(x, valid):
    """Smooth basis of the five normalized numeric features, shared across candidate slots."""
    raw = x[..., :5].float()
    phase = raw.unsqueeze(-1) * raw.new_tensor([2 * np.pi, 4 * np.pi, 8 * np.pi])
    encoding = torch.cat([phase.sin().flatten(-2), phase.cos().flatten(-2)], dim=-1)
    return encoding.masked_fill(~valid.unsqueeze(-1), 0.0)


def augment(b, candidate_drop, stats_drop, gen, keep_full=None):
    """Resample negatives per step. Keep every click and at least one original negative.
    keep_full [B] in [0, 1] (E11 --dom_cdrop: P(test domain) of the feed): the feed's drop rate is scaled by 1 - keep_full, so a
    test-domain feed keeps its full list - the composition the test has. Same random draws as without it."""
    valid = b['c_valid']
    if candidate_drop:
        negatives = valid & (b['tgt'] == 0)
        draw = torch.rand(valid.shape, device=valid.device, generator=gen)
        p = torch.rand(valid.shape[0], 1, device=valid.device, generator=gen) * candidate_drop
        if keep_full is not None:
            p = p * (1 - keep_full.float().clamp(0, 1)).unsqueeze(1)
        keep_one = draw.masked_fill(~negatives, -1).argmax(1, keepdim=True)
        keep = (draw >= p).scatter(1, keep_one, True)
        b['c_valid'] = valid & (~negatives | keep)
    if stats_drop:
        xc = b['xc']
        keep = torch.rand(valid.shape, device=valid.device, generator=gen) >= stats_drop
        b['xc'] = torch.cat([xc[..., :5], xc[..., 5:] * keep.unsqueeze(-1)], dim=-1)


def click_vs_negatives(scores, target, valid):
    """Each positive has its own softmax against the visible negatives of that feed."""
    scores = scores.float()
    positive = valid & (target > 0)
    negative = valid & ~positive
    has_negative = negative.any(1, keepdim=True)
    negative_scores = scores.masked_fill(~negative, -torch.inf)

    negative_scores = torch.where(has_negative, negative_scores, 0.0)
    negative_logmass = torch.logsumexp(negative_scores, dim=1, keepdim=True)
    losses = F.softplus(negative_logmass - scores).masked_fill(~(positive & has_negative), 0.0)
    return (losses.sum(1) / positive.sum(1).clamp_min(1)).mean()


def order_loss(scores, positions, valid, target, tau, prefix, weight=None):
    """Order distillation over observed slots. The prefix variant excludes the last-click tail.
    weight [B] (I568): per-feed weight (1 - P(random order)); the loss is then the weighted mean over informative feeds
    (None = the old arithmetic, bit for bit)."""
    if prefix:
        last = positions.masked_fill(~(valid & (target > 0)), -1).amax(1, keepdim=True)
        valid = valid & (positions < last)
    teacher = (-positions.float() / tau).masked_fill(~valid, NEG)
    log_p = F.log_softmax(teacher, dim=1)
    log_q = F.log_softmax(scores.float().masked_fill(~valid, NEG), dim=1)
    kl = (log_p.exp() * (log_p - log_q)).sum(1)
    include = valid.sum(1) > 1
    if weight is not None:
        w = include.float() * weight.float()
        return (kl * w).sum() / w.sum().clamp_min(1e-6)
    return (kl * include).sum() / include.sum().clamp_min(1)


def within_category_loss(scores, cat, target, valid, n_categories=64):
    """Listwise CE conditional on the clicked category, averaged over informative feeds."""
    scores = scores.float().masked_fill(~valid, NEG)
    shape = (scores.shape[0], n_categories)
    pos = valid & (target > 0)
    negatives = scores.new_zeros(shape).scatter_add(1, cat, (valid & ~pos).float())
    maxima = scores.new_full(shape, NEG).scatter_reduce(1, cat, scores.detach(), 'amax')
    shifted = scores - maxima.gather(1, cat)
    exp = shifted.masked_fill(~valid, -torch.inf).exp()
    denom = scores.new_zeros(shape).scatter_add(1, cat, exp).clamp_min(1)
    lp = denom.gather(1, cat).log() - shifted
    use = pos & (negatives.gather(1, cat) > 0)
    count = use.sum(1)
    per_feed = (lp * use).sum(1) / count.clamp_min(1)
    return per_feed.sum() / (count > 0).sum().clamp_min(1)


def order_loss_den(positions, valid, target, prefix, weight=None):
    """the denominator of order_loss (same arithmetic): the number (or weight sum) of informative feeds, clamped as in the loss.
    Used by the exact gradient accumulation (--accum): a chunk's term is rescaled from its own denominator to the batch's."""
    if prefix:
        last = positions.masked_fill(~(valid & (target > 0)), -1).amax(1, keepdim=True)
        valid = valid & (positions < last)
    include = valid.sum(1) > 1
    if weight is not None:
        return (include.float() * weight.float()).sum().clamp_min(1e-6)
    return include.sum().clamp_min(1).float()


def within_category_den(cat, target, valid, n_categories=64):
    """the denominator of within_category_loss (same arithmetic): feeds with a click that has a same-category negative, clamped"""
    pos = valid & (target > 0)
    negatives = torch.zeros(valid.shape[0], n_categories, device=valid.device).scatter_add(
        1, cat, (valid & ~pos).float()
    )
    count = (pos & (negatives.gather(1, cat) > 0)).sum(1)
    return (count > 0).sum().clamp_min(1).float()
