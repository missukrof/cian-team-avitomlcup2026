from __future__ import annotations

import torch
from torch import nn

from .crosspop import COUNTS
from .e7 import N_ROUTER, router_features
from .e7v2 import TopRefiner
from .e4 import E4
from .joint import JointRanker
from .model import NEG

N_RAW = 5
GATES = ('maturity', 'fixed', 'router')


class FusionRanker(nn.Module):
    def __init__(
        self,
        *,
        e4: dict,
        jx: dict,
        gate: str = 'maturity',
        gate_hidden: int = 32,
        pop_age: bool = False,
        refine_k: int = 0,
        refine_layers: int = 2,
        domain: bool = False,
    ):
        super().__init__()
        if gate not in GATES:
            raise ValueError(f'gate must be one of {GATES}')
        if e4.get('n_x', 0) != N_RAW + len(COUNTS):
            raise ValueError('the collaborative contour reads f1-f5 + POP6 (--crosspop, no --stats)')
        if jx.get('n_x') != N_RAW:
            raise ValueError('the content contour reads f1-f5 only')
        self.collab = E4.from_cfg(e4)
        self.content = JointRanker.from_cfg(jx)
        self.pos = self.collab.pos
        self.cfg = {
            'arch': 'e5',
            'e4': dict(e4),
            'jx': dict(jx),
            'gate': gate,
            'gate_hidden': gate_hidden,
            'pop_age': bool(pop_age),
        }
        self.n_gate = len(COUNTS) + 4 + (2 if pop_age else 0)
        self.router_w = None
        if gate in ('maturity', 'router'):
            self.gate_net = nn.Sequential(nn.Linear(self.n_gate, gate_hidden), nn.GELU(), nn.Linear(gate_hidden, 1))
            nn.init.zeros_(self.gate_net[2].weight)
            nn.init.zeros_(self.gate_net[2].bias)
            self.gate_bias = None
            if gate == 'router':
                self.router_w = nn.Parameter(torch.zeros(gate_hidden, N_ROUTER))
        else:
            self.gate_net = None
            self.gate_bias = nn.Parameter(torch.zeros(()))

        self.dom_w = None
        if domain:
            if self.gate_net is None:
                raise ValueError('the domain input of the gate needs a per-candidate gate (maturity / router)')
            self.dom_w = nn.Parameter(torch.zeros(gate_hidden))
            self.cfg['domain'] = True
        self.refine = None
        if refine_k:
            d, heads = int(e4['d']), int(e4['heads'])
            self.refine = TopRefiner(
                d, int(refine_k), int(refine_layers), heads, d_in=d + int(jx['d']), n_extra=N_ROUTER + 1
            )
            self.collab._keep_y = self.content._keep_y = True
            self.cfg.update(refine_k=int(refine_k), refine_layers=int(refine_layers))

    @classmethod
    def from_cfg(cls, cfg: dict) -> 'FusionRanker':
        return cls(
            e4=cfg['e4'],
            jx=cfg['jx'],
            gate=cfg.get('gate', 'maturity'),
            gate_hidden=cfg.get('gate_hidden', 32),
            pop_age=cfg.get('pop_age', False),
            refine_k=cfg.get('refine_k', 0),
            refine_layers=cfg.get('refine_layers', 2),
            domain=cfg.get('domain', False),
        )

    @staticmethod
    def content_view(b: dict) -> dict:
        """the batch as the content contour sees it: f1-f5 only, no POP6 column reaches it"""
        view = dict(b)
        view['xc'] = b['xc'][..., :N_RAW]
        return view

    def maturity(self, b: dict) -> torch.Tensor:
        """[B, M, n_gate] float32: POP6 counts (log1p, as the cache stores them; 0 = cold or masked), 'no POP6' flag, 'has a content
        vector', log feed size, log history length (+ age of the POP6 cut / 10 and days covered / 14 with pop_age)"""
        valid = b['c_valid']
        pop = b['xc'][..., N_RAW : N_RAW + len(COUNTS)].float().clamp(0, 20) / 5
        cold = (pop.abs().sum(-1, keepdim=True) == 0).float()
        has = b['c_has'].float().unsqueeze(-1)
        size = valid.sum(1, keepdim=True).float().log1p().div(4).unsqueeze(-1).expand(*valid.shape, 1)
        hist = (
            b.get('h_any', b['h_valid'])
            .sum(1, keepdim=True)
            .float()
            .log1p()
            .div(6)
            .unsqueeze(-1)
            .expand(*valid.shape, 1)
        )
        parts = [pop, cold, has, size, hist]
        if self.cfg['pop_age']:
            age = torch.stack([b['pop_age'].float() / 10, b['pop_cover'].float() / 14], dim=-1)
            parts.append(age[:, None, :].expand(*valid.shape, 2))
        return torch.cat(parts, dim=-1).masked_fill(~valid.unsqueeze(-1), 0.0)

    def gate(self, b: dict, s_e=None, s_j=None) -> torch.Tensor:
        valid = b['c_valid']
        if self.gate_net is None:
            return torch.sigmoid(self.gate_bias).expand(valid.shape)
        with torch.autocast(device_type=valid.device.type, enabled=False):
            if self.router_w is None and self.dom_w is None:
                return torch.sigmoid(self.gate_net(self.maturity(b)).squeeze(-1))
            h = self.gate_net[0](self.maturity(b))
            if self.router_w is not None:
                h = h + router_features(s_e, s_j, valid) @ self.router_w.t()
            if self.dom_w is not None:
                h = h + b['dom'].float().clamp(0, 1)[:, None, None] * self.dom_w
            return torch.sigmoid(self.gate_net[2](self.gate_net[1](h)).squeeze(-1))

    def parts(self, b: dict) -> dict:
        valid = b['c_valid']
        s_e, order_e = self.collab(b, return_aux=True)
        s_j, order_j = self.content(self.content_view(b), return_aux=True)
        g = self.gate(b, s_e, s_j)
        fused = (g * s_e.float() + (1 - g) * s_j.float()).masked_fill(~valid, NEG)
        if self.refine is not None:
            extra = torch.cat([router_features(s_e, s_j, valid), g.detach().float().unsqueeze(-1)], dim=-1)
            y = torch.cat([self.collab._last_y, self.content._last_y.to(self.collab._last_y.dtype)], dim=-1)
            fused = self.refine(fused, y, b['c_cat'], valid, extra)
            self.collab._last_y = self.content._last_y = None
        return {
            'score': fused.masked_fill(~valid, NEG),
            's_e': s_e,
            's_j': s_j,
            'order_e': order_e,
            'order_j': order_j,
            'gate': g,
        }

    def forward(self, b: dict, use_pos: bool = False, return_aux: bool = False):
        p = self.parts(b)
        score = p['score']
        if use_pos:
            score = torch.where(b['c_valid'], score + self.pos(b['pos']).squeeze(-1).float(), score)
        return (score, p['order_e']) if return_aux else score


class Contour(nn.Module):
    """read-only view of one contour of a FusionRanker for scoring / export (score_store calls model(batch))"""

    def __init__(self, fusion: FusionRanker, which: str):
        super().__init__()
        if which not in ('collab', 'content'):
            raise ValueError("which must be 'collab' or 'content'")
        self.fusion, self.which = fusion, which

    def forward(self, b: dict, use_pos: bool = False, return_aux: bool = False):
        if self.which == 'collab':
            return self.fusion.collab(b)
        return self.fusion.content(self.fusion.content_view(b))
