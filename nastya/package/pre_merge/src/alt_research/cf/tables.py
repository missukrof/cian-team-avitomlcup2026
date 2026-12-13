from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

N_CORPORA = 5


CAT_DIM = 16


@dataclass
class Prior:
    cat: torch.Tensor
    W1: torch.Tensor
    b1: torch.Tensor
    W2: torch.Tensor
    b2: torch.Tensor

    def __call__(self, x: torch.Tensor, cat: torch.Tensor, cid: torch.Tensor) -> torch.Tensor:
        B, X = cat.shape
        ce = self.cat[cid[:, None].expand(B, X), cat.long().clamp(0, 63)].float()
        z = torch.cat([x.float(), ce], -1)
        h = F.gelu(torch.einsum('bxi,bih->bxh', z, self.W1[cid].float()) + self.b1[cid].float()[:, None])
        return torch.einsum('bxh,bhd->bxd', h, self.W2[cid].float()) + self.b2[cid].float()[:, None]

    def to(self, dev) -> 'Prior':
        return Prior(self.cat.to(dev), self.W1.to(dev), self.b1.to(dev), self.W2.to(dev), self.b2.to(dev))

    def state(self) -> dict:
        return dict(cat=self.cat.cpu(), W1=self.W1.cpu(), b1=self.b1.cpu(), W2=self.W2.cpu(), b2=self.b2.cpu())


class CFTables:
    def __init__(
        self,
        items: torch.Tensor,
        count: torch.Tensor,
        dU: torch.Tensor,
        dV: torch.Tensor,
        pU: Prior,
        pV: Prior,
        rel_t: torch.Tensor,
        rel_s: torch.Tensor,
        min_count: int,
        rot: torch.Tensor | None = None,
        name: str = 'cf',
    ):
        assert (
            items.ndim == 1
            and count.shape == (N_CORPORA, len(items))
            and dU.shape[:2] == (N_CORPORA - 1, len(items)) == dV.shape[:2]
        )
        self.items, self.count, self.dU, self.dV, self.pU, self.pV = items, count, dU, dV, pU, pV
        self.rel_t, self.rel_s, self.name = rel_t, rel_s, name
        self.min_count, self.d = int(min_count), dU.shape[-1]
        self.rot = (
            rot if rot is not None else torch.eye(self.d, device=dU.device).expand(N_CORPORA, -1, -1).contiguous()
        )

    @property
    def tied(self) -> bool:
        return self.dV is self.dU

    def to(self, dev) -> 'CFTables':
        dU = self.dU.to(dev)
        dV = dU if self.tied else self.dV.to(dev)
        pU = self.pU.to(dev)
        pV = pU if self.pV is self.pU else self.pV.to(dev)
        return CFTables(
            self.items.to(dev),
            self.count.to(dev),
            dU,
            dV,
            pU,
            pV,
            self.rel_t.to(dev),
            self.rel_s.to(dev),
            self.min_count,
            self.rot.to(dev),
            self.name,
        )

    def state(self) -> dict:
        return dict(
            items=self.items.cpu(),
            count=self.count.cpu(),
            dU=self.dU.cpu(),
            dV=None if self.tied else self.dV.cpu(),
            pU=self.pU.state(),
            pV=None if self.pV is self.pU else self.pV.state(),
            rel_t=self.rel_t.cpu(),
            rel_s=self.rel_s.cpu(),
            min_count=self.min_count,
            rot=self.rot.cpu(),
            name=self.name,
        )

    @classmethod
    def from_state(cls, st: dict, dev='cpu') -> 'CFTables':
        pU = Prior(**st['pU'])
        pV = pU if st['pV'] is None else Prior(**st['pV'])
        dV = st['dU'] if st['dV'] is None else st['dV']
        return cls(
            st['items'],
            st['count'],
            st['dU'],
            dV,
            pU,
            pV,
            st['rel_t'],
            st['rel_s'],
            st['min_count'],
            st['rot'],
            st.get('name', 'cf'),
        ).to(dev)

    def lookup(self, ids: torch.Tensor, cid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N = len(self.items)
        r = torch.searchsorted(self.items, ids.long().clamp_min(0)).clamp_max(N - 1)
        hit = (self.items[r] == ids.long()) & (ids > 0)
        cnt = self.count[cid[:, None].expand_as(r), r] * hit
        warm = hit & (cnt >= self.min_count) & (cid[:, None] > 0)
        return r, warm, torch.log1p(cnt.float()) * warm

    def vectors(
        self,
        ids: torch.Tensor,
        content: torch.Tensor,
        has_content: torch.Tensor,
        cat: torch.Tensor,
        cid: torch.Tensor,
        role: str,
        typ: torch.Tensor | None = None,
        src: torch.Tensor | None = None,
        drop_warm: torch.Tensor | None = None,
        twin_ids: torch.Tensor | None = None,
    ) -> dict:
        assert role in ('U', 'V')
        prior, delta = (self.pU, self.dU) if role == 'U' else (self.pV, self.dV)
        r, warm, logc = self.lookup(ids, cid)
        if drop_warm is not None:
            warm = warm & ~drop_warm
            logc = logc * warm
        cidx = cid[:, None].expand_as(r)
        v = prior(content * has_content.unsqueeze(-1), cat, cid)
        v = v + delta[(cidx - 1).clamp_min(0), r].float() * warm.unsqueeze(-1)
        twin = torch.zeros_like(warm)
        if twin_ids is not None:
            rt, warm_t, _ = self.lookup(twin_ids, cid)
            twin = ~warm & warm_t
            v = v + delta[(cidx - 1).clamp_min(0), rt].float() * twin.unsqueeze(-1)
        if role == 'U' and typ is not None:
            v = (
                v
                + self.rel_t[cidx, typ.long().clamp(0, 15)].float()
                + self.rel_s[cidx, src.long().clamp(0, 39)].float()
            )
        v = torch.einsum('bxd,bde->bxe', v, self.rot[cid].float())
        ok = (ids > 0) & (cid[:, None] > 0)
        return dict(v=v * ok.unsqueeze(-1), ok=ok, warm=warm, logc=logc, twin=twin)
