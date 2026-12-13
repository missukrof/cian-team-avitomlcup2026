from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import corpus as C


class Twins:
    def __init__(self, items: torch.Tensor, twin: torch.Tensor, tcos: torch.Tensor, tau: float):
        self.items, self.twin, self.tcos, self.tau = items, twin, tcos, tau

    def state(self) -> dict:
        return dict(
            items=self.items.cpu(), twin=self.twin.to(torch.int32).cpu(), tcos=self.tcos.half().cpu(), tau=self.tau
        )

    @classmethod
    def from_state(cls, st: dict, dev='cpu') -> 'Twins':
        return cls(st['items'].to(dev), st['twin'].to(dev).to(torch.int32), st['tcos'].to(dev), st['tau'])

    def nbytes(self) -> int:
        return sum(int(t.numel() * t.element_size()) for t in (self.items, self.twin, self.tcos))

    def lookup(self, ids: torch.Tensor, cid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """ids [B, X], cid [B] -> (twin item id [B, X] in the row's corpus, 0 = none; its cosine)"""
        Q = len(self.items)
        if Q == 0:
            return torch.zeros_like(ids), torch.zeros(ids.shape, device=ids.device)
        i = torch.searchsorted(self.items, ids.long().clamp_min(0)).clamp_max(Q - 1)
        hit = (self.items[i] == ids.long()) & (ids > 0) & (cid[:, None] > 0)
        c = (cid[:, None] - 1).clamp_min(0).expand_as(i)
        tw = torch.where(hit, self.twin[c, i].long(), torch.zeros((), dtype=torch.long, device=ids.device))
        tc = torch.where(hit & (tw > 0), self.tcos[c, i].float(), torch.zeros((), device=ids.device))
        return tw, tc


def _unit(E: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    x = E[rows.clamp_min(0)].float()
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6) * (rows >= 0).unsqueeze(-1)


@torch.no_grad()
def search(
    E: torch.Tensor,
    qrow: torch.Tensor,
    qcat: torch.Tensor,
    qid: torch.Tensor,
    vrow: torch.Tensor,
    vcat: torch.Tensor,
    vid: torch.Tensor,
    vcount: torch.Tensor,
    min_count: int,
    tau: float,
    n_tables: int = 8,
    bits: int = 24,
    max_cand: int = 16,
    chunk: int = 1_000_000,
    seed: int = 0,
    log=print,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = E.device
    Q, V = len(qrow), len(vrow)
    best = torch.zeros((4, Q), device=dev)
    twin = torch.zeros((4, Q), dtype=torch.long, device=dev)
    if Q == 0 or V == 0:
        return twin, best
    g = torch.Generator(device=dev).manual_seed(seed)
    warm = vcount[1:5] >= min_count
    pw = 2 ** torch.arange(bits, device=dev)
    for t in range(n_tables):
        Hp = torch.randn(128, bits, device=dev, generator=g)
        sig = lambda rows: ((_unit(E, rows) @ Hp) > 0).long() @ pw
        vk = torch.cat([(vcat[i : i + chunk].long() << bits) | sig(vrow[i : i + chunk]) for i in range(0, V, chunk)])
        vk = torch.where((vrow >= 0) & warm.any(0), vk, torch.full_like(vk, -1))
        o1 = torch.argsort(-vcount[1:5].sum(0), stable=True)
        o = o1[torch.argsort(vk[o1], stable=True)]
        vks = vk[o]
        for s in range(0, Q, chunk):
            e = min(s + chunk, Q)
            qk = (qcat[s:e].long() << bits) | sig(qrow[s:e])
            lo = torch.searchsorted(vks, qk)
            hi = torch.searchsorted(vks, qk, right=True)
            n = (hi - lo).clamp_max(max_cand) * (qrow[s:e] >= 0)
            if int(n.sum()) == 0:
                continue
            qi = torch.repeat_interleave(torch.arange(s, e, device=dev), n)
            off = torch.arange(len(qi), device=dev) - torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
            vj = o[torch.repeat_interleave(lo, n) + off]
            cs = (_unit(E, qrow[qi]) * _unit(E, vrow[vj])).sum(1)
            ok = (cs >= tau) & (vid[vj] != qid[qi])
            for c in range(4):
                m = ok & warm[c, vj]
                if not bool(m.any()):
                    continue
                q_, v_, c_ = qi[m], vj[m], cs[m]
                bc = torch.zeros(Q, device=dev).index_reduce_(0, q_, c_, 'amax', include_self=True)
                better = bc > best[c]
                hitp = better[q_] & (c_ >= bc[q_])
                twin[c, q_[hitp]] = vid[v_[hitp]]
                best[c] = torch.where(better, bc, best[c])
        log(
            f'twins: LSH table {t + 1}/{n_tables}: queries with a twin per corpus '
            + ' '.join(f'{float((twin[c] > 0).float().mean()):.3f}' for c in range(4))
        )
    return twin, best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--store', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--tables', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tags', default='')
    ap.add_argument('--tau', type=float, default=0.97)
    ap.add_argument('--n-tables', type=int, default=8)
    ap.add_argument('--bits', type=int, default=24)
    ap.add_argument('--max-cand', type=int, default=16)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda *x: print(f'[{time.time() - t0:7.0f}s]', *x, flush=True)
    dev = torch.device(a.device)
    from .tables import CFTables

    T = CFTables.from_state(torch.load(a.tables, map_location='cpu', weights_only=False))
    vid, vcount = T.items, T.count.long()
    tags = a.tags.split(',') if a.tags else C.train_tags()
    tabs, off, n = [], {}, 0
    for p in ('train', 'val', 'test'):
        d = Path(a.data) / p / 'item_embeddings'
        shape = tuple(json.loads((d / 'data.meta').read_text())['shape'])
        tabs.append(np.memmap(d / 'data.memmap', dtype=np.int8, mode='r', shape=shape))
        off[p] = n
        n += shape[0]
    E = torch.empty((n, 128), dtype=torch.int8, device=dev)
    for p, tb in zip(('train', 'val', 'test'), tabs):
        for i in range(0, len(tb), 4_000_000):
            E[off[p] + i : off[p] + i + min(4_000_000, len(tb) - i)] = torch.from_numpy(
                np.array(tb[i : i + 4_000_000])
            ).to(dev)

    q_item, q_row, q_cat = [], [], []
    for part, tl in (('train', tags), ('val', ['val']), ('test', ['test'])):
        for t in tl:
            with np.load(Path(a.store) / t / 'cand.npz') as z:
                it, e, ct = z['item'].astype(np.int64), z['eidx'].astype(np.int64), z['cat'].astype(np.int64)
            u, first = np.unique(it, return_index=True)
            q_item.append(u)
            q_row.append(np.where(e[first] >= 0, e[first] + off[part], -1))
            q_cat.append(ct[first])
    it, rw, ct = np.concatenate(q_item), np.concatenate(q_row), np.concatenate(q_cat)
    o = np.lexsort((-np.arange(len(it)), it))
    last = np.r_[it[o][1:] != it[o][:-1], True]
    qid_np, qrow_np, qcat_np = it[o][last], rw[o][last], ct[o][last]
    keep = qid_np > 0
    qid_np, qrow_np, qcat_np = qid_np[keep], qrow_np[keep], qcat_np[keep]
    log(f'queries: {len(qid_np)} distinct candidate items, with content {float((qrow_np >= 0).mean()):.3f}')

    h = C.Histories.load(a.store, tags)
    vocab = C.Vocab(vid.numpy(), T.count.numpy(), T.min_count)
    vrow_np = C.item_content_rows(h, vocab)
    vrow_np = np.where(vrow_np >= 0, vrow_np + off['train'], -1)
    vcat_np = np.zeros(len(vid), np.int64)
    u, first = np.unique(h.item.astype(np.int64), return_index=True)
    i, hit = vocab.index(u)
    vcat_np[i[hit]] = h.cat[first[hit]]
    del h
    twin, best = search(
        E,
        torch.from_numpy(qrow_np).to(dev),
        torch.from_numpy(qcat_np).to(dev),
        torch.from_numpy(qid_np).to(dev),
        torch.from_numpy(vrow_np).to(dev),
        torch.from_numpy(vcat_np).to(dev),
        vid.to(dev),
        vcount.to(dev),
        T.min_count,
        a.tau,
        a.n_tables,
        a.bits,
        a.max_cand,
        log=log,
    )
    tw = Twins(torch.from_numpy(qid_np), twin.cpu(), best.cpu(), a.tau)
    tmp = out / 'twins.pt.tmp'
    torch.save(tw.state(), tmp)
    os.replace(tmp, out / 'twins.pt')
    log(
        f'saved {out / "twins.pt"}: {len(qid_np)} items, {tw.nbytes() / 2**30:.2f} GiB; share with a twin per corpus '
        + ' '.join(f'c{c + 1} {float((twin[c] > 0).float().mean()):.3f}' for c in range(4))
    )


if __name__ == '__main__':
    main()
