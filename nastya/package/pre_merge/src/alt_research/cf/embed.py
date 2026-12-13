from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import corpus as C
from .tables import CAT_DIM, N_CORPORA, CFTables, Prior


@dataclass
class Cfg:
    name: str = 'dir'
    objective: str = 'dir'
    targets: str = 'feed'
    loss: str = 'softmax'
    d: int = 24
    hidden: int = 256
    window: int = 8
    min_count: int = 5
    max_items: int = 0
    batch: int = 8192
    n_unif: int = 4096
    n_neg: int = 10
    alpha: float = -0.5
    subsample: float = 1e-5
    tau0: float = 0.07
    lr_dense: float = 2e-3
    lr_rows: float = 0.1
    l2_rows: float = 1.0
    epochs: str = '4,3,3,3'
    tie: bool = False
    eval_frac: float = 0.005
    seed: int = 0


class PriorNet(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.cat = nn.Embedding(64, CAT_DIM)
        self.l1, self.l2 = nn.Linear(128 + CAT_DIM, hidden), nn.Linear(hidden, d)
        nn.init.normal_(self.cat.weight, std=0.1)

    def forward(self, x: torch.Tensor, cat: torch.Tensor) -> torch.Tensor:
        return self.l2(F.gelu(self.l1(torch.cat([x, self.cat(cat.long().clamp(0, 63))], -1))))

    def export(self) -> dict:
        return dict(
            cat=self.cat.weight.detach().clone(),
            W1=self.l1.weight.detach().T.contiguous(),
            b1=self.l1.bias.detach().clone(),
            W2=self.l2.weight.detach().T.contiguous(),
            b2=self.l2.bias.detach().clone(),
        )


class Rows:
    def __init__(self, n: int, d: int, dev, lr: float, lam: float):
        self.w = torch.zeros((n, d), device=dev)
        self.g2 = torch.zeros(n, device=dev)
        self.lr, self.lam = lr, lam

    @torch.no_grad()
    def step(self, rows: torch.Tensor, grad: torch.Tensor, count: torch.Tensor, positive: torch.Tensor | None = None):
        u, inv = torch.unique(rows, return_inverse=True)
        g = torch.zeros((len(u), grad.shape[1]), device=grad.device).index_add_(0, inv, grad.float())
        pos_u = torch.zeros(len(u), dtype=torch.bool, device=grad.device)
        pos_u[inv if positive is None else inv[positive]] = True
        g = g + ((self.lam / count[u].float().clamp_min(1.0)) * pos_u.float())[:, None] * self.w[u]
        self.g2[u] += (g * g).mean(1)
        self.w[u] -= self.lr * g / (self.g2[u].sqrt()[:, None] + 1e-8)


class Model(nn.Module):
    def __init__(self, cfg: Cfg, n_vocab: int, dev):
        super().__init__()
        self.cfg = cfg
        self.gU, self.gV = PriorNet(cfg.d, cfg.hidden), PriorNet(cfg.d, cfg.hidden)
        self.rel_t, self.rel_s = nn.Embedding(16, cfg.d), nn.Embedding(40, cfg.d)
        nn.init.zeros_(self.rel_t.weight)
        nn.init.zeros_(self.rel_s.weight)
        self.log_tau = nn.Parameter(torch.tensor(math.log(cfg.tau0)))
        if cfg.tie:
            self.gV = self.gU
        self.to(dev)
        self.dU = Rows(n_vocab, cfg.d, dev, cfg.lr_rows, cfg.l2_rows)
        self.dV = self.dU if cfg.tie else Rows(n_vocab, cfg.d, dev, cfg.lr_rows, cfg.l2_rows)

    def tau(self) -> torch.Tensor:
        return self.log_tau.exp().clamp(0.01, 1.0)


class GPUCorpus:
    def __init__(self, h: C.Histories, feeds: np.ndarray, vocab: C.Vocab, dev):
        pos, off = C.sequences(h, feeds)
        n = np.diff(off)
        self.n_seq, self.n = len(feeds), len(pos)
        assert len(pos) < 2**31 - 1, 'int32 event positions'
        t = lambda a, dt: torch.from_numpy(np.ascontiguousarray(a).astype(dt)).to(dev)
        self.item = t(h.item[pos], np.int32)
        self.typ, self.src, self.cat = t(h.typ[pos], np.uint8), t(h.src[pos], np.uint8), t(h.cat[pos], np.uint8)
        self.eidx = t(h.eidx[pos], np.int32)
        row, ok = vocab.index(h.item[pos].astype(np.int64))
        self.vrow = t(np.where(ok, row, -1), np.int32)
        self.start = t(np.repeat(off[:-1], n), np.int32)
        self.end = t(np.repeat(off[1:], n), np.int32)
        self.seq = t(np.repeat(np.arange(len(feeds)), n), np.int32)


def unit_content(E: torch.Tensor, eidx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ok = eidx >= 0
    x = E[eidx.clamp_min(0)].float()
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return x * ok.unsqueeze(-1), ok


class Trainer:
    def __init__(self, cfg: Cfg, h: C.Histories, vocab: C.Vocab, E: torch.Tensor, dev, log=print):
        self.cfg, self.h, self.vocab, self.E, self.dev, self.log = cfg, h, vocab, E, dev, log
        torch.manual_seed(cfg.seed)
        self.gen = torch.Generator(device=dev).manual_seed(cfg.seed + 1)
        self.model = Model(cfg, len(vocab.items), dev)
        self.opt = torch.optim.Adam([p for p in self.model.parameters()], lr=cfg.lr_dense)
        cr = C.item_content_rows(h, vocab)
        self.v_eidx = torch.from_numpy(cr).to(dev)
        vcat = np.zeros(len(vocab.items), np.uint8)
        u, first = np.unique(h.item.astype(np.int64), return_index=True)
        i, hit = vocab.index(u)
        vcat[i[hit]] = h.cat[first[hit]]
        self.v_cat = torch.from_numpy(vcat).to(dev)
        self.count = torch.from_numpy(vocab.count.astype(np.int64)).to(dev)
        self.exports: dict[int, dict] = {}

    def vec(
        self,
        role: str,
        item_row: torch.Tensor,
        eidx: torch.Tensor,
        cat: torch.Tensor,
        c: int,
        typ: torch.Tensor | None = None,
        src: torch.Tensor | None = None,
    ):
        m = self.model
        g, rows_t = (m.gU, m.dU) if role == 'U' else (m.gV, m.dV)
        item_row, eidx = item_row.long(), eidx.long()
        x, _ = unit_content(self.E, eidx)
        v = g(x, cat)
        warm = (item_row >= 0) & (self.count[c, item_row.clamp_min(0)] >= self.cfg.min_count)
        r = item_row.clamp_min(0)
        dl = rows_t.w[r].clone().requires_grad_(True)
        v = v + dl * warm.unsqueeze(-1)
        if typ is not None:
            v = v + m.rel_t(typ.long().clamp(0, 15)) + m.rel_s(src.long().clamp(0, 39))
        return v, (r, warm, dl)

    def target_mask(self, cp: GPUCorpus) -> torch.Tensor:
        ok = cp.item > 0
        if self.cfg.targets == 'feed':
            ok &= (cp.typ == C.FEED_CLICK[0]) & (cp.src == C.FEED_CLICK[1])
        return ok

    def target_stats(self, cp: GPUCorpus) -> dict:
        cfg = self.cfg
        tm = self.target_mask(cp)
        it = cp.item[tm]
        _, inv, k = torch.unique(it, return_inverse=True, return_counts=True)
        kf = k[inv].float()
        keep_t = (
            torch.clamp(torch.sqrt(cfg.subsample / (kf / len(it))) + cfg.subsample / (kf / len(it)), max=1.0)
            if cfg.subsample > 0
            else torch.ones_like(kf)
        )
        share = kf * keep_t / keep_t.sum().clamp_min(1.0)
        keep = torch.zeros(cp.n, device=self.dev)
        keep[tm] = keep_t
        lp = torch.full((cp.n,), -60.0, device=self.dev)
        lp[tm] = torch.log(share.clamp_min(1e-30))
        p_row = torch.zeros(len(self.vocab.items), device=self.dev)
        r = cp.vrow[tm].long()
        p_row[r[r >= 0]] = share[r >= 0]
        return dict(mask=tm, keep=keep, lp=lp, p_row=p_row)

    def targets(self, cp: GPUCorpus, st: dict, train_seq: torch.Tensor) -> torch.Tensor:
        """positions of the target events of one pass (subsampled), shuffled"""
        pos = torch.nonzero(st['mask'] & train_seq[cp.seq.long()]).squeeze(1)
        if self.cfg.subsample > 0:
            pos = pos[torch.rand(len(pos), device=self.dev, generator=self.gen) < st['keep'][pos]]
        return pos[torch.randperm(len(pos), device=self.dev, generator=self.gen)]

    def sources(self, cp: GPUCorpus, tgt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        W = self.cfg.window
        d = torch.randint(1, W + 1, tgt.shape, device=self.dev, generator=self.gen)
        if self.cfg.objective == 'sym':
            d = d * (torch.randint(0, 2, tgt.shape, device=self.dev, generator=self.gen) * 2 - 1)
        s = tgt + d
        ok = (s >= cp.start[tgt]) & (s < cp.end[tgt])
        s = s.clamp(0, cp.n - 1)
        ok &= (cp.item[s] > 0) & (cp.item[s] != cp.item[tgt])
        return s, ok

    def neg_dist(self, c: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(probabilities over vocabulary rows ~ count^alpha among warm rows, their float64 CDF for sampling)"""
        cnt = self.count[c].float()
        w = torch.where(cnt >= self.cfg.min_count, cnt.clamp_min(1.0) ** self.cfg.alpha, torch.zeros_like(cnt))
        q = w / w.sum().clamp_min(1e-12)
        return q, torch.cumsum(q.double(), 0)

    def draw(self, cdf: torch.Tensor, n: int, gen: torch.Generator | None = None) -> torch.Tensor:
        u = torch.rand(n, dtype=torch.float64, device=cdf.device, generator=gen or self.gen).clamp_min(1e-12) * cdf[-1]
        return torch.searchsorted(cdf, u).clamp_max(len(cdf) - 1)

    def step(self, cp: GPUCorpus, c: int, tgt: torch.Tensor, qn: torch.Tensor, cdf: torch.Tensor, st: dict) -> dict:
        cfg, m = self.cfg, self.model
        s, ok = self.sources(cp, tgt)
        tgt, s = tgt[ok], s[ok]
        if len(tgt) < 2:
            return {}
        vs, ds = self.vec('U', cp.vrow[s], cp.eidx[s], cp.cat[s], c, cp.typ[s], cp.src[s])
        vt, dt = self.vec('V', cp.vrow[tgt], cp.eidx[tgt], cp.cat[tgt], c)
        zs, zt = F.normalize(vs, dim=-1), F.normalize(vt, dim=-1)
        extra = []
        if cfg.loss == 'softmax':
            nu = self.draw(cdf, cfg.n_unif)
            vu, du = self.vec('V', nu, self.v_eidx[nu], self.v_cat[nu], c)
            zu = F.normalize(vu, dim=-1)
            extra = [du]
            B, U = len(tgt), cfg.n_unif

            qb = st['lp'][tgt].exp()
            r_t = cp.vrow[tgt].long()
            qu_t = torch.where(r_t >= 0, qn[r_t.clamp_min(0)], torch.zeros_like(qb))
            q_b = (B * qb + U * qu_t) / (B + U)
            q_u = (B * st['p_row'][nu] + U * qn[nu]) / (B + U)
            logits = torch.cat([zs @ zt.T, zs @ zu.T], 1) / m.tau()
            logits = logits - torch.log(torch.cat([q_b, q_u]).clamp_min(1e-12))[None]
            same = torch.cat(
                [cp.item[tgt][None, :] == cp.item[tgt][:, None], (r_t[:, None] == nu[None, :]) & (r_t[:, None] >= 0)], 1
            )
            eye = torch.zeros_like(same)
            eye[:, :B] = torch.eye(B, dtype=torch.bool, device=self.dev)
            logits = logits.masked_fill(same & ~eye, float('-inf'))
            loss = F.cross_entropy(logits, torch.arange(B, device=self.dev))
            acc = float((logits.argmax(1) == torch.arange(B, device=self.dev)).float().mean())
        else:
            B = len(tgt)
            nn_ = self.draw(cdf, B * cfg.n_neg)
            vn, dn = self.vec('V', nn_, self.v_eidx[nn_], self.v_cat[nn_], c)
            zn = F.normalize(vn, dim=-1).view(B, cfg.n_neg, -1)
            extra = [dn]
            pos = (zs * zt).sum(-1) / m.tau()
            neg = torch.einsum('bd,bkd->bk', zs, zn) / m.tau()
            neg = neg.masked_fill(nn_.view(B, -1) == cp.vrow[tgt].long()[:, None], float('-inf'))
            loss = F.softplus(-pos).mean() + F.softplus(neg).sum(1).mean()
            acc = float((pos[:, None] > neg).float().mean())
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        per_tab = {}
        for (rows, warm, dl), tab, positive in [(ds, m.dU, True), (dt, m.dV, True)] + [(e, m.dV, False) for e in extra]:
            if dl.grad is not None and bool(warm.any()):
                per_tab.setdefault(id(tab), (tab, []))[1].append((rows[warm], dl.grad[warm], positive))
        for tab, parts in per_tab.values():
            rows = torch.cat([p[0] for p in parts])
            grad = torch.cat([p[1] for p in parts])
            pos = torch.cat([torch.full((len(p[0]),), p[2], dtype=torch.bool, device=self.dev) for p in parts])
            tab.step(rows, grad, self.count[c], pos)
        self.opt.step()
        return dict(loss=float(loss.detach()), acc=acc, tau=float(m.tau().detach()), pairs=len(tgt))

    @torch.no_grad()
    def evaluate(self, cp: GPUCorpus, c: int, eval_seq: torch.Tensor, n: int = 20000) -> dict:
        ok = (cp.item > 0) & eval_seq[cp.seq.long()]
        if self.cfg.targets == 'feed':
            ok &= (cp.typ == C.FEED_CLICK[0]) & (cp.src == C.FEED_CLICK[1])
        pos = torch.nonzero(ok).squeeze(1)
        if len(pos) == 0:
            return {}
        g = torch.Generator(device=self.dev).manual_seed(7)
        pos = pos[torch.randperm(len(pos), device=self.dev, generator=g)[:n]]
        s, okk = self.sources(cp, pos)
        pos, s = pos[okk], s[okk]
        vs, _ = self.vec('U', cp.vrow[s], cp.eidx[s], cp.cat[s], c, cp.typ[s], cp.src[s])
        vt, _ = self.vec('V', cp.vrow[pos], cp.eidx[pos], cp.cat[pos], c)
        cnt = self.count[c].float()
        p = torch.where(cnt >= self.cfg.min_count, cnt, torch.zeros_like(cnt))
        neg = self.draw(torch.cumsum((p / p.sum().clamp_min(1e-12)).double(), 0), 1000, g)
        vn, _ = self.vec('V', neg, self.v_eidx[neg], self.v_cat[neg], c)
        zs, zt, zn = F.normalize(vs, dim=-1), F.normalize(vt, dim=-1), F.normalize(vn, dim=-1)
        sp = (zs * zt).sum(-1, keepdim=True)
        rank = 1 + (zs @ zn.T > sp).float().sum(1)
        vr = cp.vrow[pos].long()
        warm = (vr >= 0) & (self.count[c, vr.clamp_min(0)] >= self.cfg.min_count)
        mrr = 1.0 / rank
        return dict(
            mrr=float(mrr.mean()),
            mrr_warm=float(mrr[warm].mean()) if bool(warm.any()) else float('nan'),
            mrr_cold=float(mrr[~warm].mean()) if bool((~warm).any()) else float('nan'),
            n=int(len(pos)),
        )

    def export(self, c: int):
        m = self.model
        self.exports[c] = dict(
            pU=m.gU.export(),
            pV=m.gV.export(),
            dU=m.dU.w.detach().half().cpu().clone(),
            dV=None if self.cfg.tie else m.dV.w.detach().half().cpu().clone(),
            rel_t=m.rel_t.weight.detach().cpu().clone(),
            rel_s=m.rel_s.weight.detach().cpu().clone(),
        )

    def fit_corpus(self, c: int, epochs: float):
        cfg = self.cfg
        feeds = C.corpus_feeds(self.h.user_id, self.h.ts, self.h.day, C.CORPORA[c])
        cp = GPUCorpus(self.h, feeds, self.vocab, self.dev)
        rng = np.random.default_rng(cfg.seed * 31 + c)
        ev = torch.from_numpy(rng.random(cp.n_seq) < cfg.eval_frac).to(self.dev)
        tr = ~ev
        qn, cdf = self.neg_dist(c)
        st = self.target_stats(cp)
        self.log(
            f'[{cfg.name}] corpus {c}: {cp.n_seq} sequences, {cp.n} events, targets {int(st["mask"].sum())} '
            f'(expected after subsampling {float(st["keep"].sum()):.0f}), '
            f'warm vocabulary {int((self.count[c] >= cfg.min_count).sum())}'
        )
        steps_done, t0 = 0, time.time()
        n_pass = math.ceil(epochs)
        total = None
        for e in range(n_pass):
            tg = self.targets(cp, st, tr)
            if e == n_pass - 1 and epochs < n_pass:
                tg = tg[: int(len(tg) * (epochs - e))]
            nb = len(tg) // cfg.batch
            total = total or nb * n_pass
            agg = {}
            for b in range(nb):
                lr_scale = 0.5 * (1 + math.cos(math.pi * min(1.0, steps_done / max(total, 1))))
                for g in self.opt.param_groups:
                    g['lr'] = cfg.lr_dense * max(lr_scale, 0.05)
                self.model.dU.lr = self.model.dV.lr = cfg.lr_rows * max(lr_scale, 0.05)
                r = self.step(cp, c, tg[b * cfg.batch : (b + 1) * cfg.batch], qn, cdf, st)
                steps_done += 1
                for k_, v_ in r.items():
                    agg[k_] = agg.get(k_, 0.0) + v_
                if (b + 1) % 2000 == 0:
                    self.log(
                        f'[{cfg.name}] c{c} pass {e + 1} step {b + 1}/{nb}: '
                        + ' '.join(f'{k_} {v_ / 2000:.4f}' for k_, v_ in agg.items())
                        + f' ({time.time() - t0:.0f}s)'
                    )
                    agg = {}
            self.log(f'[{cfg.name}] c{c} pass {e + 1} done ({time.time() - t0:.0f}s); eval {self.evaluate(cp, c, ev)}')
        self.export(c)
        del cp
        if self.dev.type == 'cuda':
            torch.cuda.empty_cache()

    def fit(self):
        eps = [float(x) for x in self.cfg.epochs.split(',')]
        assert len(eps) == 4
        for c in (1, 2, 3, 4):
            self.fit_corpus(c, eps[c - 1])

    def tables(self) -> CFTables:
        """stack the exports (row 0 = zeros), rotate corpora 1..3 into the frame of corpus 4"""
        d, N = self.cfg.d, len(self.vocab.items)
        ex = self.exports
        z = lambda shape, dt=torch.float32: torch.zeros(shape, dtype=dt)
        tie = self.cfg.tie
        dU = z((N_CORPORA - 1, N, d), torch.float16)
        dV = dU if tie else z((N_CORPORA - 1, N, d), torch.float16)
        stack = lambda role, key: torch.stack(
            [ex[c][role][key] if c in ex else torch.zeros_like(ex[4][role][key]) for c in range(N_CORPORA)]
        )
        pU = Prior(**{k: stack('pU', k) for k in ('cat', 'W1', 'b1', 'W2', 'b2')})
        pV = pU if tie else Prior(**{k: stack('pV', k) for k in ('cat', 'W1', 'b1', 'W2', 'b2')})
        rel_t = torch.stack([ex[c]['rel_t'] if c in ex else torch.zeros(16, d) for c in range(N_CORPORA)])
        rel_s = torch.stack([ex[c]['rel_s'] if c in ex else torch.zeros(40, d) for c in range(N_CORPORA)])
        for c in ex:
            dU[c - 1] = ex[c]['dU']
            if not tie:
                dV[c - 1] = ex[c]['dV']
        T = CFTables(
            torch.from_numpy(self.vocab.items.astype(np.int64)),
            torch.from_numpy(self.vocab.count.astype(np.int32)),
            dU,
            dV,
            pU,
            pV,
            rel_t,
            rel_s,
            self.cfg.min_count,
            None,
            self.cfg.name,
        )
        T.rot = procrustes(T, self.E.cpu(), self.v_eidx.cpu(), self.v_cat.cpu())
        return T


@torch.no_grad()
def item_vectors(
    T: CFTables, c: int, rows: torch.Tensor, E: torch.Tensor, eidx: torch.Tensor, cat: torch.Tensor, role: str
) -> torch.Tensor:
    x, _ = unit_content(E, eidx)
    p = T.pU if role == 'U' else T.pV
    cid = torch.full((1,), c, dtype=torch.long)
    v = p(x[None], cat[None], cid)[0]
    warm = T.count[c, rows] >= T.min_count
    dl = (T.dU if role == 'U' else T.dV)[c - 1, rows].float()
    return v + dl * warm[:, None]


@torch.no_grad()
def procrustes(
    T: CFTables, E: torch.Tensor, v_eidx: torch.Tensor, v_cat: torch.Tensor, n: int = 200_000, seed: int = 0
) -> torch.Tensor:
    d = T.d
    rot = torch.eye(d).expand(N_CORPORA, d, d).clone()
    g = torch.Generator().manual_seed(seed)
    for c in (1, 2, 3):
        both = torch.nonzero((T.count[c] >= T.min_count) & (T.count[4] >= T.min_count)).squeeze(1)
        if len(both) < 2 * d:
            continue
        both = both[torch.randperm(len(both), generator=g)[:n]]
        X = torch.cat(
            [F.normalize(item_vectors(T, c, both, E, v_eidx[both], v_cat[both], r), dim=-1) for r in ('U', 'V')]
        )
        Y = torch.cat(
            [F.normalize(item_vectors(T, 4, both, E, v_eidx[both], v_cat[both], r), dim=-1) for r in ('U', 'V')]
        )
        u, _, vh = torch.linalg.svd(X.T @ Y)
        rot[c] = u @ vh
    return rot


PRESETS = {
    'dir': dict(objective='dir', targets='feed', loss='softmax', window=8),
    'sym': dict(objective='sym', targets='all', loss='sgns', window=5, alpha=-0.5, n_neg=10, batch=65536, tie=True),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--store', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--preset', default='dir', choices=sorted(PRESETS))
    ap.add_argument('--tags', default='')
    ap.add_argument('--device', default='cuda')
    for k, v in asdict(Cfg()).items():
        typ = (lambda x: x.lower() in ('1', 'true', 'yes')) if isinstance(v, bool) else type(v)
        ap.add_argument(f'--{k.replace("_", "-")}', type=typ, default=None)
    a = ap.parse_args()
    cfg = Cfg(
        **{
            **asdict(Cfg()),
            'name': a.preset,
            **PRESETS[a.preset],
            **{k: getattr(a, k) for k in asdict(Cfg()) if getattr(a, k, None) is not None},
        }
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / f'embed_{cfg.name}.log', 'a')
    t0 = time.time()

    def log(*x):
        s = f'[{time.time() - t0:7.0f}s] ' + ' '.join(str(y) for y in x)
        print(s, flush=True)
        logf.write(s + '\n')
        logf.flush()

    log('config', json.dumps(asdict(cfg)))
    dev = torch.device(a.device)
    tags = a.tags.split(',') if a.tags else C.train_tags()
    h = C.Histories.load(a.store, tags)
    log(f'histories: {h.nf} feeds, {len(h.item)} events')
    vpath = out / f'vocab_m{cfg.min_count}_x{cfg.max_items}_{len(tags)}.npz'
    if vpath.exists():
        vocab = C.Vocab.load(vpath)
    else:
        vocab, info = C.build_vocab(h, cfg.min_count, cfg.max_items, log=log)
        vocab.save(vpath)
    log(f'vocabulary: {len(vocab.items)} items (min count {cfg.min_count})')
    d = Path(a.data) / 'train' / 'item_embeddings'
    shape = tuple(json.loads((d / 'data.meta').read_text())['shape'])
    E = torch.from_numpy(np.array(np.memmap(d / 'data.memmap', dtype=np.int8, mode='r', shape=shape))).to(dev)
    tr = Trainer(cfg, h, vocab, E, dev, log)
    tr.fit()
    T = tr.tables()
    tmp = out / f'cf_{cfg.name}.pt.tmp'
    torch.save(T.state(), tmp)
    os.replace(tmp, out / f'cf_{cfg.name}.pt')
    log(
        f'saved {out / f"cf_{cfg.name}.pt"}; rotations (deviation from identity): '
        + ' '.join(f'c{c} {float((T.rot[c] - torch.eye(cfg.d)).norm()):.3f}' for c in range(1, 4))
    )


if __name__ == '__main__':
    main()
