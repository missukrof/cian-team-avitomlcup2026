from __future__ import annotations

import numpy as np
import torch

from .data import DAY0, LAST_DAY, Split, Tables


CORPORA = {1: DAY0 + 2, 2: DAY0 + 6, 3: DAY0 + 9, 4: LAST_DAY + 1}

REGIME = {'fresh': 4, 'k4': 3, 'k7': 2}


def corpus_of_day(day: torch.Tensor, coin: torch.Tensor) -> torch.Tensor:
    c = torch.zeros_like(day)
    c = torch.where(day > CORPORA[1], torch.ones_like(c), c)
    c = torch.where(day > CORPORA[2], torch.full_like(c, 2), c)
    c = torch.where((day > CORPORA[3]) & coin, torch.full_like(c, 3), c)
    return c


def older_corpus(top: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return torch.where(top > 0, 1 + (u * top.float()).long().clamp_max((top - 1).clamp_min(0)), top)


def _assign(x: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    return (x @ C.T - 0.5 * (C * C).sum(1)).argmax(1)


def _kmeans(X: torch.Tensor, k: int, iters: int, gen: torch.Generator) -> torch.Tensor:
    C = X[torch.randperm(len(X), generator=gen, device=X.device)[:k]].clone()
    for _ in range(iters):
        idx = torch.cat([_assign(X[i : i + 262144], C) for i in range(0, len(X), 262144)])
        S = torch.zeros_like(C).index_add_(0, idx, X)
        n = torch.bincount(idx, minlength=k).float()
        C = torch.where(n[:, None] > 0, S / n[:, None].clamp_min(1), C)
    return C


def fit_codebooks(
    tab: Tables, lo: int, hi: int, k1: int, k2: int, n_sample: int = 1_500_000, iters: int = 20, seed: int = 0
):
    """Two codebooks (coarse, residual) from a random sample of table rows [lo, hi)."""
    gen = torch.Generator(device=tab.E.device).manual_seed(seed)
    rows = lo + torch.randperm(hi - lo, generator=gen, device=tab.E.device)[: min(n_sample, hi - lo)]
    X, _ = tab.unit(rows)
    C1 = _kmeans(X, k1, iters, gen)
    C2 = _kmeans(X - C1[_assign(X, C1)], k2, iters, gen)
    return C1, C2


def assign_codes(tab: Tables, C1: torch.Tensor, C2: torch.Tensor, chunk: int = 1_000_000) -> torch.Tensor:
    """Cell of every table row: coarse * K2 + residual (int16 when it fits)."""
    k2 = len(C2)
    out = torch.empty(tab.n, dtype=torch.int16 if len(C1) * k2 <= 32768 else torch.int32, device=tab.E.device)
    for i in range(0, tab.n, chunk):
        x, _ = tab.unit(torch.arange(i, min(i + chunk, tab.n), device=tab.E.device))
        a = _assign(x, C1)
        out[i : i + chunk] = (a * k2 + _assign(x - C1[a], C2)).to(out.dtype)
    return out


def corpus_feeds(user_id: np.ndarray, ts: np.ndarray, day: np.ndarray, cut: int) -> np.ndarray:
    ok = np.flatnonzero(day <= cut)
    u, t = user_id[ok], ts[ok]
    o = np.lexsort((t, u))
    last = np.r_[u[o][1:] != u[o][:-1], True] if len(o) else np.zeros(0, bool)
    return np.sort(np.concatenate([ok[o][last & (u[o] != 0)], ok[u == 0]]))


@torch.no_grad()
def transition_counts(tr: Split, codes: torch.Tensor, feeds: np.ndarray, K: int, window: int, chunk: int = 200_000):
    dev = tr.device
    T = torch.zeros(K * K, dtype=torch.int32, device=dev)
    uni = torch.zeros(K, dtype=torch.int64, device=dev)
    for s in range(0, len(feeds), chunk):
        fi = torch.from_numpy(feeds[s : s + chunk]).to(dev)
        n = tr.H[fi]
        tot = int(n.sum())
        if tot == 0:
            continue
        start = torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
        seg = torch.repeat_interleave(torch.arange(len(fi), device=dev), n)
        pos = torch.repeat_interleave(tr.h_off[fi], n) + (torch.arange(tot, device=dev) - start)
        e = tr.h_eidx[pos].long()
        c = torch.where(e >= 0, codes[e.clamp_min(0)].long(), torch.full_like(e, -1))
        tg = (tr.h_typ[pos] == 1) & (tr.h_src[pos] == 1) & (c >= 0)
        uni += torch.bincount(c[tg], minlength=K)
        for d in range(1, window + 1):
            m = (seg[:-d] == seg[d:]) & tg[:-d] & (c[d:] >= 0) & (e[:-d] != e[d:])
            T += torch.bincount(c[d:][m] * K + c[:-d][m], minlength=K * K).to(torch.int32)
    return T.view(K, K), uni


def pmi_matrix(T: torch.Tensor, smooth: float) -> torch.Tensor:
    """log((T + s) / (E + s)) with E = row x column / total: shrinks to 0 where the evidence is thin."""
    T = T.float()
    E = T.sum(1, keepdim=True) * T.sum(0, keepdim=True) / T.sum().clamp_min(1.0)
    return torch.log((T + smooth) / (E + smooth))


class ClusterStats:
    def __init__(self, K: int, codes, pmi, uni, expo, items: np.ndarray):
        self.K, self.codes, self.pmi, self.uni, self.expo, self.items = K, codes, pmi, uni, expo, items

    @classmethod
    @torch.no_grad()
    def build(
        cls, tab: Tables, tr: Split, codes: torch.Tensor | None, K: int, window: int = 5, smooth: float = 5.0, log=print
    ):
        """codes = None: only the exposure counts are built (the cluster part stays empty)"""
        dev = tr.device
        if codes is None:
            K = 1
        pmi = torch.zeros((5, K * K), dtype=torch.float16, device=dev)
        uni = torch.zeros((5, K), dtype=torch.float32, device=dev)
        if codes is not None:
            counts = {}
            for cid, cut in CORPORA.items():
                feeds = corpus_feeds(tr.user_id, tr.ts, tr.day_np, cut)
                counts[cid] = transition_counts(tr, codes, feeds, K, window)
                log(
                    f'corpus {cid} (days <= {cut}): {len(feeds)} sequences, {int(counts[cid][0].sum())} transitions, '
                    f'non-empty cells {float((counts[cid][0] > 0).float().mean()):.4f}'
                )
            nmax = max(float(c[0].sum()) for c in counts.values())
            for cid, (T, u) in counts.items():
                pmi[cid] = pmi_matrix(T, smooth * max(float(T.sum()), 1.0) / max(nmax, 1.0)).flatten().to(torch.float16)
                lu = torch.log((u.float() + 1.0) / (u.sum().float() + K))
                uni[cid] = lu - lu.mean()
            del counts
        items = np.unique(tr.item)
        row_day = np.repeat(tr.day_np, tr.M_np)
        idx = np.searchsorted(items, tr.item)
        expo = torch.zeros((5, len(items) + 1), dtype=torch.uint8, device=dev)
        dd, dn = np.unique(tr.day_np, return_counts=True)
        train_days = dd[dn >= max(1, min(1000, tr.nf // 50))]
        for cid, cut in CORPORA.items():
            n = np.bincount(idx[row_day <= cut], minlength=len(items)).astype(np.float64)
            nd = max(int((train_days <= cut).sum()), 1)
            expo[cid, : len(items)] = torch.from_numpy(np.minimum(np.round(n * 12.0 / nd), 255).astype(np.uint8)).to(
                dev
            )
        return cls(K, codes, pmi, uni, expo, items)

    def item_index(self, split: Split) -> torch.Tensor:
        i = np.searchsorted(self.items, split.item)
        i = np.where(
            (i < len(self.items)) & (self.items[np.minimum(i, len(self.items) - 1)] == split.item), i, len(self.items)
        )
        return torch.from_numpy(i.astype(np.int32)).to(split.device)

    def state(self) -> dict:
        return dict(K=self.K, pmi=self.pmi.cpu(), uni=self.uni.cpu(), expo=self.expo.cpu(), items=self.items)
