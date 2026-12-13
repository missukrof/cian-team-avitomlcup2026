from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import corpus as C


class Audience:
    def __init__(
        self,
        items: torch.Tensor,
        cnt: torch.Tensor,
        mean: torch.Tensor,
        P: torch.Tensor,
        mu: torch.Tensor,
        amin: int,
        period: dict | None = None,
    ):
        self.items, self.cnt, self.mean, self.P, self.mu, self.amin, self.period = (
            items,
            cnt,
            mean,
            P,
            mu,
            int(amin),
            period,
        )

    def state(self) -> dict:
        per = (
            None if self.period is None else {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in self.period.items()}
        )
        return dict(
            items=self.items.cpu(),
            cnt=self.cnt.cpu(),
            mean=self.mean.half().cpu(),
            P=self.P.cpu(),
            mu=self.mu.cpu(),
            amin=self.amin,
            period=per,
        )

    @classmethod
    def from_state(cls, st: dict, dev='cpu') -> 'Audience':
        per = st.get('period')
        per = None if per is None else {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in per.items()}
        return cls(
            st['items'].to(dev),
            st['cnt'].to(dev),
            st['mean'].to(dev),
            st['P'].to(dev),
            st['mu'].to(dev),
            st['amin'],
            per,
        )

    def nbytes(self) -> int:
        own = sum(int(t.numel() * t.element_size()) for t in (self.items, self.cnt, self.mean))
        return own + (
            sum(int(v.numel() * v.element_size()) for v in self.period.values() if torch.is_tensor(v))
            if self.period
            else 0
        )

    def project(self, uemb: torch.Tensor) -> torch.Tensor:
        u = uemb.float()
        u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        z = (u - self.mu) @ self.P
        return z / z.norm(dim=-1, keepdim=True).clamp_min(1e-6) * (uemb.float().abs().sum(-1, keepdim=True) > 0)

    def lookup(self, ids: torch.Tensor, cid: torch.Tensor, sid: torch.Tensor | None = None):
        N = len(self.items)
        r = torch.searchsorted(self.items, ids.long().clamp_min(0)).clamp_max(max(N - 1, 0))
        hit = (self.items[r] == ids.long()) & (ids > 0) & (cid[:, None] > 0)
        nb = (self.cnt[cid[:, None].expand_as(r), r] * hit).float()
        sb = self.mean[(cid[:, None] - 1).clamp_min(0).expand_as(r), r].float() * nb.unsqueeze(-1)
        npr = torch.zeros_like(nb)
        sp = torch.zeros_like(sb)
        ok_p = torch.zeros_like(hit)
        if self.period is not None and sid is not None and len(self.period['keys']):
            P = self.period
            q = (sid[:, None].long() << 56) | ids.long().clamp_min(0)
            j = torch.searchsorted(P['keys'], q).clamp_max(len(P['keys']) - 1)
            hp = (P['keys'][j] == q) & (ids > 0) & (sid[:, None] > 0)
            npr = (P['n'][j] * hp).float()
            sp = P['mean'][j].float() * npr.unsqueeze(-1)
            ok_p = npr >= P['amin']
        n = nb + npr
        ok = (n >= self.amin) | ok_p
        v = torch.nn.functional.normalize(sb + sp, dim=-1) * ok.unsqueeze(-1)
        return v, ok, torch.log1p(n) * ok, npr * ok


@torch.no_grad()
def audience_inputs(
    b: dict,
    au: Audience,
    cid: torch.Tensor,
    twin_ids: torch.Tensor | None = None,
    drop: torch.Tensor | None = None,
    sid: torch.Tensor | None = None,
) -> dict:
    cm = b['cm']
    v, ok, ln, npr = au.lookup(b['citem'], cid, sid)
    if drop is not None:
        keep = ~drop
        ok, v, ln, npr = ok & keep, v * keep.unsqueeze(-1), ln * keep, npr * keep
    used_twin = torch.zeros_like(ok)
    if twin_ids is not None:
        vt, okt, lnt, nprt = au.lookup(twin_ids, cid, sid)
        used_twin = ~ok & okt
        v = torch.where(used_twin.unsqueeze(-1), vt, v)
        ln = torch.where(used_twin, lnt, ln)
        npr = torch.where(used_twin, nprt, npr)
        ok = ok | used_twin
    u = au.project(b['uemb'])
    cs = (v * u[:, None]).sum(-1) * ok
    mf = cm.float()
    okf = (ok & cm).float()
    mu = (cs * okf).sum(1, keepdim=True) / okf.sum(1, keepdim=True).clamp_min(1)
    cols = [cs, ok.float(), used_twin.float(), ln, (cs - mu) * okf]
    names = ['aud_cos', 'aud_on', 'aud_twin', 'aud_logn', 'aud_cos_dev']
    if au.period is not None:
        cols.append(torch.log1p(npr))
        names.append('aud_period_logn')
    X = torch.stack(cols, -1) * mf.unsqueeze(-1)
    return dict(X=X, names=names)


def pca(U: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    u = U.astype(np.float32)
    u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6)
    u = u[np.abs(U).sum(1) > 0]
    mu = u.mean(0)
    _, _, vt = np.linalg.svd(u - mu, full_matrices=False)
    return vt[:k].T.astype(np.float32), mu.astype(np.float32)


def _projected(uemb_rows: np.ndarray, Pt: torch.Tensor, mut: torch.Tensor, dev) -> torch.Tensor:
    U = torch.from_numpy(uemb_rows.astype(np.float32)).to(dev)
    nz = U.abs().sum(-1, keepdim=True) > 0
    U = U / U.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    Z = (U - mut) @ Pt
    return Z / Z.norm(dim=-1, keepdim=True).clamp_min(1e-6) * nz


def _user_item_pairs(h: C.Histories, feeds: np.ndarray, dev) -> torch.Tensor:
    """unique (sequence index << 28 | item) of the given snapshots: each user counts once per item"""
    pos, off = C.sequences(h, feeds)
    seq = torch.from_numpy(np.repeat(np.arange(len(feeds)), np.diff(off))).to(dev)
    it = torch.from_numpy(h.item[pos].astype(np.int64)).to(dev)
    ok = it > 0
    return torch.unique(seq[ok] * (1 << 28) + it[ok])


def _sums(pair: torch.Tensor, Z: torch.Tensor, items: torch.Tensor, k: int, dev) -> tuple[torch.Tensor, torch.Tensor]:
    """per item of `items` (sorted): number of users and the sum of their projected vectors"""
    N = len(items)
    it, sq = pair & ((1 << 28) - 1), pair >> 28
    r = torch.searchsorted(items, it).clamp_max(max(N - 1, 0))
    m = items[r] == it
    rm, sm = r[m], sq[m]
    acc = torch.zeros((N, k), device=dev)
    for a0 in range(0, len(rm), 50_000_000):
        acc.index_add_(0, rm[a0 : a0 + 50_000_000], Z[sm[a0 : a0 + 50_000_000]])
    n = torch.bincount(rm, minlength=N)
    return n, acc


@torch.no_grad()
def build(
    h: C.Histories,
    uemb: np.ndarray,
    k: int,
    amin: int,
    dev,
    log=print,
    seed: int = 0,
    slices: dict | None = None,
    amin_period: int = 3,
) -> Audience:
    rng = np.random.default_rng(seed)
    samp = rng.choice(h.nf, min(h.nf, 500_000), replace=False)
    P, mu = pca(uemb[samp], k)
    Pt, mut = torch.from_numpy(P).to(dev), torch.from_numpy(mu).to(dev)
    pairs = {}
    for c, cut in C.CORPORA.items():
        f = C.corpus_feeds(h.user_id, h.ts, h.day, cut)
        pairs[c] = (f, _user_item_pairs(h, f, dev))
        log(f'audience corpus {c}: {len(f)} users, {len(pairs[c][1])} (user, item) pairs')
    cnts = {c: torch.unique(pr & ((1 << 28) - 1), return_counts=True) for c, (_, pr) in pairs.items()}
    items = torch.unique(torch.cat([u[n >= amin] for u, n in cnts.values()]))
    N = len(items)
    cnt = torch.zeros((5, N), dtype=torch.int32, device=dev)
    mean = torch.zeros((4, N, k), dtype=torch.float16, device=dev)
    for c, (f, pr) in pairs.items():
        n, acc = _sums(pr, _projected(uemb[f], Pt, mut, dev), items, k, dev)
        cnt[c] = n.to(torch.int32)
        mean[c - 1] = (acc / n.clamp_min(1).unsqueeze(-1)).half()
        log(f'audience corpus {c}: profiles for {int((cnt[c] >= amin).sum())} items')
    period = None
    if slices:
        K_, N_, M_ = [], [], []
        for sid_, (hh, ue, f) in sorted(slices.items()):
            pr = _user_item_pairs(hh, f, dev)
            u = torch.unique(pr & ((1 << 28) - 1))
            n, acc = _sums(pr, _projected(ue[f], Pt, mut, dev), u, k, dev)
            K_.append((sid_ << 56) | u)
            N_.append(n.to(torch.int32))
            M_.append((acc / n.clamp_min(1).unsqueeze(-1)).half())
            log(
                f'audience period slice {sid_}: {len(f)} users, {len(u)} items, >= {amin_period} users: {int((n >= amin_period).sum())}'
            )
        kk = torch.cat(K_)
        o = torch.argsort(kk)
        period = dict(keys=kk[o], n=torch.cat(N_)[o], mean=torch.cat(M_)[o], amin=int(amin_period))
    return Audience(items, cnt, mean, Pt, mut, amin, period)


def load_uemb(store: str | Path, tags: list[str]) -> np.ndarray:
    return np.concatenate([np.load(Path(store) / t / 'feeds.npz')['uemb'] for t in tags])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--store', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tags', default='')
    ap.add_argument('--k', type=int, default=32)
    ap.add_argument('--amin', type=int, default=10)
    ap.add_argument('--device', default='cuda')
    ap.add_argument(
        '--amin-period', type=int, default=3, help='users needed in a period slice alone (new items of the test period)'
    )
    ap.add_argument('--no-period', action='store_true', help='skip the period slices (transductive channel)')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda *x: print(f'[{time.time() - t0:7.0f}s]', *x, flush=True)
    tags = a.tags.split(',') if a.tags else C.train_tags()
    h = C.Histories.load(a.store, tags, with_eidx=False)
    ue = load_uemb(a.store, tags)
    slices = None
    if not a.no_period:
        hvt = C.merge(
            C.Histories.load(a.store, ['val'], with_eidx=False), C.Histories.load(a.store, ['test'], with_eidx=False)
        )
        uvt = load_uemb(a.store, ['val', 'test'])
        slices = {4: (hvt, uvt, C.period_test(hvt))}
        slices.update({c: (h, ue, f) for c, f in C.donor_slices(h, len(slices[4][2])).items()})
    au = build(h, ue, a.k, a.amin, torch.device(a.device), log=log, slices=slices, amin_period=a.amin_period)
    tmp = out / 'audience.pt.tmp'
    torch.save(au.state(), tmp)
    os.replace(tmp, out / 'audience.pt')
    log(f'saved {out / "audience.pt"}: {len(au.items)} items, {au.nbytes() / 2**30:.2f} GiB')


if __name__ == '__main__':
    main()
