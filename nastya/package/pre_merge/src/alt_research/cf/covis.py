from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import corpus as C

ID_BITS = 28
MASK = (1 << ID_BITS) - 1


def _key(c: int, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    lo, hi = torch.minimum(a, b), torch.maximum(a, b)
    return (c << 56) | (lo << ID_BITS) | hi


@torch.no_grad()
def build_corpus(
    item: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor,
    c: int,
    window: int,
    min_n: int,
    parts: int,
    chunk: int = 50_000_000,
    log=print,
    max_pairs: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_ev = len(item)
    assert int(item.max()) <= MASK, 'item ids must fit in 28 bits'
    K, W, N = [], [], []
    for p in range(parts):
        kp, wp = [], []
        for d in range(1, window + 1):
            for s in range(0, n_ev - d, chunk):
                e = min(s + chunk, n_ev - d)
                a, b = item[s:e], item[s + d : e + d]
                ok = (a > 0) & (b > 0) & (a != b) & (torch.arange(s + d, e + d, device=item.device) < end[s:e])
                k = _key(c, a[ok], b[ok])
                sel = (k % parts) == p
                kp.append(k[sel])
                wp.append(torch.full((int(sel.sum()),), 1.0 / d, device=item.device))
        k = torch.cat(kp)
        w = torch.cat(wp)
        if len(k) == 0:
            continue
        k, order = torch.sort(k)
        w = w[order]
        u, inv, cnt = torch.unique_consecutive(k, return_inverse=True, return_counts=True)
        ws = torch.zeros(len(u), device=item.device).index_add_(0, inv, w)
        keep = cnt >= min_n
        K.append(u[keep])
        W.append(ws[keep])
        N.append(cnt[keep].to(torch.int32))
        del k, w, order, inv
    if not K:
        z = torch.zeros(0, dtype=torch.int64, device=item.device)
        return z, z.float(), z.int()
    k = torch.cat(K)
    w = torch.cat(W)
    n = torch.cat(N)
    n_all = len(k)
    if max_pairs and n_all > max_pairs:
        thr = torch.kthvalue(n.float().cpu(), n_all - max_pairs + 1).values.item()
        keep = n.float() >= thr
        k, w, n = k[keep], w[keep], n[keep]
    o = torch.argsort(k)
    log(f'covis corpus {c}: {n_all} pairs with n >= {min_n}, kept {len(k)}')
    return k[o], w[o], n[o]


class Covis:
    def __init__(
        self,
        keys: torch.Tensor,
        w: torch.Tensor,
        n: torch.Tensor,
        cnt_items: torch.Tensor,
        cnt: torch.Tensor,
        window: int,
        min_n: int,
        period: 'Covis | None' = None,
    ):
        self.keys, self.w, self.n, self.cnt_items, self.cnt, self.window, self.min_n = (
            keys,
            w,
            n,
            cnt_items,
            cnt,
            window,
            min_n,
        )
        self.period = period

    def state(self) -> dict:
        return dict(
            keys=self.keys.cpu(),
            w=self.w.float().clamp_max(60000.0).half().cpu(),
            n=self.n.cpu(),
            cnt_items=self.cnt_items.cpu(),
            cnt=self.cnt.cpu(),
            window=self.window,
            min_n=self.min_n,
            period=None if self.period is None else self.period.state(),
        )

    @classmethod
    def from_state(cls, st: dict, dev='cpu') -> 'Covis':
        """n (pair occurrence counts) stays on the host: no feature reads it"""
        per = st.get('period')
        return cls(
            st['keys'].to(dev),
            st['w'].to(dev),
            st['n'],
            st['cnt_items'].to(dev),
            st['cnt'].to(dev),
            st['window'],
            st['min_n'],
            None if per is None else cls.from_state(per, dev),
        )

    def nbytes(self) -> int:
        own = sum(int(t.numel() * t.element_size()) for t in (self.keys, self.w, self.cnt_items, self.cnt))
        return own + (self.period.nbytes() if self.period is not None else 0)

    def _find(self, sorted_keys: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if len(sorted_keys) == 0:
            return torch.zeros_like(q), torch.zeros_like(q, dtype=torch.bool)
        i = torch.searchsorted(sorted_keys, q).clamp_max(len(sorted_keys) - 1)
        return i, sorted_keys[i] == q

    def pair_weight(self, a: torch.Tensor, b: torch.Tensor, cid: torch.Tensor) -> torch.Tensor:
        a, b = torch.broadcast_tensors(a.long(), b.long())
        c = torch.broadcast_to(cid.long(), a.shape)
        ok = (a > 0) & (b > 0) & (a != b) & (c > 0)
        q = _key(0, a.clamp(0, MASK), b.clamp(0, MASK)) | (c << 56)
        i, hit = self._find(self.keys, q)
        return torch.where(ok & hit, self.w[i].float(), torch.zeros((), device=a.device))

    def item_count(self, a: torch.Tensor, cid: torch.Tensor) -> torch.Tensor:
        c = torch.broadcast_to(cid.long(), a.shape)
        q = (c << 56) | a.long().clamp(0, MASK)
        i, hit = self._find(self.cnt_items, q)
        return torch.where(hit & (a > 0), self.cnt[i].float(), torch.zeros((), device=a.device))


@torch.no_grad()
def covis_inputs(
    b: dict,
    cv: Covis,
    cid: torch.Tensor,
    twin_ids: torch.Tensor | None = None,
    drop: torch.Tensor | None = None,
    sid: torch.Tensor | None = None,
) -> dict:
    cm, hm = b['cm'], b['hm']
    B, M = cm.shape
    K = hm.shape[1]
    dev = cm.device
    ci, hi = b['citem'], b['hitem']
    per = cv.period if (cv.period is not None and sid is not None) else None
    cnt_of = lambda x: cv.item_count(x, cid[:, None]) + (per.item_count(x, sid[:, None]) if per is not None else 0.0)
    cold = cnt_of(ci) == 0
    if drop is not None:
        cold = cold | drop
    tw = twin_ids if twin_ids is not None else torch.zeros_like(ci)
    use_twin = cold & (tw > 0)
    ci = torch.where(use_twin, tw, torch.where(cold, torch.zeros_like(ci), ci))
    cc = cid[:, None, None]
    pm = cm[:, :, None] & hm[:, None, :]
    wb = cv.pair_weight(ci[:, :, None], hi[:, None, :], cc) * pm
    wp = (
        per.pair_weight(ci[:, :, None], hi[:, None, :], sid[:, None, None]) * pm
        if per is not None
        else torch.zeros_like(wb)
    )
    w = wb + wp
    ncand = cnt_of(ci)
    nhist = cnt_of(hi)
    norm = w / torch.sqrt(ncand[:, :, None].clamp_min(1) * nhist[:, None, :].clamp_min(1))
    ar = torch.arange(K, device=dev)[None, None]
    dec = 0.95 ** ar.float()
    typ, src = b['htyp'][:, None, :], b['hsrc'][:, None, :]
    cols, names = [], []

    def add(name, x):
        cols.append(x.unsqueeze(-1))
        names.append(name)

    lw = torch.log1p(w)
    add('cv_sum', torch.log1p((w * dec).sum(-1)))
    add('cv_max', lw.max(-1).values)
    add('cv_n', torch.log1p((w > 0).float().sum(-1)))
    add('cv_norm', (norm * dec).sum(-1))
    add('cv_normmax', norm.max(-1).values)
    add('cv_recent8', torch.log1p(w[..., :8].sum(-1)))
    add('cv_feed', torch.log1p((w * ((typ == 1) & (src == 1)).float()).sum(-1)))
    add('cv_contact', torch.log1p((w * (typ >= 2).float()).sum(-1)))
    add('cv_any', (w.sum(-1) > 0).float())
    S = cv.pair_weight(ci[:, :, None], ci[:, None, :], cc) * (cm[:, :, None] & cm[:, None, :])
    if per is not None:
        S = S + per.pair_weight(ci[:, :, None], ci[:, None, :], sid[:, None, None]) * (cm[:, :, None] & cm[:, None, :])
    add('cv_feed_links', torch.log1p((S > 0).float().sum(-1)))
    add('cv_twin', use_twin.float())
    if cv.period is not None:
        add('cv_period_sum', torch.log1p((wp * dec).sum(-1)))
        add('cv_period_any', (wp.sum(-1) > 0).float())
    mf = cm.float()
    n = mf.sum(1, keepdim=True).clamp_min(1)
    x = cols[0].squeeze(-1)
    mu = (x * mf).sum(1, keepdim=True) / n
    sd = (((x - mu) ** 2 * mf).sum(1, keepdim=True) / n).sqrt()
    add('cv_sum_z', ((x - mu) / (sd + 1e-2)).clamp(-6, 6) * mf)
    X = torch.cat(cols, -1) * mf.unsqueeze(-1)
    return dict(X=X, names=names, ch=lw, S=torch.log1p(S), cu=torch.tanh(x))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--store', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tags', default='')
    ap.add_argument('--window', type=int, default=5)
    ap.add_argument('--min-n', type=int, default=2)
    ap.add_argument('--parts', type=int, default=16)
    ap.add_argument(
        '--max-pairs', type=int, default=150_000_000, help='per corpus; the pairs with the largest counts are kept'
    )
    ap.add_argument('--no-period', action='store_true', help='skip the period slices (transductive channel)')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda *x: print(f'[{time.time() - t0:7.0f}s]', *x, flush=True)
    dev = torch.device(a.device)
    h = C.Histories.load(a.store, a.tags.split(',') if a.tags else C.train_tags(), with_eidx=False)
    log(f'histories: {h.nf} feeds, {len(h.item)} events')
    Ks, Ws, Ns, CI, CN = [], [], [], [], []
    for c, cut in C.CORPORA.items():
        pos, off = C.sequences(h, C.corpus_feeds(h.user_id, h.ts, h.day, cut))
        nseq = np.diff(off)
        item = torch.from_numpy(h.item[pos].astype(np.int64)).to(dev)
        end = torch.from_numpy(np.repeat(off[1:], nseq).astype(np.int64)).to(dev)
        k, w, n = build_corpus(item, None, end, c, a.window, a.min_n, a.parts, log=log, max_pairs=a.max_pairs)
        Ks.append(k.cpu())
        Ws.append(w.cpu())
        Ns.append(n.cpu())
        u, cnt = torch.unique(item[item > 0], return_counts=True)
        ends = torch.unique(torch.cat([(k >> ID_BITS) & MASK, k & MASK]))
        sel = torch.isin(u, ends)
        CI.append(((c << 56) | u[sel]).cpu())
        CN.append(cnt[sel].to(torch.int32).cpu())
        del item, end
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
    keys = torch.cat(Ks)
    o = torch.argsort(keys)
    ci = torch.cat(CI)
    oc = torch.argsort(ci)
    period = None
    if not a.no_period:
        hvt = C.merge(
            C.Histories.load(a.store, ['val'], with_eidx=False), C.Histories.load(a.store, ['test'], with_eidx=False)
        )
        slices = {4: (hvt, C.period_test(hvt))}
        slices.update({c: (h, f) for c, f in C.donor_slices(h, len(slices[4][1])).items()})
        PK, PW, PN, PC, PCN = [], [], [], [], []
        for sid_, (hh, f) in sorted(slices.items()):
            pos, off = C.sequences(hh, f)
            item = torch.from_numpy(hh.item[pos].astype(np.int64)).to(dev)
            end = torch.from_numpy(np.repeat(off[1:], np.diff(off)).astype(np.int64)).to(dev)
            k, w, n = build_corpus(item, None, end, sid_, a.window, 1, 2, log=log)
            PK.append(k.cpu())
            PW.append(w.cpu())
            PN.append(n.cpu())
            u, cnt = torch.unique(item[item > 0], return_counts=True)
            PC.append(((sid_ << 56) | u).cpu())
            PCN.append(cnt.to(torch.int32).cpu())
            log(
                f'period slice {sid_} ({"val + test" if sid_ == 4 else f"donors of corpus {sid_}"}): {len(f)} snapshots, {len(pos)} events, '
                f'{len(k)} pairs'
            )
        pk = torch.cat(PK)
        po = torch.argsort(pk)
        pc = torch.cat(PC)
        pco = torch.argsort(pc)
        period = Covis(pk[po], torch.cat(PW)[po], torch.cat(PN)[po], pc[pco], torch.cat(PCN)[pco], a.window, 1)
    cv = Covis(keys[o], torch.cat(Ws)[o], torch.cat(Ns)[o], ci[oc], torch.cat(CN)[oc], a.window, a.min_n, period)
    tmp = out / 'covis.pt.tmp'
    torch.save(cv.state(), tmp)
    os.replace(tmp, out / 'covis.pt')
    log(
        f'saved {out / "covis.pt"}: {len(cv.keys)} pairs, {len(cv.cnt_items)} item counts, {cv.nbytes() / 2**30:.2f} GiB on the device'
    )


if __name__ == '__main__':
    main()
