from __future__ import annotations

import numpy as np
import torch

from .cluster import CORPORA, corpus_feeds
from .data import DAY0, Split

COV_K = 32


def _feed_of(n: torch.Tensor) -> torch.Tensor:
    return torch.repeat_interleave(torch.arange(len(n), device=n.device, dtype=torch.int32), n)


class FullStats:
    def __init__(self, d: dict):
        self.__dict__.update(d)

    def state(self) -> dict:
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in self.__dict__.items()}

    @classmethod
    def load(cls, st: dict, dev) -> 'FullStats':
        return cls({k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in st.items()})

    def index(self, split: Split) -> torch.Tensor:
        """candidate rows of a split -> rows of the item tables (unknown item -> the last, empty slot)"""
        i = np.searchsorted(self.items, split.item)
        ok = (i < len(self.items)) & (self.items[np.minimum(i, len(self.items) - 1)] == split.item)
        return torch.from_numpy(np.where(ok, i, len(self.items)).astype(np.int32)).to(split.device)

    @classmethod
    @torch.no_grad()
    def build(cls, tr: Split, other_items: list[np.ndarray], log=print, chunk: int = 40_000_000) -> 'FullStats':
        dev = tr.device
        items = np.unique(np.concatenate([np.unique(tr.item)] + [np.unique(x) for x in other_items]))
        nU = len(items)
        log(f'full statistics: universe of {nU} candidate items')
        U = torch.from_numpy(items.astype(np.int64)).to(dev)
        ui = torch.from_numpy(np.searchsorted(items, tr.item).astype(np.int64)).to(dev)
        row_day = torch.repeat_interleave(tr.day, tr.M)
        tgt = tr.c_tgt.long()
        cat = tr.c_cat.long()
        dd, dn = np.unique(tr.day_np, return_counts=True)
        full_days = dd[dn >= max(1, min(1000, tr.nf // 50))]
        Z = lambda dt: torch.zeros((5, nU + 1), dtype=dt, device=dev)
        imp, clk, first, last = Z(torch.int32), Z(torch.int32), Z(torch.int16), Z(torch.int16)
        cat_imp, cat_clk = (
            torch.zeros((5, 64), dtype=torch.int64, device=dev),
            torch.zeros((5, 64), dtype=torch.int64, device=dev),
        )
        nd = torch.ones(5, dtype=torch.float32, device=dev)
        p0 = torch.zeros(5, dtype=torch.float32, device=dev)
        days = sorted(int(x) for x in np.unique(tr.day_np))
        present = {d: torch.bincount(ui[row_day == d], minlength=nU) > 0 for d in days}
        for cid, cut in CORPORA.items():
            m = row_day <= cut
            imp[cid, :nU] = torch.bincount(ui[m], minlength=nU).clamp_max(2**31 - 1).int()
            clk[cid, :nU] = torch.bincount(ui[m], weights=tgt[m].float(), minlength=nU).round().int()
            cat_imp[cid] = torch.bincount(cat[m], minlength=64)[:64]
            cat_clk[cid] = torch.bincount(cat[m], weights=tgt[m].float(), minlength=64)[:64].round().long()
            nd[cid] = max(int((full_days <= cut).sum()), 1)
            p0[cid] = float(clk[cid].sum()) / max(float(imp[cid].sum()), 1.0)
            for d in days:
                if d > cut:
                    continue
                v = torch.tensor(d - DAY0 + 1, dtype=torch.int16, device=dev)
                pr = present[d]
                first[cid, :nU] = torch.where(pr & (first[cid, :nU] == 0), v, first[cid, :nU])
                last[cid, :nU] = torch.where(pr, v, last[cid, :nU])
        del present, row_day

        h_all, h_t1, h_ot = Z(torch.int32), Z(torch.int32), Z(torch.int32)
        nseq = torch.ones(5, dtype=torch.float32, device=dev)
        feed_of_ev = _feed_of(tr.H)
        for cid, cut in CORPORA.items():
            fe = corpus_feeds(tr.user_id, tr.ts, tr.day_np, cut)
            nseq[cid] = max(len(fe), 1)
            inc = torch.zeros(tr.nf, dtype=torch.bool, device=dev)
            inc[torch.from_numpy(fe).to(dev)] = True
            for s in range(0, tr.nh, chunk):
                sl = slice(s, min(s + chunk, tr.nh))
                keep = inc[feed_of_ev[sl].long()]
                it = tr.h_item[sl][keep].long()
                ty = tr.h_typ[sl][keep]
                j = torch.searchsorted(U, it).clamp_max(nU - 1)
                ok = U[j] == it
                j, ty = j[ok], ty[ok]
                h_all[cid, :nU] += torch.bincount(j, minlength=nU).int()
                h_t1[cid, :nU] += torch.bincount(j[ty == 1], minlength=nU).int()
                h_ot[cid, :nU] += torch.bincount(j[ty != 1], minlength=nU).int()
            log(
                f'  corpus {cid} (days <= {cut}): {len(fe)} snapshots, history hits of candidate items {int(h_all[cid].sum())}'
            )
        del feed_of_ev

        rows = torch.nonzero(tgt > 0).squeeze(1)
        feed_of_row = _feed_of(tr.M)[rows].long()
        keys, pday = [], []
        for k in range(COV_K):
            okk = tr.H[feed_of_row] > k
            r, f = rows[okk], feed_of_row[okk]
            h = tr.h_item[tr.h_off[f] + k].long()
            c = tr.c_item[r].long()
            good = (h > 0) & (h != c)
            keys.append((h[good] << 32) | c[good])
            pday.append(tr.day[f][good])
        keys, pday = torch.cat(keys), torch.cat(pday)
        pk, inv = torch.unique(keys, return_inverse=True)
        hk, hinv = torch.unique(keys >> 32, return_inverse=True)
        pc = torch.zeros((5, len(pk)), dtype=torch.int16, device=dev)
        hc = torch.zeros((5, len(hk)), dtype=torch.int32, device=dev)
        for cid, cut in CORPORA.items():
            m = pday <= cut
            pc[cid] = torch.bincount(inv[m], minlength=len(pk)).clamp_max(32767).short()
            hc[cid] = torch.bincount(hinv[m], minlength=len(hk)).int()
        log(
            f'  click co-visitation: {len(keys)} pairs from {len(rows)} clicks, {len(pk)} distinct pairs, {len(hk)} history items'
        )
        return cls(
            dict(
                items=items,
                imp=imp,
                clk=clk,
                first=first,
                last=last,
                h_all=h_all,
                h_t1=h_t1,
                h_ot=h_ot,
                cat_imp=cat_imp,
                cat_clk=cat_clk,
                nd=nd,
                p0=p0,
                nseq=nseq,
                pk=pk,
                pc=pc,
                hk=hk,
                hc=hc,
            )
        )


@torch.no_grad()
def full_inputs(b: dict, full: FullStats, cid: torch.Tensor, fidx: torch.Tensor, add, zrank) -> None:
    """adds the R44-FULL columns to the dense block through `add(name, x [B, M])`; all zero where cid == 0 (no statistics)"""
    cm = b['cm']
    mf = cm.float()
    has = (cid > 0)[:, None].float()
    c = cid[:, None]
    u = fidx[b['ci']].long()
    imp, clk = full.imp[c, u].float(), full.clk[c, u].float()
    rate = 12.0 / full.nd[cid][:, None]
    p0 = full.p0[cid][:, None]
    add('fs_imp', torch.log1p(imp * rate) * mf * has)
    add('fs_clk', torch.log1p(clk * rate) * mf * has)
    ctr = (clk + 20.0 * p0) / (imp + 20.0)
    lctr = torch.log(ctr.clamp_min(1e-5) / p0.clamp_min(1e-5)) * mf * has
    add('fs_ctr', lctr)
    cz, cr = zrank(lctr.unsqueeze(-1), cm)
    add('fs_ctr_z', cz * has[..., None])
    add('fs_ctr_r', cr * has[..., None])
    sc = 2.0e6 / full.nseq[cid][:, None]
    for nm, t in (('fs_hall', full.h_all), ('fs_ht1', full.h_t1), ('fs_hoth', full.h_ot)):
        add(nm, torch.log1p(t[c, u].float() * sc) * mf * has)
    day = (b['day'] - DAY0 + 1)[:, None].float()
    fi_, la = full.first[c, u].float(), full.last[c, u].float()
    shown = (la > 0).float()
    add('fs_last', torch.log1p((day - la).clamp_min(0)) * shown * mf * has)
    add('fs_age', torch.log1p((day - fi_).clamp_min(0)) * shown * mf * has)
    ci_, ck = full.cat_imp[c, b['ccat']].float(), full.cat_clk[c, b['ccat']].float()
    add('fs_catctr', torch.log(((ck + 200.0 * p0) / (ci_ + 200.0)).clamp_min(1e-5) / p0.clamp_min(1e-5)) * mf * has)

    kk = min(COV_K, b['hitem'].shape[1])
    h = b['hitem'][:, :kk]
    key = (h[:, None, :] << 32) | b['citem'][:, :, None]
    pos = torch.searchsorted(full.pk, key.reshape(-1)).clamp_max(len(full.pk) - 1).view_as(key)
    found = (full.pk[pos] == key) & (h > 0)[:, None, :] & cm[:, :, None]
    n = full.pc[cid[:, None, None].expand_as(pos), pos].float() * found.float()
    hp = torch.searchsorted(full.hk, h.reshape(-1)).clamp_max(len(full.hk) - 1).view_as(h)
    nh = full.hc[cid[:, None].expand_as(hp), hp].float() * (full.hk[hp] == h).float()
    cov = torch.log1p(n).sum(-1) * has
    add('fs_cov_sum', cov)
    add('fs_cov_max', (n / (nh[:, None, :] + 10.0)).max(-1).values * has)
    add('fs_cov_cnt', (n > 0).float().sum(-1) * has)
    vz, _ = zrank(cov.unsqueeze(-1), cm)
    add('fs_cov_z', vz * has[..., None])
