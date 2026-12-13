from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

MSK = 10800
DAY0 = 20702
LAST_DAY = 20715


def train_tags(n_files: int = 512, step: int = 32) -> list[str]:
    return [f'train_{t}_{t + step}' for t in range(0, n_files, step)]


def moscow_day(ts) -> np.ndarray:
    return (np.asarray(ts).astype(np.int64) + MSK) // 86400


def open_table(data: str | Path, part: str) -> np.ndarray:
    d = Path(data) / part / 'item_embeddings'
    shape = tuple(json.loads((d / 'data.meta').read_text())['shape'])
    return np.memmap(d / 'data.memmap', dtype=np.int8, mode='r', shape=shape)


class Tables:
    """Item vectors of several parts in one int8 tensor; `off[part]` turns a part-local index into a row of `E`."""

    def __init__(self, data: str | Path, parts: list[str], device, chunk: int = 4_000_000):
        tabs = {p: open_table(data, p) for p in parts}
        self.off, n = {}, 0
        for p in parts:
            self.off[p] = n
            n += len(tabs[p])
        self.n = n
        self.E = torch.empty((n, tabs[parts[0]].shape[1]), dtype=torch.int8, device=device)
        for p in parts:
            for i in range(0, len(tabs[p]), chunk):
                blk = np.array(tabs[p][i : i + chunk])
                self.E[self.off[p] + i : self.off[p] + i + len(blk)] = torch.from_numpy(blk).to(device)

    def unit(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """idx: rows of E, -1 = no vector -> (unit vectors, zeros where missing; mask of present vectors)"""
        ok = idx >= 0
        x = self.E[idx.clamp_min(0).to(self.E.device)].to(idx.device).float()
        x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return x * ok.unsqueeze(-1), ok


class Split:
    """One split (or several train stores in file order) as flat device tensors.

    Per feed: feed_id / user_id / ts (numpy), day, M, H, c_off, h_off, uemb.  Per candidate row: eidx (row of Tables.E or -1), cat, f[5],
    tgt, pos, item (numpy).  Per history event: eidx, cat, typ, src.  Two passes: sizes first, then filling pre-allocated tensors, so the
    host never holds a second copy of the big arrays."""

    def __init__(
        self,
        store: str | Path,
        tags: list[str],
        emb_off: int,
        device,
        with_items: bool = True,
        with_hitem: bool = False,
        restore: tuple | None = None,
    ):
        store = Path(store)
        self.tags, self.device = tags, device
        nf = nc = nh = 0
        sizes = []
        for t in tags:
            with np.load(store / t / 'feeds.npz') as f:
                a, b, c = len(f['feed_id']), int(f['c_off'][-1]), int(f['h_off'][-1])
            sizes.append((a, b, c))
            nf, nc, nh = nf + a, nc + b, nh + c
        self.nf, self.nc, self.nh = nf, nc, nh
        self.feed_id, self.user_id, self.ts = np.empty(nf, np.int64), np.empty(nf, np.int64), np.empty(nf, np.int64)
        self.item = np.empty(nc, np.int64) if with_items else None
        M, H = np.empty(nf, np.int64), np.empty(nf, np.int64)
        z = lambda n, dt: torch.empty(n, dtype=dt, device=device)
        self.uemb = torch.empty((nf, 128), dtype=torch.int8, device=device)
        self.c_eidx, self.c_cat, self.c_tgt, self.c_pos = (
            z(nc, torch.int32),
            z(nc, torch.uint8),
            z(nc, torch.int8),
            z(nc, torch.int16),
        )
        self.c_f = torch.empty((nc, 5), dtype=torch.float32, device=device)
        self.h_eidx, self.h_cat, self.h_typ, self.h_src = (
            z(nh, torch.int32),
            z(nh, torch.uint8),
            z(nh, torch.uint8),
            z(nh, torch.uint8),
        )
        self.h_item = z(nh, torch.int32) if with_hitem else None
        i = j = k = 0
        put = lambda dst, lo, arr, dt: dst.__setitem__(
            slice(lo, lo + len(arr)), torch.from_numpy(np.ascontiguousarray(arr.astype(dt))).to(device)
        )
        for t, (a, b, c) in zip(tags, sizes):
            with np.load(store / t / 'feeds.npz') as f:
                self.feed_id[i : i + a], self.user_id[i : i + a], self.ts[i : i + a] = (
                    f['feed_id'],
                    f['user_id'],
                    f['ts'],
                )
                M[i : i + a], H[i : i + a] = np.diff(f['c_off']), np.diff(f['h_off'])
                put(self.uemb, i, f['uemb'], np.int8)
            with np.load(store / t / 'cand.npz') as cd:
                e = cd['eidx'].astype(np.int64)
                put(self.c_eidx, j, np.where(e >= 0, e + emb_off, -1), np.int32)
                put(self.c_cat, j, cd['cat'], np.uint8)
                put(self.c_tgt, j, cd['tgt'], np.int8)
                put(self.c_pos, j, cd['pos'], np.int16)
                put(self.c_f, j, cd['f'], np.float32)
                if with_items:
                    self.item[j : j + b] = cd['item']
            with np.load(store / t / 'hist.npz') as h:
                e = h['eidx'].astype(np.int64)
                e = np.where(e >= 0, e + emb_off, -1)
                if restore is not None:
                    n0 = int((e < 0).sum())
                    e = apply_restore(e, Path(restore[0]) / f'{t}.npz', emb_off, restore[1])
                    self.n_restored = getattr(self, 'n_restored', 0) + n0 - int((e < 0).sum())
                put(self.h_eidx, k, e, np.int32)
                put(self.h_cat, k, h['cat'], np.uint8)
                put(self.h_typ, k, h['typ'], np.uint8)
                put(self.h_src, k, h['src'], np.uint8)
            if with_hitem:
                hi_ = np.load(store / t / 'hitem.npy')
                assert len(hi_) == c, f'{t}: hitem.npy does not match hist.npz'
                put(self.h_item, k, hi_, np.int32)
            i, j, k = i + a, j + b, k + c
        assert int(H.max(initial=0)) <= 256, 'history longer than 256 events'
        self.M_np, self.H_np = M, H
        self.day_np = moscow_day(self.ts)
        t = lambda arr: torch.from_numpy(arr).to(device)
        self.M, self.H = t(M), t(H)
        self.c_off, self.h_off = t(np.r_[0, np.cumsum(M)[:-1]]), t(np.r_[0, np.cumsum(H)[:-1]])
        self.anon = t(self.user_id == 0)
        self.c_off_np = np.r_[0, np.cumsum(M)]
        self.day = t(self.day_np.astype(np.int64))
        self.c_item = t(self.item.astype(np.int32)) if (with_hitem and with_items) else None

    def gather(self, fi: torch.Tensor, hskip: torch.Tensor | None = None) -> dict:
        """fi: feed indices (long, on the device) -> padded batch of raw fields.
        hskip [B] (optional): hide this many of the NEWEST history events of each feed (the history then starts at an older event)."""
        dev = self.device
        M, H = self.M[fi], self.H[fi]
        h0 = self.h_off[fi]
        if hskip is not None:
            hskip = torch.minimum(hskip.to(H.dtype), H)
            H, h0 = H - hskip, h0 + hskip
        Mp = -(-int(M.max()) // 16) * 16
        Kp = min(256, max(32, -(-int(H.max()) // 32) * 32))
        am, ak = torch.arange(Mp, device=dev), torch.arange(Kp, device=dev)
        cm, hm = am[None] < M[:, None], ak[None] < H[:, None]
        ci = (self.c_off[fi][:, None] + am[None]).clamp_max(self.nc - 1)
        hi = (h0[:, None] + ak[None]).clamp_max(max(self.nh - 1, 0))
        neg = torch.full((1,), -1, dtype=torch.long, device=dev)
        return dict(
            fi=fi,
            M=M,
            H=H,
            cm=cm,
            hm=hm,
            ci=ci,
            ceidx=torch.where(cm, self.c_eidx[ci].long(), neg),
            ccat=self.c_cat[ci].long() * cm,
            f=self.c_f[ci] * cm[..., None],
            tgt=self.c_tgt[ci].float() * cm,
            pos=self.c_pos[ci].float(),
            heidx=torch.where(hm, self.h_eidx[hi].long(), neg),
            hcat=self.h_cat[hi].long() * hm,
            htyp=self.h_typ[hi].long() * hm,
            hsrc=self.h_src[hi].long() * hm,
            uemb=self.uemb[fi].float(),
            anon=self.anon[fi],
            day=self.day[fi],
            citem=(self.c_item[ci].long() * cm) if self.c_item is not None else None,
            hitem=(self.h_item[hi].long() * hm) if self.h_item is not None else None,
        )

    def rows_of(self, feeds: np.ndarray) -> np.ndarray:
        """flat candidate rows of the given feeds (numpy, in feed order)"""
        n = self.M_np[feeds]
        return np.repeat(self.c_off_np[feeds], n) + (
            np.arange(int(n.sum())) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n)
        )


def drop_candidates(b: dict, keep: torch.Tensor) -> dict:
    """Hide the candidates where keep [B, M] is False: they become padding (mask, raw fields, the feed's M).  The slots stay where they
    are, so `ci` still points at the stored rows; everything downstream reads the mask, never the position of a slot."""
    cm = b['cm'] & keep
    out = dict(b)
    out['cm'], out['M'] = cm, cm.sum(1)
    out['ceidx'] = torch.where(cm, b['ceidx'], torch.full_like(b['ceidx'], -1))
    out['ccat'], out['f'], out['tgt'] = b['ccat'] * cm, b['f'] * cm[..., None], b['tgt'] * cm
    if b.get('citem') is not None:
        out['citem'] = b['citem'] * cm
    return out


def apply_restore(e: np.ndarray, path: Path, own_off: int, off: dict) -> np.ndarray:
    """history vectors restored by item id (ln/hist_restore.py): e = rows of Tables.E of one store (-1 = no vector); the file holds
    pos (event index inside the store), src (0 = the own part's table, 1 = the train table), loc (row inside that table).
    Only events without a vector are filled.  hist_restore.py writes a file for every store (possibly empty), so a missing file is an
    error (a wrong folder must not silently train the plain recipe)."""
    assert path.exists(), f'no restore file {path} (ln/hist_restore.py writes one per store)'
    z = np.load(path)
    pos, src, loc = z['pos'].astype(np.int64), z['src'].astype(np.int64), z['loc'].astype(np.int64)
    assert len(pos) == len(src) == len(loc) and (pos >= 0).all() and (pos < len(e)).all(), (
        f'{path}: positions outside the store'
    )
    assert (e[pos] < 0).all(), f'{path}: restores an event that already has a vector'
    assert set(np.unique(src).tolist()) <= {0, 1} and (loc >= 0).all(), f'{path}: bad source'
    if (src == 1).any():
        assert 'train' in off, f'{path}: restores from the train table, which is not loaded'
    e = e.copy()
    e[pos] = np.where(src == 0, own_off, off.get('train', 0)) + loc
    return e


def user_fold(user_id: np.ndarray, feed_id: np.ndarray, k: int) -> np.ndarray:
    """Fold 0..k-1 of every feed by a fixed hash of its user; an anonymous feed (user 0) is its own user.  The same user always lands
    in the same fold, whatever stores are loaded."""
    key = np.where(user_id == 0, feed_id.astype(np.int64) + (1 << 40), user_id.astype(np.int64)).astype(np.uint64)
    with np.errstate(over='ignore'):
        h = (key * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(33)
    return (h % np.uint64(k)).astype(np.int64)


def epoch_plan_chrono(
    M: np.ndarray, feeds: np.ndarray, day: np.ndarray, seed: int, max_feeds: int = 512, budget: int = 32768
) -> list[np.ndarray]:
    """One pass in the order of time: the batches of each day follow the batches of the day before.  Inside a day the full batches are
    built as in epoch_plan; the leftovers of all size buckets of the day are packed together, largest feeds first (a pack never
    exceeds the budget of its largest feed), so a day adds a few short batches, not one per size bucket.  The number of batches does
    not depend on the seed."""
    out = []
    for i, d in enumerate(np.unique(day[feeds])):
        rng = np.random.default_rng(seed * 131 + i)
        fd = feeds[day[feeds] == d]
        mp = -(-M[fd] // 16) * 16
        full, rest = [], []
        for v in np.unique(mp):
            g = fd[mp == v].copy()
            rng.shuffle(g)
            bs = max(1, min(max_feeds, budget // int(v)))
            k = len(g) // bs * bs
            full += [g[j : j + bs] for j in range(0, k, bs)]
            rest.append(g[k:])
        rest = np.concatenate(rest) if rest else np.zeros(0, np.int64)
        rest = rest[np.argsort(-M[rest], kind='stable')]
        j = 0
        while j < len(rest):
            bs = max(1, min(max_feeds, budget // int(-(-M[rest[j]] // 16) * 16)))
            full.append(rest[j : j + bs])
            j += bs
        out += [full[j] for j in rng.permutation(len(full))]
    return out


def epoch_plan(
    M: np.ndarray, feeds: np.ndarray, seed: int, max_feeds: int = 512, budget: int = 32768
) -> list[np.ndarray]:
    """Batches of feed indices for one pass: feeds are bucketed by padded size, a batch holds min(max_feeds, budget // padded size)
    feeds, the order of batches is shuffled.  Deterministic in (seed), so a resumed run rebuilds the same plan."""
    rng = np.random.default_rng(seed)
    mp = -(-M[feeds] // 16) * 16
    out = []
    for v in np.unique(mp):
        g = feeds[mp == v].copy()
        rng.shuffle(g)
        bs = max(1, min(max_feeds, budget // int(v)))
        out += [g[i : i + bs] for i in range(0, len(g), bs)]
    return [out[i] for i in rng.permutation(len(out))]


def scored_mask(user_id: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Feeds that count in the metric: every anonymous feed and the last feed of each named user."""
    o = np.lexsort((ts, user_id))
    last = np.zeros(len(user_id), bool)
    last[o[np.r_[user_id[o][1:] != user_id[o][:-1], True]]] = True
    return last | (user_id == 0)


def ndcg_feeds(score: np.ndarray, target: np.ndarray, c_off: np.ndarray) -> np.ndarray:
    """Full-list NDCG with binary gain per feed; a feed without a positive scores 1.  Ties keep the stored order."""
    n = len(c_off) - 1
    out = np.ones(n)
    disc = 1.0 / np.log2(np.arange(2, int(np.diff(c_off).max()) + 2))
    for i in range(n):
        a, b = c_off[i], c_off[i + 1]
        y = target[a:b]
        k = int(y.sum())
        if k:
            out[i] = (y[np.argsort(-score[a:b], kind='stable')] * disc[: b - a]).sum() / disc[:k].sum()
    return out
