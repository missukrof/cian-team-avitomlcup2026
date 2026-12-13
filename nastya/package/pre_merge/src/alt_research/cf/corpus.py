from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

MSK = 10800
DAY0, LAST_DAY = 20702, 20715
CORPORA = {1: DAY0 + 2, 2: DAY0 + 6, 3: DAY0 + 9, 4: LAST_DAY + 1}
FEED_CLICK = (1, 1)


def train_tags(n_files: int = 512, step: int = 32) -> list[str]:
    return [f'train_{t}_{t + step}' for t in range(0, n_files, step)]


def moscow_day(ts) -> np.ndarray:
    return (np.asarray(ts).astype(np.int64) + MSK) // 86400


@dataclass
class Histories:
    feed_id: np.ndarray
    user_id: np.ndarray
    ts: np.ndarray
    day: np.ndarray
    h_off: np.ndarray
    item: np.ndarray
    typ: np.ndarray
    src: np.ndarray
    eidx: np.ndarray
    cat: np.ndarray
    part: str

    @property
    def nf(self) -> int:
        return len(self.feed_id)

    @classmethod
    def load(cls, store: str | Path, tags: list[str], with_eidx: bool = True) -> 'Histories':
        store = Path(store)
        parts = {t.split('_')[0] for t in tags}
        assert len(parts) == 1, f'one part per Histories object, got {parts}'
        F, I, T, S, E, K, n_ev = [], [], [], [], [], [], 0
        for t in tags:
            with np.load(store / t / 'feeds.npz') as f:
                fid, uid, ts, ho = (
                    f['feed_id'].astype(np.int64),
                    f['user_id'].astype(np.int64),
                    f['ts'].astype(np.int64),
                    f['h_off'].astype(np.int64),
                )
            item = np.load(store / t / 'hitem.npy')
            with np.load(store / t / 'hist.npz') as h:
                typ, src, cat = h['typ'].astype(np.uint8), h['src'].astype(np.uint8), h['cat'].astype(np.uint8)
                eidx = h['eidx'].astype(np.int32) if with_eidx else np.zeros(0, np.int32)
            assert len(item) == len(typ) == int(ho[-1]) and ho[0] == 0, f'{t}: hitem / hist / h_off disagree'
            F.append((fid, uid, ts, ho[:-1] + n_ev))
            I.append(item.astype(np.int32))
            T.append(typ)
            S.append(src)
            K.append(cat)
            if with_eidx:
                E.append(eidx)
            n_ev += len(item)
        fid = np.concatenate([x[0] for x in F])
        uid = np.concatenate([x[1] for x in F])
        ts = np.concatenate([x[2] for x in F])
        h_off = np.r_[np.concatenate([x[3] for x in F]), n_ev].astype(np.int64)
        return cls(
            fid,
            uid,
            ts,
            moscow_day(ts),
            h_off,
            np.concatenate(I),
            np.concatenate(T),
            np.concatenate(S),
            np.concatenate(E) if with_eidx else np.zeros(0, np.int32),
            np.concatenate(K),
            parts.pop(),
        )


def corpus_feeds(user_id: np.ndarray, ts: np.ndarray, day: np.ndarray, cut: int) -> np.ndarray:
    ok = np.flatnonzero(day <= cut)
    u, t = user_id[ok], ts[ok]
    o = np.lexsort((ok, t, u))
    last = np.r_[u[o][1:] != u[o][:-1], True] if len(o) else np.zeros(0, bool)
    return np.sort(np.concatenate([ok[o][last & (u[o] != 0)], ok[u == 0]]))


def sequences(h: Histories, feeds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.diff(h.h_off)[feeds]
    off = np.r_[0, np.cumsum(n)].astype(np.int64)
    pos = np.repeat(h.h_off[feeds], n) + (np.arange(int(off[-1])) - np.repeat(off[:-1], n))
    return pos, off


@dataclass
class Vocab:
    items: np.ndarray
    count: np.ndarray
    min_count: int

    def index(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """ids -> (row, present in the vocabulary)"""
        i = np.searchsorted(self.items, ids).clip(0, max(len(self.items) - 1, 0))
        ok = (len(self.items) > 0) & (self.items[i] == ids) if len(self.items) else np.zeros(len(ids), bool)
        return i, ok

    def save(self, path: str | Path):
        np.savez(path, items=self.items, count=self.count, min_count=self.min_count)

    @classmethod
    def load(cls, path: str | Path) -> 'Vocab':
        z = np.load(path)
        return cls(z['items'], z['count'], int(z['min_count']))


def build_vocab(h: Histories, min_count: int, max_items: int = 0, log=print) -> tuple[Vocab, dict]:
    cnt = {}
    for c, cut in CORPORA.items():
        pos, _ = sequences(h, corpus_feeds(h.user_id, h.ts, h.day, cut))
        it = h.item[pos]
        u, k = np.unique(it[it > 0], return_counts=True)
        if max_items and (k >= min_count).sum() > max_items:
            thr = np.sort(k)[-max_items]
            k = np.where(k >= thr, k, 0)
        cnt[c] = (u.astype(np.int64), k.astype(np.int64))
        log(
            f'corpus {c} (days <= {cut}): {len(pos)} events, {len(u)} distinct items, '
            f'>= {min_count}: {int((k >= min_count).sum())}'
        )
    items = np.unique(np.concatenate([u[k >= min_count] for u, k in cnt.values()]))
    count = np.zeros((5, len(items)), np.int32)
    for c, (u, k) in cnt.items():
        i = np.searchsorted(items, u).clip(0, max(len(items) - 1, 0))
        ok = (items[i] == u) if len(items) else np.zeros(len(u), bool)
        count[c, i[ok]] = np.minimum(k[ok], np.iinfo(np.int32).max)
    info = {c: dict(events=int(cnt[c][1].sum()), distinct=int(len(cnt[c][0]))) for c in cnt}
    return Vocab(items, count, int(min_count)), info


def item_content_rows(h: Histories, vocab: Vocab) -> np.ndarray:
    ok = (h.item > 0) & (h.eidx >= 0)
    it, ei = h.item[ok].astype(np.int64), h.eidx[ok]
    u, first = np.unique(it, return_index=True)
    out = np.full(len(vocab.items), -1, np.int64)
    i, hit = vocab.index(u)
    out[i[hit]] = ei[first[hit]]
    return out


PERIOD_DAYS = 10


def earliest_in_window(user_id: np.ndarray, ts: np.ndarray, day: np.ndarray, lo: int, hi: int) -> np.ndarray:
    ok = np.flatnonzero((day > lo) & (day <= hi))
    u, t = user_id[ok], ts[ok]
    o = np.lexsort((ok, t, u))
    first = np.r_[True, u[o][1:] != u[o][:-1]] if len(o) else np.zeros(0, bool)
    return np.sort(np.concatenate([ok[o][first & (u[o] != 0)], ok[u == 0]]))


def merge(a: Histories, b: Histories) -> Histories:
    """two parts as one Histories (event embedding rows lose their meaning across parts and are set to -1)"""
    n_a = len(a.item)
    return Histories(
        np.r_[a.feed_id, b.feed_id],
        np.r_[a.user_id, b.user_id],
        np.r_[a.ts, b.ts],
        np.r_[a.day, b.day],
        np.r_[a.h_off[:-1], b.h_off + n_a].astype(np.int64),
        np.r_[a.item, b.item],
        np.r_[a.typ, b.typ],
        np.r_[a.src, b.src],
        np.full(n_a + len(b.item), -1, np.int32),
        np.r_[a.cat, b.cat],
        f'{a.part}+{b.part}',
    )


def period_test(hvt: Histories) -> np.ndarray:
    return earliest_in_window(hvt.user_id, hvt.ts, hvt.day, -1, 10**9)


def donor_slices(h: Histories, n_target: int, seed: int = 0, days: int = PERIOD_DAYS) -> dict[int, np.ndarray]:
    out = {}
    for c in (1, 2, 3):
        cand = earliest_in_window(h.user_id, h.ts, h.day, CORPORA[c], CORPORA[c] + days)
        rng = np.random.default_rng(seed * 101 + c)
        out[c] = np.sort(rng.choice(cand, min(n_target, len(cand)), replace=False)) if len(cand) else cand
    return out
