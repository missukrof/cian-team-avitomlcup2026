from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from ..data import load_embeddings, read_feeds
from ..features import _translate, gather_rows
from .storage import save_npz_atomic

HIST = ['history__item_id__embedding_idx', 'history__event_type', 'history__event_source', 'history__category_id']
CAND = ['item_id', 'item_id__embedding_idx']
N_TYPES, N_SOURCES, N_CATS = 11, 32, 128
FULL_LEN = 256
FILLS = ('strict', 'priority')


@dataclass(frozen=True)
class HistoryFilter:
    types: tuple[int, ...] | None = None
    sources: tuple[int, ...] | None = None
    fill: str = 'strict'

    def __post_init__(self):
        if self.types is None and self.sources is None:
            raise ValueError('a history filter needs event types and/or sources')
        for name, codes, n in (('types', self.types, N_TYPES), ('sources', self.sources, N_SOURCES)):
            if codes is not None and (len(codes) == 0 or any(not 0 <= c < n for c in codes)):
                raise ValueError(f'{name} must be non-empty codes in [0, {n}), got {codes}')
        if self.fill not in FILLS:
            raise ValueError(f'fill must be one of {FILLS}, got {self.fill!r}')
        object.__setattr__(self, 'types', None if self.types is None else tuple(sorted(set(self.types))))
        object.__setattr__(self, 'sources', None if self.sources is None else tuple(sorted(set(self.sources))))

    @property
    def tag(self) -> str:
        parts = [
            f't{"-".join(map(str, self.types))}' if self.types else '',
            f's{"-".join(map(str, self.sources))}' if self.sources else '',
        ]
        return '_'.join(p for p in parts if p) + ('_p' if self.fill == 'priority' else '')

    def describe(self) -> dict:
        return {
            'types': None if self.types is None else list(self.types),
            'sources': None if self.sources is None else list(self.sources),
            'fill': self.fill,
        }

    @classmethod
    def from_dict(cls, d: dict | None) -> 'HistoryFilter | None':
        if d is None:
            return None
        return cls(
            None if d.get('types') is None else tuple(d['types']),
            None if d.get('sources') is None else tuple(d['sources']),
            d['fill'],
        )

    def is_target(self, etype: np.ndarray, source: np.ndarray) -> np.ndarray:
        """Boolean mask of the target events among `etype` / `source` code arrays of the same shape."""
        mask = np.ones(etype.shape, dtype=bool)
        if self.types is not None:
            mask &= np.isin(etype, self.types)
        if self.sources is not None:
            mask &= np.isin(source, self.sources)
        return mask


def _rank_from_right(mask: np.ndarray) -> np.ndarray:
    return np.cumsum(mask[:, ::-1], axis=1)[:, ::-1]


def select_events(target: np.ndarray, valid: np.ndarray, max_len: int, fill: str) -> np.ndarray:
    if fill not in FILLS:
        raise ValueError(f'fill must be one of {FILLS}, got {fill!r}')
    cand = target & valid
    chosen = cand & (_rank_from_right(cand) <= max_len)
    if fill == 'priority':
        free = max_len - chosen.sum(1, keepdims=True)
        other = valid & ~target
        chosen |= other & (_rank_from_right(other) <= free)
    return chosen


def compact_right(arr: np.ndarray, chosen: np.ndarray, max_len: int, fill_value) -> np.ndarray:
    rows, cols = np.nonzero(chosen)
    dest = max_len - _rank_from_right(chosen)[rows, cols]
    if len(dest) and dest.min() < 0:
        raise ValueError(f'more than {max_len} events chosen in a row')
    out = np.full((arr.shape[0], max_len), fill_value, dtype=arr.dtype)
    out[rows, dest] = arr[rows, cols]
    return out


def _filtered_arrays(
    frame: pl.DataFrame, keep: HistoryFilter, max_len: int, chunk_rows: int = 200_000
) -> tuple[np.ndarray, ...]:
    n = frame.height
    full = max(int(frame[HIST[0]].list.len().max() or 0), 1)
    if full > FULL_LEN:
        raise ValueError(f'history longer than FULL_LEN={FULL_LEN}: {full} events')
    tok = np.full((n, max_len), -1, np.int64)
    etype, source, cat = (np.zeros((n, max_len), np.int16) for _ in range(3))
    length = np.zeros(n, np.int16)
    for off in range(0, n, chunk_rows):
        part = frame.slice(off, chunk_rows)
        raw = {
            c: _right_align(part[c], full, np.int64 if c == HIST[0] else np.int16, -1 if c == HIST[0] else 0)
            for c in HIST
        }
        valid = _right_align(part[HIST[1]], full, np.int16, -1) >= 0
        chosen = select_events(keep.is_target(raw[HIST[1]], raw[HIST[2]]), valid, max_len, keep.fill)
        sl = slice(off, off + part.height)
        tok[sl] = compact_right(raw[HIST[0]], chosen, max_len, -1)
        etype[sl], source[sl], cat[sl] = (compact_right(raw[c], chosen, max_len, 0) for c in HIST[1:])
        length[sl] = chosen.sum(1)
    return tok, etype, source, cat, length


@dataclass
class HistoryStore:
    feed_id: np.ndarray
    tok: np.ndarray
    etype: np.ndarray
    source: np.ndarray
    cat: np.ndarray
    length: np.ndarray
    emb: np.ndarray
    cand_feed: np.ndarray | None = None
    cand_item: np.ndarray | None = None
    cand_tok: np.ndarray | None = None

    def save(self, path: Path) -> None:
        save_npz_atomic(path, {k: v for k, v in self.__dict__.items() if v is not None})

    @classmethod
    def load(cls, path: Path) -> 'HistoryStore':
        z = np.load(path)
        return cls(**{k: z[k] for k in z.files})

    @property
    def max_len(self) -> int:
        return self.tok.shape[1]

    def aligned_to(self, feed_ids: np.ndarray) -> 'HistoryStore':
        pos = np.searchsorted(self.feed_id, feed_ids)
        if np.any(pos >= len(self.feed_id)) or not np.array_equal(
            self.feed_id[np.minimum(pos, len(self.feed_id) - 1)], feed_ids
        ):
            raise ValueError('history store lacks some of the requested feeds')
        return HistoryStore(
            self.feed_id[pos],
            self.tok[pos],
            self.etype[pos],
            self.source[pos],
            self.cat[pos],
            self.length[pos],
            self.emb,
        )


def _right_align(lists: pl.Series, max_len: int, dtype, fill) -> np.ndarray:
    n = lists.len()
    out = np.full((n, max_len), fill, dtype=dtype)
    clipped = lists.list.head(max_len)
    lens = clipped.list.len().to_numpy().astype(np.int64)
    flat = clipped.explode().drop_nulls().to_numpy()
    if len(flat) != lens.sum():
        rows = clipped.to_list()
        for i, r in enumerate(rows):
            r = [fill if v is None else v for v in r]
            if r:
                out[i, max_len - len(r) :] = r[::-1]
        return out

    row = np.repeat(np.arange(n), lens)
    j = np.arange(len(flat)) - np.repeat(np.cumsum(lens) - lens, lens)
    out[row, max_len - 1 - j] = flat
    return out


def build_store(
    split_dir: Path,
    files: list[Path],
    max_len: int,
    one_per_user: bool,
    max_rows: int | None,
    seed: int,
    with_candidates: bool,
    keep: HistoryFilter | None = None,
) -> HistoryStore:
    """`keep`: which events fill the window (HistoryFilter); None = the last max_len events of every type."""
    t = time.time()
    cols = ['feed_id', 'user_id', 'timestamp'] + HIST + (CAND if with_candidates else [])
    frame = read_feeds(files, columns=cols)
    if one_per_user:
        frame = frame.filter(pl.col('user_id') != 0).sort('timestamp', descending=True).unique('user_id', keep='first')
    if max_rows is not None and frame.height > max_rows:
        frame = frame.sample(max_rows, seed=seed)
    frame = frame.sort('feed_id')
    if keep is None:
        raw_tok = _right_align(frame[HIST[0]], max_len, np.int64, -1)
        etype = _right_align(frame[HIST[1]], max_len, np.int16, 0)
        source = _right_align(frame[HIST[2]], max_len, np.int16, 0)
        cat = _right_align(frame[HIST[3]], max_len, np.int16, 0)
        length = np.minimum(frame[HIST[0]].list.len().to_numpy(), max_len).astype(np.int16)
    else:
        raw_tok, etype, source, cat, length = _filtered_arrays(frame, keep, max_len)
    cand_tok_raw = None
    if with_candidates:
        cand = frame.select('feed_id', *CAND).explode(CAND)
        cand_tok_raw = cand['item_id__embedding_idx'].fill_null(-1).to_numpy().astype(np.int64)
    idx = raw_tok.ravel() if cand_tok_raw is None else np.concatenate([raw_tok.ravel(), cand_tok_raw])
    uniq = np.unique(idx[idx >= 0])
    emb = gather_rows(load_embeddings(split_dir, in_memory=False), uniq)
    store = HistoryStore(
        feed_id=frame['feed_id'].to_numpy().astype(np.int64),
        tok=_translate(raw_tok, uniq).astype(np.int32),
        etype=np.where((etype < 0) | (etype >= N_TYPES), 0, etype).astype(np.int8),
        source=np.where((source < 0) | (source >= N_SOURCES), 0, source).astype(np.int8),
        cat=np.where((cat < 0) | (cat >= N_CATS), 0, cat).astype(np.int8),
        length=length,
        emb=emb,
    )
    if with_candidates:
        store.cand_feed = cand['feed_id'].to_numpy().astype(np.int64)
        store.cand_item = cand['item_id'].to_numpy().astype(np.int64)
        store.cand_tok = _translate(cand_tok_raw, uniq).astype(np.int32)
    print(
        f'store: {len(store.feed_id):,} rows, L={max_len}, mean length {length.mean():.1f}, empty {np.mean(length == 0) * 100:.1f}%, '
        f'filter {keep.tag if keep else "none"}, {len(uniq):,} embeddings ({emb.nbytes / 2**20:.0f} MB), {time.time() - t:.0f}s',
        flush=True,
    )
    return store


def store_info(store: HistoryStore) -> dict:
    return {
        'rows': int(len(store.feed_id)),
        'max_len': int(store.max_len),
        'mean_length': float(store.length.mean()),
        'embeddings': int(store.emb.shape[0]),
        'candidates': int(0 if store.cand_tok is None else len(store.cand_tok)),
    }


def write_info(path: Path, info: dict) -> None:
    path.write_text(json.dumps(info, indent=1))
