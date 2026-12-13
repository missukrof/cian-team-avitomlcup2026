from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from .distill import store_fingerprint
from .storage import save_npz_atomic

CHANNELS = ('link', 'log1p_c50', 'log1p_c20', 'log1p_c5', 'log1p_c20f')
COUNTS = ('c50', 'c20', 'c5', 'c20f')


@dataclass
class CvBias:
    row_ptr: np.ndarray
    col: np.ndarray
    val: np.ndarray
    max_len: int
    channels: tuple[str, ...] = CHANNELS

    @property
    def n_rows(self) -> int:
        return len(self.row_ptr) - 1

    @property
    def n_channels(self) -> int:
        return int(self.val.shape[1])

    def gather(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rows = np.asarray(rows, dtype=np.int64)
        start = self.row_ptr[rows]
        cnt = self.row_ptr[rows + 1] - start
        m = int(cnt.sum())
        if m == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, self.n_channels), np.float32)
        k = np.repeat(np.arange(len(rows)), cnt)
        e = np.repeat(start, cnt) + (np.arange(m) - np.repeat(np.cumsum(cnt) - cnt, cnt))
        return k, self.col[e].astype(np.int64), self.val[e].astype(np.float32)


def channel_values(pairs: pl.DataFrame) -> np.ndarray:
    cols = [np.ones(pairs.height)] + [np.log1p(pairs[c].cast(pl.Float64).to_numpy()) for c in COUNTS]
    v = np.stack(cols, 1)
    if not np.isfinite(v).all() or (v < 0).any():
        raise ValueError('pair counts must be finite and >= 0')
    return v.astype(np.float16)


def build_csr(
    pairs: pl.DataFrame,
    feed_id: np.ndarray,
    offsets: np.ndarray,
    item_id: np.ndarray,
    max_len: int,
    allow_unmatched: bool = False,
) -> tuple[CvBias, dict]:
    feed_id, offsets, item_id = (np.asarray(a, dtype=np.int64) for a in (feed_id, offsets, item_id))
    n = len(item_id)
    if offsets[-1] != n:
        raise ValueError(f'offsets end at {offsets[-1]} for {n} store rows')
    keys = pl.DataFrame({'feed_id': np.repeat(feed_id, np.diff(offsets)), 'item_id': item_id}).with_row_index('row')
    j = pairs.select(
        pl.col('feed_id').cast(pl.Int64),
        pl.col('item_id').cast(pl.Int64),
        pl.col('col').cast(pl.Int64),
        *[pl.col(c) for c in COUNTS],
    ).join(keys, on=['feed_id', 'item_id'], how='left')
    if j.height != pairs.height:
        raise ValueError('a pair matches several store rows: the store has repeated (feed, item) rows')
    unmatched = int(j['row'].null_count())
    if unmatched and not allow_unmatched:
        raise ValueError(f'{unmatched:,} pair rows have no store row (feed, item)')
    j = j.drop_nulls('row')
    if j.height and (j['col'].min() < 0 or j['col'].max() >= max_len):
        raise ValueError(f'window columns outside 0..{max_len - 1}')
    if j.select('row', 'col').n_unique() != j.height:
        raise ValueError('repeated (store row, window column) pairs')
    j = j.sort('row', 'col')
    row = j['row'].to_numpy().astype(np.int64)
    row_ptr = np.zeros(n + 1, np.int64)
    np.cumsum(np.bincount(row, minlength=n), out=row_ptr[1:])
    cvb = CvBias(row_ptr, j['col'].to_numpy().astype(np.int16), channel_values(j), int(max_len))
    linked = np.diff(row_ptr) > 0
    info = {
        'entries': int(j.height),
        'store_rows': n,
        'rows_with_links': int(linked.sum()),
        'share_rows_with_links': float(linked.mean()) if n else 0.0,
        'entries_per_linked_row': float(j.height / max(linked.sum(), 1)),
        'unmatched_pairs': unmatched,
        'max_len': int(max_len),
        'channels': list(CHANNELS),
    }
    return cvb, info


def cvb_path(out: Path, split: str, hist_suffix: str = '') -> Path:
    return Path(out) / f'cvb_{split}{hist_suffix}.npz'


def save_cvb(path: Path, cvb: CvBias, fingerprint: str, meta: dict) -> None:
    save_npz_atomic(
        path,
        {
            'row_ptr': cvb.row_ptr,
            'col': cvb.col,
            'val': cvb.val,
            'max_len': np.array(cvb.max_len),
            'channels': np.array(list(cvb.channels)),
            'fingerprint': np.array(fingerprint),
        },
    )
    Path(path).with_suffix('.json').write_text(json.dumps({**meta, 'fingerprint': fingerprint}, indent=1))


def load_cvb(path: Path, fingerprint: str | None = None, n_rows: int | None = None) -> CvBias:
    """The CSR of `path`; with `fingerprint` / `n_rows` it must belong to that store."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'{path} not found: build it with cvb-build')
    with np.load(path) as z:
        if fingerprint is not None and str(z['fingerprint']) != fingerprint:
            raise ValueError(
                f'{path.name} was built on another store (feeds / rows / candidates differ): rebuild it with cvb-build'
            )
        cvb = CvBias(
            z['row_ptr'].astype(np.int64),
            z['col'].astype(np.int16),
            z['val'].astype(np.float16),
            int(z['max_len']),
            tuple(str(c) for c in z['channels']),
        )
    if n_rows is not None and cvb.n_rows != n_rows:
        raise ValueError(f'{path.name}: {cvb.n_rows} rows for a store of {n_rows}')
    if cvb.channels != CHANNELS:
        raise ValueError(f'{path.name}: channels {cvb.channels}, this code reads {CHANNELS}')
    if len(cvb.col) != cvb.row_ptr[-1] or cvb.val.shape != (len(cvb.col), len(CHANNELS)):
        raise ValueError(f'{path.name}: inconsistent CSR arrays')
    return cvb


def attach_cv_bias(store, out: Path, split: str, hist_suffix: str = '', max_len: int | None = None):
    cvb = load_cvb(
        cvb_path(out, split, hist_suffix),
        store_fingerprint(store.feed_id, store.offsets, store.item_id),
        len(store.target),
    )
    if max_len is not None and cvb.max_len != max_len:
        raise ValueError(
            f'cvb_{split}{hist_suffix}.npz was built for a history window of {cvb.max_len} events, the history store has {max_len}'
        )
    store.cvb = cvb
    return store


__all__ = [
    'CHANNELS',
    'COUNTS',
    'CvBias',
    'attach_cv_bias',
    'build_csr',
    'channel_values',
    'cvb_path',
    'load_cvb',
    'save_cvb',
]
