from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np

from .distill import store_fingerprint
from .extra import extra_path
from .feeds import FeedStore
from .histories import HistoryStore

REPLAY_SEED = 86028121
DAY_MIN_SHARE = 0.01
PAGE = 4096
MAP_MAX_SHARE = 0.25


def replay_sample(day: np.ndarray, n: int, last_days: int, seed: int = 0) -> tuple[np.ndarray, list[int], int]:
    """(increasing feed indices, the chosen days, pool size): `n` feeds drawn without replacement from the feeds of the last
    `last_days` distinct days of a train store (the whole pool when it has no more than n feeds). A day counts when it holds >=
    DAY_MIN_SHARE of the busiest day's feeds: the real train has tails of a few dozen feeds past midnight (days 20711 and 20716) that
    are not days of data; a tail after the first chosen day is in the pool (its feeds are the latest of all)."""
    if n < 1 or last_days < 1:
        raise ValueError(f'replay needs n >= 1 feeds and last_days >= 1, got {n} / {last_days}')
    days, counts = np.unique(np.asarray(day), return_counts=True)
    chosen = days[counts >= DAY_MIN_SHARE * counts.max()][-last_days:]
    pool = np.flatnonzero(np.asarray(day) >= chosen[0])
    take = (
        pool
        if len(pool) <= n
        else np.sort(np.random.default_rng(seed + REPLAY_SEED).choice(pool, size=n, replace=False))
    )
    return take.astype(np.int64), [int(d) for d in chosen], int(len(pool))


def _npz_memmap(path: Path, name: str) -> np.ndarray | None:
    """Read-only memory map of array `name` of an uncompressed .npz, or None when it cannot be mapped (compressed member, object or
    Fortran-ordered or empty array, an .npy version this numpy does not expose) - the caller then reads the array whole."""
    try:
        from numpy.lib import format as npy

        with zipfile.ZipFile(path) as zf:
            info = zf.getinfo(f'{name}.npy')
        if info.compress_type != zipfile.ZIP_STORED:
            return None
        with open(path, 'rb') as f:
            f.seek(info.header_offset)
            head = f.read(30)
            if head[:4] != b'PK\x03\x04':
                return None
            f.seek(
                info.header_offset + 30 + int.from_bytes(head[26:28], 'little') + int.from_bytes(head[28:30], 'little')
            )
            version = npy.read_magic(f)
            read = {(1, 0): npy.read_array_header_1_0, (2, 0): npy.read_array_header_2_0}.get(tuple(version))
            if read is None:
                return None
            shape, fortran, dtype = read(f)
            offset = f.tell()
        if fortran or dtype.hasobject or not shape or 0 in shape:
            return None
        return np.memmap(path, dtype=dtype, mode='r', offset=offset, shape=shape)
    except (AttributeError, KeyError, OSError, ValueError):
        return None


def npz_rows(
    path: Path, name: str, rows: np.ndarray | None = None, max_share: float = MAP_MAX_SHARE, how: dict | None = None
) -> np.ndarray:
    """Array `name` of an .npz, or its rows `rows` (indices along the first axis) as an in-memory array. With `rows` and an
    uncompressed file the array is memory-mapped and only the pages of those rows are read - when they are at most `max_share` of
    the array (rows of whole feeds are neighbours: ~1% of x; rows of an embedding table are scattered, a page each: then, as for a
    compressed file, the array is read whole in one sequential pass and cut). how: a dict that gets how[<file stem>.<name>] = "mapped"
    or "whole (<GB> GB)" - a caller can show that the large arrays were not read whole."""
    if rows is not None:
        mm = _npz_memmap(Path(path), name)
        if mm is not None:
            row_bytes = mm.itemsize * int(np.prod(mm.shape[1:], dtype=np.int64))
            pages = len(np.unique(np.asarray(rows, dtype=np.int64) * row_bytes // PAGE))
            if pages * max(PAGE, row_bytes) <= max_share * mm.nbytes:
                if how is not None:
                    how[f'{Path(path).stem}.{name}'] = 'mapped'
                return np.ascontiguousarray(mm[rows])
    with np.load(path) as z:
        a = z[name]
    if how is not None:
        how[f'{Path(path).stem}.{name}'] = f'whole ({a.nbytes / 2**30:.2f} GB)'
    return a if rows is None else a[rows]


def _compact(tok: np.ndarray, emb_path: Path, max_share: float = MAP_MAX_SHARE) -> tuple[np.ndarray, np.ndarray]:
    """(tok re-indexed, embedding table cut to the rows `tok` uses): -1 (no embedding) stays -1. An unused table keeps its first row,
    so the batcher's gather of the clamped index 0 still has a row to read."""
    valid = tok >= 0
    used, inv = np.unique(tok[valid], return_inverse=True)
    out = np.full(tok.shape, -1, tok.dtype)
    out[valid] = inv.astype(tok.dtype)
    return out, npz_rows(emb_path, 'emb', used if len(used) else np.zeros(1, np.int64), max_share)


def load_store_feeds(
    out: Path,
    split: str,
    names: list[str] | tuple[str, ...],
    feeds: np.ndarray,
    max_share: float = MAP_MAX_SHARE,
    how: dict | None = None,
) -> FeedStore:
    """FeedStore of the feeds `feeds` (increasing feed indices) of feeds_{split}.npz with the extra blocks `names` attached - the rows,
    columns and values of extra.load_store(out, split, names).subset(...), except that item_tok indexes an embedding table cut to the
    rows in use. Peak memory: the cut store plus the store's keys (feed ids, offsets, item ids: the fingerprint an extra block is
    checked against) and, in passing, the embedding table - not the store. max_share: see npz_rows; how: gets the way the feature
    matrix and every block were read (npz_rows)."""
    out, path = Path(out), Path(out) / f'feeds_{split}.npz'
    feeds = np.asarray(feeds, dtype=np.int64)
    with np.load(path) as z:
        fid, off, columns = z['feed_id'], z['offsets'].astype(np.int64), [str(c) for c in z['columns']]
    if not len(feeds) or feeds[0] < 0 or feeds[-1] >= len(fid) or bool(np.any(np.diff(feeds) <= 0)):
        raise ValueError(f'feeds must be non-empty, increasing and within 0..{len(fid) - 1}')
    lengths = off[feeds + 1] - off[feeds]
    rows = (
        np.repeat(off[feeds], lengths)
        + np.arange(int(lengths.sum()))
        - np.repeat(np.cumsum(lengths) - lengths, lengths)
    )
    row = lambda k: npz_rows(path, k, rows, max_share)
    feed = lambda k: npz_rows(path, k, feeds, max_share)
    item_tok, emb = _compact(row('item_tok'), path, max_share)
    store = FeedStore(
        feed_id=fid[feeds],
        offsets=np.r_[0, np.cumsum(lengths)].astype(np.int64),
        day=feed('day'),
        m=feed('m'),
        user_emb=feed('user_emb'),
        x=npz_rows(path, 'x', rows, max_share, how),
        pos_rel=row('pos_rel'),
        cat=row('cat'),
        target=row('target'),
        item_id=row('item_id'),
        item_tok=item_tok,
        emb=emb,
        columns=columns,
    )
    if names:
        fp = store_fingerprint(fid, off, npz_rows(path, 'item_id'))
        blocks, cols = [], []
        for name in names:
            p = extra_path(out, split, name)
            if not p.exists():
                raise FileNotFoundError(f'{p} not found: build it with nn-extra-encode --name {name}')
            with np.load(p) as z:
                if str(z['fingerprint']) != fp:
                    raise ValueError(
                        f'{p.name} was aligned to another feeds_{split}.npz (feeds / rows / candidates differ)'
                    )
                c = [str(v) for v in z['columns']]
            block = npz_rows(p, 'x', rows, max_share, how)
            if block.shape != (len(rows), len(c)):
                raise ValueError(f'{p.name}: {block.shape} values for {len(rows)} rows x {len(c)} columns')
            blocks.append(block.astype(np.float16, copy=False))
            cols += c
        if set(cols) & set(columns) or len(set(cols)) != len(cols):
            raise ValueError(
                f"extra columns repeat the store's or each other: {sorted(set(cols) & set(columns))[:5] or cols}"
            )
        store.x_extra = np.concatenate(blocks, axis=1)
        store.columns = columns + cols
    return store


def load_hist_feeds(
    path: Path, feeds: np.ndarray, feed_id: np.ndarray, max_share: float = MAP_MAX_SHARE
) -> HistoryStore:
    """HistoryStore of the rows `feeds` of a history store aligned with the feed store (same feed order); `feed_id` = the chosen feeds'
    ids, checked. The embedding table is cut to the rows the chosen histories use. max_share: see npz_rows."""
    path = Path(path)
    feeds = np.asarray(feeds, dtype=np.int64)
    feed = lambda k: npz_rows(path, k, feeds, max_share)
    fid = feed('feed_id')
    if not np.array_equal(fid, feed_id):
        raise ValueError(f'{path.name} is not aligned with the feed store (feed_id order differs)')
    tok, emb = _compact(feed('tok'), path, max_share)
    return HistoryStore(
        feed_id=fid,
        tok=tok,
        etype=feed('etype'),
        source=feed('source'),
        cat=feed('cat'),
        length=feed('length'),
        emb=emb,
    )


__all__ = ['REPLAY_SEED', 'load_hist_feeds', 'load_store_feeds', 'npz_rows', 'replay_sample']
