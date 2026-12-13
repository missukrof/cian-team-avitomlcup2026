from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from ..data import load_embeddings, read_feeds

K_NEW = 8
SIG = 3
DIM = 128


def next_feed_pairs(meta: pl.DataFrame) -> pl.DataFrame:
    m = meta.filter(pl.col('user_id') != 0).select(
        pl.col('feed_id').cast(pl.Int64), pl.col('user_id').cast(pl.Int64), pl.col('timestamp').cast(pl.Int64)
    )

    g = (
        m.group_by(['user_id', 'timestamp'])
        .agg(pl.col('feed_id').min().alias('first_id'))
        .sort(['user_id', 'timestamp'])
        .with_columns(pl.col('first_id').shift(-1).over('user_id').alias('next_id'))
    )
    return (
        m.join(g.select('user_id', 'timestamp', 'next_id'), on=['user_id', 'timestamp'], how='inner')
        .drop_nulls('next_id')
        .select('feed_id', 'next_id')
        .sort('feed_id')
    )


def align(a_hist, b_hist, sig: int = SIG) -> int:
    a, b = np.asarray(a_hist, np.int64), np.asarray(b_hist, np.int64)
    s = min(sig, len(a))
    if s == 0 or len(b) < s:
        return -1
    head = a[:s]
    for p in np.flatnonzero(b[: len(b) - s + 1] == head[0]):
        if np.array_equal(b[p : p + s], head):
            return int(p)
    return -1


def novel_new_events(a_hist, a_cand, b_hist, b_emb, k: int = K_NEW, sig: int = SIG) -> list[int]:
    p = align(a_hist, b_hist, sig)
    if p <= 0:
        return []
    seen = set(np.asarray(a_hist, np.int64).tolist()) | set(np.asarray(list(a_cand), np.int64).tolist())
    bh, be = np.asarray(b_hist, np.int64), np.asarray(b_emb, np.int64)
    out, used = [], set()
    for i in range(p - 1, -1, -1):
        it, e = int(bh[i]), int(be[i])
        if it <= 0 or e < 0 or it in seen or it in used:
            continue
        out.append(e)
        used.add(it)
        if len(out) == k:
            break
    return out


def target_vectors(table, rows_per_feed: list[list[int]]) -> np.ndarray:
    out = np.full((len(rows_per_feed), DIM), np.nan, np.float32)
    flat = np.array([r for rows in rows_per_feed for r in rows], np.int64)
    if len(flat) == 0:
        return out
    order = np.argsort(flat, kind='stable')
    vec = np.empty((len(flat), DIM), np.float32)
    vec[order] = np.asarray(table[flat[order]], np.float32)
    vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-9)
    k = 0
    for i, rows in enumerate(rows_per_feed):
        if rows:
            m = vec[k : k + len(rows)].mean(0)
            out[i] = m / max(float(np.linalg.norm(m)), 1e-9)
            k += len(rows)
    return out


def build_targets(
    files: list[Path], split_dir: Path, feed_ids: np.ndarray, k: int = K_NEW, sig: int = SIG, log=print
) -> tuple[np.ndarray, dict]:
    t0 = time.time()
    meta = pl.concat([read_feeds([f], ['feed_id', 'user_id', 'timestamp']) for f in files])
    pairs = next_feed_pairs(meta).filter(pl.col('feed_id').is_in(pl.Series(feed_ids.astype(np.int64))))
    need = set(pairs['feed_id'].to_list()) | set(pairs['next_id'].to_list())
    log(
        f'   next-item: {meta.height:,} feeds, {pairs.height:,} of the {len(feed_ids):,} store feeds have a later feed of the same person '
        f'({time.time() - t0:.0f}s)'
    )
    del meta
    need_s = pl.Series(np.fromiter(need, np.int64, len(need)))
    hist, emb, cand = {}, {}, {}
    nxt = set(pairs['next_id'].to_list())
    first = set(pairs['feed_id'].to_list())
    for i, f in enumerate(files):
        fr = (
            read_feeds([f], ['feed_id', 'item_id', 'history__item_id', 'history__item_id__embedding_idx'])
            .with_columns(pl.col('feed_id').cast(pl.Int64))
            .filter(pl.col('feed_id').is_in(need_s))
        )
        for fid, items, hi, he in fr.iter_rows():
            hist[fid] = np.asarray(hi, np.int32)
            if fid in first:
                cand[fid] = np.asarray(items, np.int32)
            if fid in nxt:
                emb[fid] = np.asarray(he, np.int32)
        if (i + 1) % 64 == 0:
            log(f'   next-item: pass 2 {i + 1}/{len(files)} files ({time.time() - t0:.0f}s)')
    rows_of, n_aligned, n_new = {}, 0, []
    for a, b in pairs.iter_rows():
        if a not in hist or b not in hist or b not in emb:
            continue
        rows = novel_new_events(hist[a], cand.get(a, ()), hist[b], emb[b], k, sig)
        p = align(hist[a], hist[b], sig)
        n_aligned += p >= 0
        if rows:
            rows_of[a] = rows
            n_new.append(len(rows))
    fids = feed_ids.astype(np.int64)
    lists = [rows_of.get(int(f), []) for f in fids]
    vals = target_vectors(load_embeddings(split_dir), lists)
    have = np.isfinite(vals[:, 0])
    info = {
        'store_feeds': int(len(fids)),
        'pairs': int(pairs.height),
        'aligned': int(n_aligned),
        'with_target': int(have.sum()),
        'share_with_target': float(have.mean()),
        'mean_items': float(np.mean(n_new)) if n_new else 0.0,
        'k': k,
        'sig': sig,
        'files': len(files),
        'seconds': round(time.time() - t0),
    }
    log(
        f'   next-item: targets for {have.sum():,} feeds ({have.mean():.1%}), aligned pairs {n_aligned:,} of {pairs.height:,}, '
        f'mean {info["mean_items"]:.2f} items per target ({time.time() - t0:.0f}s)'
    )
    return vals, info


def next_path(out: Path, split: str = 'train') -> Path:
    return Path(out) / f'next_{split}.npz'


def build_store_next(
    out: Path, files: list[Path], split_dir: Path, split: str = 'train', k: int = K_NEW, sig: int = SIG, log=print
) -> dict:
    """next_{split}.npz / .json for every feed of feeds_{split}.npz."""
    from ..nn.distill import store_fingerprint

    with np.load(Path(out) / f'feeds_{split}.npz') as z:
        fid, off, iid = (z[c] for c in ('feed_id', 'offsets', 'item_id'))
    vals, info = build_targets(files, split_dir, fid.astype(np.int64), k, sig, log)
    p = next_path(out, split)
    tmp = p.with_name(p.stem + '.tmp.npz')
    np.savez(
        tmp,
        values=vals.astype(np.float16),
        fingerprint=np.array(store_fingerprint(fid.astype(np.int64), off.astype(np.int64), iid.astype(np.int64))),
    )
    tmp.replace(p)
    p.with_suffix('.json').write_text(json.dumps({'split': split, **info}, indent=1))
    return info


@dataclass
class NextTargets:
    values: np.ndarray


def attach_next(store, out: Path, split: str = 'train'):
    from ..nn.distill import store_fingerprint

    p = next_path(out, split)
    if not p.exists():
        raise FileNotFoundError(f'{p} not found: build it with nxt-build')
    with np.load(p) as z:
        if str(z['fingerprint']) != store_fingerprint(store.feed_id, store.offsets, store.item_id):
            raise ValueError(
                f'{p.name} was built on another store (feeds / rows / candidates differ): rebuild it with nxt-build'
            )
        v = z['values']
    if v.shape != (store.n_feeds, DIM):
        raise ValueError(f'{p.name}: values of shape {v.shape} for a store of {store.n_feeds} feeds')
    store.next = NextTargets(v)
    return store


__all__ = [
    'DIM',
    'K_NEW',
    'SIG',
    'NextTargets',
    'align',
    'attach_next',
    'build_store_next',
    'build_targets',
    'next_feed_pairs',
    'next_path',
    'novel_new_events',
    'target_vectors',
]
