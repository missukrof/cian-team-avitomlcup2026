from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from .distill import store_fingerprint
from .encoding import QuantileEncoder
from .feeds import FeedStore
from .storage import save_npz_atomic

SPLITS = ('train', 'val', 'test')
MISSING = -1e30
NA_INDICATOR_SHARE = 0.005


def extra_path(out: Path, split: str, name: str, tag: str | None = None) -> Path:
    return Path(out) / f'xext_{split}_{name}{f"_{tag}" if tag else ""}.npz'


def edges_path(out: Path, name: str) -> Path:
    return Path(out) / f'xext_{name}_edges.npz'


def column_name(name: str, col: str) -> str:
    return f'x_{name}_{col}'.replace('.', 'p')


def _store_keys(out: Path, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(feed_id, offsets, item_id) of a store without loading x (npz members load one by one)."""
    with np.load(Path(out) / f'feeds_{split}.npz') as z:
        return z['feed_id'].astype(np.int64), z['offsets'].astype(np.int64), z['item_id'].astype(np.int64)


def _source_columns(paths: list[Path]) -> list[str]:
    names = pl.scan_parquet(paths).collect_schema().names()
    if 'feed_id' not in names or 'item_id' not in names:
        raise ValueError(f'extra sources need feed_id and item_id columns, got {names[:6]}...')
    return [c for c in names if c not in ('feed_id', 'item_id')]


def aligned_values(
    paths: list[Path],
    feed_id: np.ndarray,
    offsets: np.ndarray,
    item_id: np.ndarray,
    columns: list[str],
    n_chunks: int = 16,
) -> np.ndarray:
    n = int(offsets[-1])
    out = np.full((n, len(columns)), np.nan, np.float32)
    lf = (
        pl.scan_parquet(paths)
        .select('feed_id', 'item_id', *columns)
        .with_columns(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64))
    )
    bounds = np.linspace(0, len(feed_id), n_chunks + 1).astype(int)
    found = 0
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        lo, hi = int(feed_id[a]), int(feed_id[b - 1])
        r0, r1 = int(offsets[a]), int(offsets[b])
        keys = pl.DataFrame(
            {
                'feed_id': np.repeat(feed_id[a:b], np.diff(offsets[a : b + 1])),
                'item_id': item_id[r0:r1],
                'row': np.arange(r0, r1, dtype=np.int64),
            }
        )
        src = lf.filter(pl.col('feed_id').is_between(lo, hi)).collect()
        if src.select(pl.struct('feed_id', 'item_id').is_duplicated().any()).item():
            if src.unique(maintain_order=True).select(pl.struct('feed_id', 'item_id').is_duplicated().any()).item():
                raise ValueError(
                    f'conflicting duplicate (feed_id, item_id) rows in the extra sources for feeds {lo}..{hi}'
                )
            src = src.unique(subset=['feed_id', 'item_id'], keep='first', maintain_order=True)
        j = keys.join(src, on=['feed_id', 'item_id'], how='inner')
        out[j['row'].to_numpy()] = j.select(columns).to_numpy().astype(np.float32)
        found += j.height
    if found != n:
        raise ValueError(
            f'extra sources cover {found:,} of {n:,} store rows: build them for the same feeds and candidates'
        )
    return out


def encode_extra(
    out: Path,
    name: str,
    sources: dict[str, list[Path]],
    tags: dict[str, list[Path]] | None = None,
    n_bins: int = 128,
    sample_rows: int = 2_000_000,
) -> dict:
    out = Path(out)
    if 'train' not in sources:
        raise ValueError('the train source is required (it fits the quantile edges)')
    cols = _source_columns(sources['train'])
    for split, paths in sources.items():
        if _source_columns(paths) != cols:
            raise ValueError(f"{split}: columns differ from train's")
    info = {'name': name, 'source_columns': cols, 'splits': {}}
    encoder, na_cols = None, []
    jobs = [(s, None, p) for s, p in sources.items()] + [
        (k.split(':')[0], k.split(':')[1], p) for k, p in (tags or {}).items()
    ]
    jobs.sort(key=lambda j: j[0] != 'train')
    for split, tag, paths in jobs:
        if split not in SPLITS:
            raise ValueError(f'unknown split {split!r}')
        fid, off, iid = _store_keys(out, split)
        vals = aligned_values(paths, fid, off, iid, cols)
        if encoder is None:
            step = max(1, len(vals) // sample_rows)
            sample = pl.DataFrame({c: vals[::step, j] for j, c in enumerate(cols)})
            encoder = QuantileEncoder(n_bins).fit(sample, cols, sample_rows=max(sample_rows, sample.height))
            encoder.save(edges_path(out, name))

            na_cols, seen = [], set()
            for c in cols:
                nan = ~np.isfinite(sample[c].to_numpy())
                key = np.packbits(nan).tobytes()
                if nan.mean() >= NA_INDICATOR_SHARE and key not in seen:
                    seen.add(key)
                    na_cols.append(c)
            info['columns'] = [column_name(name, c) for c in cols] + [column_name(name, f'{c}_na') for c in na_cols]
            info['na_columns'] = na_cols
        x, missing = _encode_values(vals, cols, na_cols, encoder)
        del vals
        fp = store_fingerprint(fid, off, iid)
        save_npz_atomic(
            extra_path(out, split, name, tag),
            {'x': x, 'columns': np.array(info['columns']), 'fingerprint': np.array(fp)},
        )
        info['splits'][f'{split}{f":{tag}" if tag else ""}'] = {'rows': int(len(x)), 'missing_share': missing}
    Path(out / f'xext_{name}.json').write_text(json.dumps(info, indent=1))
    return info


def _encode_values(
    vals: np.ndarray, cols: list[str], na_cols: list[str], encoder: QuantileEncoder
) -> tuple[np.ndarray, dict]:
    x = np.empty((len(vals), len(cols) + len(na_cols)), np.float16)
    missing = {}
    for j, c in enumerate(cols):
        v = vals[:, j]
        nan = ~np.isfinite(v)
        missing[c] = float(nan.mean())
        x[:, j] = encoder.transform_column(np.where(nan, MISSING, v), c)
        if c in na_cols:
            x[:, len(cols) + na_cols.index(c)] = nan
    return x, missing


def encode_tagged(out: Path, name: str, tags: dict[str, list[Path]]) -> dict:
    out = Path(out)
    info_path = out / f'xext_{name}.json'
    if not info_path.exists() or not edges_path(out, name).exists():
        raise FileNotFoundError(
            f'block {name!r} is not encoded in {out} (no {info_path.name} / {edges_path(out, name).name})'
        )
    info = json.loads(info_path.read_text())
    encoder = QuantileEncoder.load(edges_path(out, name))
    cols, na_cols = list(info['source_columns']), list(info.get('na_columns', []))
    if sorted(encoder.columns) != sorted(cols):
        raise ValueError(f'{edges_path(out, name).name} holds edges of other columns than {info_path.name}')
    for key, paths in tags.items():
        split, _, tag = key.partition(':')
        if split not in SPLITS or not tag:
            raise ValueError(f'bad tag {key!r}: expected <split>:<tag>')
        if _source_columns(paths) != cols:
            raise ValueError(f"{key}: columns differ from the block's {cols}")
        fid, off, iid = _store_keys(out, split)
        x, missing = _encode_values(aligned_values(paths, fid, off, iid, cols), cols, na_cols, encoder)
        save_npz_atomic(
            extra_path(out, split, name, tag),
            {'x': x, 'columns': np.array(info['columns']), 'fingerprint': np.array(store_fingerprint(fid, off, iid))},
        )
        info['splits'][key] = {'rows': int(len(x)), 'missing_share': missing}
        del x
    info_path.write_text(json.dumps(info, indent=1))
    return info


def attach_extra(
    store: FeedStore, out: Path, split: str, names: list[str] | tuple[str, ...], tag: str | None = None
) -> FeedStore:
    if not names:
        return store
    fp = store_fingerprint(store.feed_id, store.offsets, store.item_id)
    paths, cols, widths = [], [], []
    for name in names:
        path = (
            extra_path(out, split, name, tag)
            if tag and extra_path(out, split, name, tag).exists()
            else extra_path(out, split, name)
        )
        if not path.exists():
            raise FileNotFoundError(f'{path} not found: build it with nn-extra-encode --name {name}')
        with np.load(path) as z:
            if str(z['fingerprint']) != fp:
                raise ValueError(
                    f'{path.name} was aligned to another feeds_{split}.npz (feeds / rows / candidates differ)'
                )
            c = [str(v) for v in z['columns']]
        paths.append(path)
        cols += c
        widths.append(len(c))
    clash = set(cols) & set(store.columns)
    if clash or len(set(cols)) != len(cols):
        raise ValueError(f"extra columns repeat the store's or each other: {sorted(clash)[:5] or cols}")
    n = len(store.target)
    old = 0 if store.x_extra is None else store.x_extra.shape[1]
    xe = np.empty((n, old + len(cols)), np.float16)
    if old:
        xe[:, :old] = store.x_extra
    k = old
    for path, w in zip(paths, widths):
        with np.load(path) as z:
            block = z['x']
        if block.shape != (n, w):
            raise ValueError(f'{path.name}: {block.shape} values for {n} store rows')
        xe[:, k : k + w] = block
        k += w
        del block
    store.x_extra = xe
    store.columns = list(store.columns) + cols
    return store


def load_store(out: Path, split: str, names: list[str] | tuple[str, ...] = (), tag: str | None = None) -> FeedStore:
    return attach_extra(FeedStore.load(Path(out) / f'feeds_{split}.npz'), out, split, names, tag)
