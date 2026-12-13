from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

CANDIDATE_LIST_COLUMNS = ['item_id', 'category_id', 'f1', 'f2', 'f3', 'f4', 'f5', 'item_id__embedding_idx']
HISTORY_COLUMNS = [
    'history__item_id',
    'history__category_id',
    'history__event_type',
    'history__event_source',
    'history__item_id__embedding_idx',
]
SCALAR_COLUMNS = ['feed_id', 'timestamp', 'user_id', 'user_embedding']
MSK_OFFSET = 3 * 3600
PARTS_SUFFIX = '.parts'


def feature_table_name(split: str) -> str:
    return 'features_train_sample' if split == 'train' else f'features_{split}'


def feature_table(art: Path, split: str) -> Path | list[Path]:
    name = feature_table_name(split)
    single, parts_dir = art / f'{name}.parquet', art / f'{name}{PARTS_SUFFIX}'
    has_parts = parts_dir.is_dir()
    if single.exists() and has_parts:
        raise FileExistsError(f'both {single.name} and {parts_dir.name}/ exist in {art}: remove one')
    if has_parts:
        parts = sorted(parts_dir.glob('part-*.parquet'))
        if not parts:
            raise FileNotFoundError(f'{parts_dir} has no part files')
        return parts
    if single.exists():
        return single
    raise FileNotFoundError(f'no {name}.parquet or {name}{PARTS_SUFFIX}/ in {art}')


def feature_table_exists(art: Path, split: str) -> bool:
    try:
        feature_table(art, split)
        return True
    except FileNotFoundError:
        return False


def impression_files(split_dir: Path) -> list[Path]:
    files = sorted((split_dir / 'impressions').glob('*.parquet'))
    if not files:
        raise FileNotFoundError(f'no parquet files under {split_dir / "impressions"}')
    return files


def split_columns(split_dir: Path) -> list[str]:
    return pl.scan_parquet(impression_files(split_dir)[0]).collect_schema().names()


def read_feeds(files: list[Path], columns: list[str] | None = None) -> pl.DataFrame:
    """Read whole feeds (list columns intact) from the given part files."""
    return pl.read_parquet(files, columns=columns)


def load_embeddings(split_dir: Path, in_memory: bool = False) -> np.ndarray | np.memmap:
    meta = json.loads((split_dir / 'item_embeddings' / 'data.meta').read_text())
    mm = np.memmap(
        split_dir / 'item_embeddings' / 'data.memmap',
        dtype=meta['dtype'],
        mode='r',
        shape=tuple(meta['shape']),
        order=meta['order'],
    )
    return np.asarray(mm) if in_memory else mm


def msk_day(timestamp: pl.Expr | pl.Series | np.ndarray):
    """Day index in Moscow time (UTC+3); val/test days then align with calendar dates."""
    if isinstance(timestamp, np.ndarray):
        return (timestamp.astype(np.int64) + MSK_OFFSET) // 86400
    return (timestamp.cast(pl.Int64) + MSK_OFFSET) // 86400


def sample_train_files(split_dir: Path, n_files: int, seed: int) -> list[Path]:
    files = impression_files(split_dir)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(files), size=min(n_files, len(files)), replace=False))
    return [files[i] for i in idx]
