from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from ..data import load_embeddings, read_feeds
from ..features import _translate, gather_rows
from .encoding import QuantileEncoder
from .storage import save_npz_atomic

EXCLUDED = {
    'feed_id',
    'item_id',
    'user_id',
    'timestamp',
    'day',
    'item_id__embedding_idx',
    'target',
    'pos',
    'pos_rel',
    'category_id',
}


@dataclass
class FeedStore:
    feed_id: np.ndarray
    offsets: np.ndarray
    day: np.ndarray
    m: np.ndarray
    user_emb: np.ndarray
    x: np.ndarray
    pos_rel: np.ndarray
    cat: np.ndarray
    target: np.ndarray
    item_id: np.ndarray
    item_tok: np.ndarray
    emb: np.ndarray
    columns: list[str]
    x_extra: np.ndarray | None = None
    cvb: object | None = None
    fate: object | None = None
    sid: object | None = None

    @property
    def n_feeds(self) -> int:
        return len(self.feed_id)

    @property
    def n_num(self) -> int:
        """Numeric inputs of the model: the store's columns plus the attached extra ones."""
        return len(self.columns)

    def save(self, path: Path) -> None:
        if self.x_extra is not None:
            raise ValueError(
                'a store with attached extra inputs is not saved: the extra blocks live in their own xext_*.npz files'
            )
        if self.cvb is not None:
            raise ValueError('a store with an attached attention bias is not saved: it lives in its own cvb_*.npz file')
        if self.fate is not None:
            raise ValueError(
                'a store with attached item-fate targets is not saved: they live in their own fate_*.npz file'
            )
        if self.sid is not None:
            raise ValueError(
                'a store with attached semantic-ID codes is not saved: they live in their own sid_*.npz file'
            )
        save_npz_atomic(
            path,
            {
                **{k: v for k, v in self.__dict__.items() if k not in ('columns', 'x_extra', 'cvb', 'fate', 'sid')},
                'columns': np.array(self.columns),
            },
        )

    @classmethod
    def load(cls, path: Path) -> 'FeedStore':
        z = np.load(path)
        d = {k: z[k] for k in z.files}
        d['columns'] = [str(c) for c in d['columns']]
        return cls(**d)

    def subset(self, feed_ids: np.ndarray) -> 'FeedStore':
        if self.cvb is not None:
            raise ValueError('subset of a store with an attached attention bias: attach it to the subset store instead')
        keep = np.flatnonzero(np.isin(self.feed_id, feed_ids))
        lengths = np.diff(self.offsets)
        rows = (
            np.concatenate([np.arange(self.offsets[g], self.offsets[g + 1]) for g in keep])
            if len(keep)
            else np.zeros(0, np.int64)
        )
        new_offsets = np.r_[0, np.cumsum(lengths[keep])]
        from dataclasses import replace

        fate = None
        if self.fate is not None:
            fate = replace(self.fate, values=self.fate.values[rows])
        sid = None if self.sid is None else replace(self.sid, items=self.sid.items[rows])
        return FeedStore(
            self.feed_id[keep],
            new_offsets,
            self.day[keep],
            self.m[keep],
            self.user_emb[keep],
            self.x[rows],
            self.pos_rel[rows],
            self.cat[rows],
            self.target[rows],
            self.item_id[rows],
            self.item_tok[rows],
            self.emb,
            self.columns,
            None if self.x_extra is None else self.x_extra[rows],
            fate=fate,
            sid=sid,
        )


def numeric_columns(frame_columns: list[str]) -> list[str]:
    return [c for c in frame_columns if c not in EXCLUDED]


X_DTYPES = ('float16', 'uint8')
UINT8_SCALE = 255.0


def encode_rows(
    lf: pl.LazyFrame,
    cols: list[str],
    encoder: QuantileEncoder,
    n_rows: int,
    chunk_rows: int = 2_000_000,
    dtype: str = 'float16',
) -> np.ndarray:
    if dtype not in X_DTYPES:
        raise ValueError(f'store x dtype must be one of {X_DTYPES}, got {dtype!r}')
    x = np.empty((n_rows, len(cols)), np.dtype(dtype))
    for off in range(0, n_rows, chunk_rows):
        part = lf.slice(off, chunk_rows).select(cols).collect()
        if dtype == 'uint8':
            for j, c in enumerate(cols):
                x[off : off + part.height, j] = np.rint(encoder.transform_column(part[c].to_numpy(), c) * UINT8_SCALE)
        else:
            x[off : off + part.height] = encoder.transform(part, cols)
        del part
    return x


def build_feed_store(
    features_path: Path | list[Path],
    split_dir: Path,
    files: list[Path],
    encoder: QuantileEncoder | None,
    n_bins: int = 128,
    chunk_rows: int = 2_000_000,
    x_dtype: str = 'float16',
) -> tuple[FeedStore, QuantileEncoder]:
    t = time.time()
    lf = pl.scan_parquet(features_path)
    schema_cols = lf.collect_schema().names()
    cols = numeric_columns(schema_cols)
    optional = [c for c in ('target', 'pos') if c in schema_cols]
    keys = lf.select('feed_id', 'item_id', 'item_id__embedding_idx', 'category_id', 'day', 'M', *optional).collect()
    n_rows = keys.height

    def take(col: str) -> np.ndarray:
        nonlocal keys
        a = keys[col].to_numpy()
        keys = keys.drop(col)
        return a

    feed = take('feed_id').astype(np.int64)
    if np.any(np.diff(feed) < 0):
        raise ValueError('feature table must be sorted by feed_id')
    starts = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
    offsets = np.r_[starts, len(feed)]
    feed_ids = feed[starts]
    del feed
    M = take('M')
    m = M[starts].astype(np.int16)
    if 'pos' in keys.columns:
        pos_rel = (take('pos').astype(np.float32) / np.maximum(M.astype(np.float32) - 1, 1)).astype(np.float16)
    else:
        pos_rel = np.zeros(n_rows, np.float16)
    del M
    day = take('day')[starts].astype(np.int16)
    cat = take('category_id').astype(np.int16)
    target = take('target').astype(np.int8) if 'target' in keys.columns else np.zeros(n_rows, np.int8)
    item_id = take('item_id').astype(np.int64)
    raw_idx = keys['item_id__embedding_idx'].fill_null(-1).to_numpy().astype(np.int64)
    del keys
    uniq = np.unique(raw_idx[raw_idx >= 0])
    item_tok = _translate(raw_idx, uniq).astype(np.int32)
    del raw_idx
    if encoder is None:
        encoder = QuantileEncoder(n_bins).fit_lazy(lf, cols, n_rows)
    elif encoder.columns != cols:
        raise ValueError("encoder columns differ from the table's numeric columns")
    x = encode_rows(lf, cols, encoder, n_rows, chunk_rows, x_dtype)

    users = (
        read_feeds(files, columns=['feed_id', 'user_embedding'])
        .with_columns(pl.col('feed_id').cast(pl.Int64))
        .sort('feed_id')
    )
    users = pl.DataFrame({'feed_id': feed_ids}).join(users, on='feed_id', how='left')
    if users['user_embedding'].null_count():
        raise ValueError(f'{users["user_embedding"].null_count()} feeds without user_embedding in the given files')
    user_emb = np.stack(users['user_embedding'].to_numpy()).astype(np.int8)
    del users
    emb = gather_rows(load_embeddings(split_dir, in_memory=False), uniq)
    store = FeedStore(
        feed_id=feed_ids,
        offsets=offsets.astype(np.int64),
        day=day,
        m=m,
        user_emb=user_emb,
        x=x,
        pos_rel=pos_rel,
        cat=cat,
        target=target,
        item_id=item_id,
        item_tok=item_tok,
        emb=emb,
        columns=cols,
    )
    print(
        f'feed store: {store.n_feeds:,} feeds, {n_rows:,} rows, {len(cols)} numeric features ({x.dtype}), {len(uniq):,} embeddings '
        f'({emb.nbytes / 2**20:.0f} MB), {time.time() - t:.0f}s',
        flush=True,
    )
    return store, encoder


def store_summary(store: FeedStore) -> dict:
    return {
        'feeds': int(store.n_feeds),
        'rows': int(len(store.target)),
        'features': len(store.columns),
        'positives_per_feed': float(store.target.sum() / store.n_feeds),
        'embeddings': int(store.emb.shape[0]),
    }


def write_summary(path: Path, info: dict) -> None:
    path.write_text(json.dumps(info, indent=1))
