from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from avito_ranker_v2 import common as C
from avito_ranker_v2.store import build_store

N_EMB, N_ITEMS = 400, 300
DAY_B = C.VAL_B_DAY * 86400 - 3 * 3600
MSK0 = lambda day: day * 86400 - 3 * 3600


def _impressions(rng, n_feeds: int, split: str, feed0: int) -> pl.DataFrame:
    rows = []
    for i in range(n_feeds):
        M = int(rng.integers(5, 21))
        L = [0, 1, 3][i] if i < 3 else int(rng.integers(0, 41))
        items = rng.choice(N_ITEMS, M, replace=False).astype(np.int32)
        eidx = rng.integers(0, N_EMB, M).astype(np.int32)
        eidx[rng.random(M) < 0.05] = -1
        heidx = rng.integers(0, 60, L).astype(np.int32)
        heidx[rng.random(L) < 0.1] = -1
        tgt = (rng.random(M) < 0.15).astype(np.int8)
        if i % 4 == 0:
            tgt[:] = 0
        elif tgt.sum() == 0:
            tgt[rng.integers(M)] = 1
        if split == 'train':
            ts = MSK0(20702 + int(rng.integers(0, 14))) + int(rng.integers(0, 86000))
        elif split == 'val':
            ts = DAY_B + (-3600 if i % 2 else 3600) + int(rng.integers(0, 600))
        else:
            ts = MSK0(20722 + i % 4) + int(rng.integers(0, 86000))
        r = dict(
            feed_id=feed0 + i,
            timestamp=ts,
            user_id=int(rng.integers(0, 50)),
            category_id=rng.integers(0, 6, M).astype(np.int8).tolist(),
            **{f'f{k}': rng.normal(size=M).astype(np.float32).tolist() for k in range(1, 6)},
            target=tgt.tolist(),
            item_id__embedding_idx=eidx.tolist(),
            item_id=items.tolist(),
            user_embedding=rng.integers(-100, 100, 128).astype(np.int8).tolist(),
            history__item_id=rng.integers(0, N_ITEMS, L).astype(np.int32).tolist(),
            history__category_id=rng.integers(0, 6, L).astype(np.int8).tolist(),
            history__event_type=rng.integers(1, 5, L).astype(np.int8).tolist(),
            history__event_source=rng.integers(0, 5, L).astype(np.int8).tolist(),
            history__item_id__embedding_idx=heidx.tolist(),
        )
        if split == 'train':
            r['pos'] = np.arange(M, dtype=np.int16).tolist()
        rows.append(r)
    schema = {
        'feed_id': pl.Int32,
        'timestamp': pl.Int32,
        'user_id': pl.Int32,
        'category_id': pl.List(pl.Int8),
        **{f'f{k}': pl.List(pl.Float32) for k in range(1, 6)},
        'target': pl.List(pl.Int8),
        'item_id__embedding_idx': pl.List(pl.Int32),
        'item_id': pl.List(pl.Int32),
        'user_embedding': pl.List(pl.Int8),
        'history__item_id': pl.List(pl.Int32),
        'history__category_id': pl.List(pl.Int8),
        'history__event_type': pl.List(pl.Int8),
        'history__event_source': pl.List(pl.Int8),
        'history__item_id__embedding_idx': pl.List(pl.Int32),
    }
    if split == 'train':
        schema['pos'] = pl.List(pl.Int16)
    df = pl.DataFrame(rows, schema=schema)
    return df.drop('target') if split == 'test' else df


@pytest.fixture(scope='session')
def env(tmp_path_factory):
    rng = np.random.default_rng(0)
    root = tmp_path_factory.mktemp('competition')
    feed0 = 1000
    for split, sizes in {'train': [80, 80], 'val': [40], 'test': [30]}.items():
        (root / split / 'impressions').mkdir(parents=True)
        for k, n in enumerate(sizes):
            _impressions(rng, n, split, feed0).write_parquet(root / split / 'impressions' / f'part-{k:05d}.parquet')
            feed0 += n
        e = root / split / 'item_embeddings'
        e.mkdir()
        emb = np.memmap(e / 'data.memmap', dtype='int8', mode='w+', shape=(N_EMB, 128))
        emb[:] = rng.integers(-127, 127, (N_EMB, 128))
        emb.flush()
        (e / 'data.meta').write_text(json.dumps({'dtype': 'int8', 'shape': [N_EMB, 128], 'order': 'C'}))
    test = pl.read_parquet(root / 'test' / 'impressions' / '*.parquet')
    test.select('feed_id', 'item_id').explode('item_id').with_columns(score=pl.lit(0.0, pl.Float32)).write_parquet(
        root / 'sample_submission.parquet'
    )
    work = tmp_path_factory.mktemp('work')
    C.DATA, C.STORE, C.ART = root, work / 'store', work / 'art'
    for split, files in (('train', '0:1'), ('train', '1:2'), ('val', None), ('test', None)):
        build_store(split, files, log=lambda *a: None)
    return {'data': root, 'work': work}
