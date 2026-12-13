from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import polars as pl

from avito_ranker_v2 import common as C

COUNTS = ('shown', 'clicks', 'history', 'event1', 'events2to4', 'events5plus')
KEYS = ['half', 'item']
COLS = ('feed_id', 'user_id', 'history__item_id', 'history__event_type')


def half(users):
    return ((users.astype(np.int64) * 2654435761 >> 13) & 1).astype(np.uint8)


def latest_ids(feed, user, timestamp):
    order = np.lexsort((feed, timestamp, user))
    last = np.r_[user[order[:-1]] != user[order[1:]], True]
    return np.sort(feed[order[last]])


def impressions(items, target, groups):
    return (
        pl.DataFrame({'item': items, 'target': target, 'half': groups})
        .group_by(KEYS)
        .agg(
            pl.len().alias('shown'),
            pl.col('target').cast(pl.UInt32).sum().alias('clicks'),
        )
        .with_columns(*[pl.lit(0, pl.UInt32).alias(c) for c in COUNTS[2:]])
    )


def histories(frame, latest):
    feed = frame['feed_id'].to_numpy()
    at = np.searchsorted(latest, feed).clip(max=len(latest) - 1)
    frame = frame.filter(pl.Series(latest[at] == feed))
    frame = (
        frame.select(
            pl.Series('half', half(frame['user_id'].to_numpy())),
            pl.col('history__item_id').alias('item'),
            pl.col('history__event_type').alias('event'),
        )
        .explode(['item', 'event'])
        .filter(pl.col('item') > 0)
    )
    event = pl.col('event')
    return (
        frame.group_by(KEYS)
        .agg(
            pl.len().alias('history'),
            (event == 1).cast(pl.UInt32).sum().alias('event1'),
            event.is_between(2, 4).cast(pl.UInt32).sum().alias('events2to4'),
            (event >= 5).cast(pl.UInt32).sum().alias('events5plus'),
        )
        .with_columns(*[pl.lit(0, pl.UInt32).alias(c) for c in COUNTS[:2]])
    )


def lookup(items, keys, values):
    out = np.zeros((len(items), len(COUNTS)), np.float16)
    if len(keys):
        idx = np.searchsorted(keys, items).clip(max=len(keys) - 1)
        known = keys[idx] == items
        out[known] = values[idx[known]]
    return out


def write_cache(path, tables, train, block=1 << 19):
    with np.load(path / 'cand.npz') as cand:
        items = cand['item']
    groups = None
    if train:
        with np.load(path / 'feeds.npz') as feeds:
            groups = np.repeat(half(feeds['user_id']), np.diff(feeds['c_off']))
    names = ['crosspop.npy'] if train else ['crosspop.npy', 'crosspop_alt.npy']
    for side, name in enumerate(names):
        final = path / name
        temp = final.with_suffix('.tmp')
        cache = np.lib.format.open_memmap(temp, mode='w+', dtype=np.float16, shape=(len(items), len(COUNTS)))
        for start in range(0, len(items), block):
            end = min(start + block, len(items))
            query = items[start:end]
            if train:
                g = groups[start:end]
                result = np.empty((len(query), len(COUNTS)), np.float16)
                for source in (0, 1):
                    mask = g != source
                    result[mask] = lookup(query[mask], *tables[source])
            else:
                result = lookup(query, *tables[side])
            cache[start:end] = result
        cache.flush()
        del cache
        os.replace(temp, final)


def build(chunk=32):
    paths = C.impression_files('train')
    if not paths or chunk <= 0:
        raise ValueError('expected train parquet files and a positive store chunk size')
    marker = C.STORE / '.crosspop_done'
    train = [C.STORE / f'train_{a}_{min(a + chunk, len(paths))}' for a in range(0, len(paths), chunk)]
    expected = [
        *(p / 'crosspop.npy' for p in train),
        *(C.STORE / s / n for s in ('val', 'test') for n in ('crosspop.npy', 'crosspop_alt.npy')),
    ]
    if marker.exists() and all(p.is_file() for p in expected):
        print(f'crosspop: existing cache verified present in {C.STORE}', flush=True)
        return
    marker.unlink(missing_ok=True)
    fields = ('feed_id', 'user_id', 'ts')
    cols = {name: [] for name in fields}
    for path in train:
        with np.load(path / 'feeds.npz') as f:
            for name in fields:
                cols[name].append(f[name])
    latest = latest_ids(*(np.concatenate(cols[name]) for name in fields))
    del cols
    parts = []
    for start, path in zip(range(0, len(paths), chunk), train, strict=True):
        with np.load(path / 'feeds.npz') as f, np.load(path / 'cand.npz') as c:
            groups = np.repeat(half(f['user_id']), np.diff(f['c_off']))
            part = impressions(c['item'], c['tgt'], groups)
            parts.append(part.select(*KEYS, *COUNTS))
        del groups, part
        for lo in range(start, min(start + chunk, len(paths)), 4):
            raw = pl.concat([pl.read_parquet(p, columns=COLS) for p in paths[lo : min(lo + 4, start + chunk)]])
            parts.append(histories(raw, latest).select(*KEYS, *COUNTS))
        print(f'crosspop: aggregated {min(start + chunk, len(paths))}/{len(paths)} train shards', flush=True)
    merged = pl.concat(parts, rechunk=False).group_by(KEYS).agg(pl.col(COUNTS).sum()).sort(KEYS)
    del parts
    tables = []
    for side in (0, 1):
        one = merged.filter(pl.col('half') == side)
        tables.append((one['item'].to_numpy(), np.log1p(one.select(COUNTS).to_numpy()).astype(np.float16)))
        print(f'crosspop: fold {side}: {one.height:,} items', flush=True)
    del merged
    for path in [*train, C.STORE / 'val', C.STORE / 'test']:
        write_cache(path, tables, path in train)
        print(f'crosspop: cached {path.name}', flush=True)
    marker.write_text(f'{len(paths)} train shards, chunk {chunk}\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--chunk', type=int, default=32)
    build(p.parse_args().chunk)
