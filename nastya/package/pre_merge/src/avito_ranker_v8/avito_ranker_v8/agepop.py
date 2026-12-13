from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl

from avito_ranker_v2 import common as C
from avito_ranker_v2.stats import LAST_DAY

from .crosspop import COLS, COUNTS, half

AGES = (2, 4, 6, 8, 10)
VAL_KS = (0, 4, 7)
Q = 16.0
SHIFT = 5
META = 'agepop_meta.json'
t0 = time.time()


def log(m):
    print(f'[{time.time() - t0:6.0f}s] agepop: {m}', flush=True)


def quantize(counts: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.log1p(counts.astype(np.float64)) * Q), 0, 255).astype(np.uint8)


def dequantize(q: np.ndarray) -> np.ndarray:
    return (q.astype(np.float32) / Q).astype(np.float16)


def ranges(feed, user, ts, day_idx, nday):
    order = np.lexsort((feed, ts, user))
    u, d = user[order], day_idx[order]
    nxt = np.r_[u[:-1] == u[1:], False]
    end = np.where(nxt, np.r_[d[1:], 0], nday)
    keep = end > d
    return pl.DataFrame(
        {
            'feed_id': feed[order][keep].astype(np.int64),
            'start': d[keep].astype(np.int8),
            'end': end[keep].astype(np.int8),
        }
    )


def history_deltas(raw: pl.DataFrame, snap: pl.DataFrame, nday: int) -> pl.DataFrame:
    f = raw.with_columns(pl.col('feed_id').cast(pl.Int64)).join(snap, on='feed_id', how='inner')
    f = (
        f.select(
            pl.col('user_id').map_batches(lambda s: pl.Series(half(s.to_numpy()))).alias('half'),
            'start',
            'end',
            pl.col('history__item_id').alias('item'),
            pl.col('history__event_type').alias('event'),
        )
        .explode(['item', 'event'])
        .filter(pl.col('item') > 0)
    )
    e = pl.col('event')
    agg = f.group_by('half', 'item', 'start', 'end').agg(
        pl.len().cast(pl.Int32).alias('history'),
        (e == 1).cast(pl.Int32).sum().alias('event1'),
        e.is_between(2, 4).cast(pl.Int32).sum().alias('events2to4'),
        (e >= 5).cast(pl.Int32).sum().alias('events5plus'),
    )
    cols = ['history', 'event1', 'events2to4', 'events5plus']
    plus = agg.select('half', 'item', pl.col('start').alias('day'), *cols)
    minus = agg.filter(pl.col('end') < nday).select(
        'half', 'item', pl.col('end').alias('day'), *[(-pl.col(c)).alias(c) for c in cols]
    )
    return pl.concat([plus, minus]).with_columns(
        pl.lit(0, pl.Int32).alias('shown'), pl.lit(0, pl.Int32).alias('clicks')
    )


def build_tables(train, paths, chunk, first, nday):
    cols = {n: [] for n in ('feed_id', 'user_id', 'ts')}
    for p in train:
        with np.load(p / 'feeds.npz') as f:
            for n in cols:
                cols[n].append(f[n])
    feed, user, ts = (np.concatenate(cols[n]) for n in ('feed_id', 'user_id', 'ts'))
    di = C.msk_day(ts).astype(np.int64) - first
    if di.min() < 0 or di.max() >= nday:
        raise ValueError(f'train days outside [{first}, {first + nday - 1}]')
    snap = ranges(feed, user, ts, di, nday)
    log(f'{len(feed):,} train feeds, {snap.height:,} history snapshots with a non-empty cut range')
    del cols, feed, user, ts, di
    keys = ['half', 'item', 'day']

    def norm(x):
        return x.select(
            pl.col('half').cast(pl.UInt8),
            pl.col('item').cast(pl.Int32),
            pl.col('day').cast(pl.Int8),
            *[pl.col(c).cast(pl.Int32) for c in COUNTS],
        )

    parts = []
    for start, p in zip(range(0, len(paths), chunk), train, strict=True):
        local = []
        with np.load(p / 'feeds.npz') as f, np.load(p / 'cand.npz') as c:
            rep = np.diff(f['c_off'])
            frame = pl.DataFrame(
                {
                    'half': np.repeat(half(f['user_id']), rep),
                    'item': c['item'],
                    'day': np.repeat((C.msk_day(f['ts']) - first).astype(np.int8), rep),
                    'tgt': c['tgt'],
                }
            )
        local.append(
            norm(
                frame.group_by('half', 'item', 'day').agg(
                    pl.len().alias('shown'),
                    pl.col('tgt').cast(pl.Int32).sum().alias('clicks'),
                    *[pl.lit(0, pl.Int32).alias(n) for n in COUNTS[2:]],
                )
            )
        )
        del frame
        for lo in range(start, min(start + chunk, len(paths)), 4):
            raw = pl.concat([pl.read_parquet(q, columns=COLS) for q in paths[lo : min(lo + 4, start + chunk)]])
            local.append(norm(history_deltas(raw, snap, nday)))
            del raw
        parts.append(pl.concat(local).group_by(keys).agg(pl.col(COUNTS).sum()))
        del local
        log(f'deltas {min(start + chunk, len(paths))}/{len(paths)} shards, {sum(x.height for x in parts):,} rows kept')
    d = pl.concat(parts, rechunk=False)
    del parts
    d = d.group_by(keys).agg(pl.col(COUNTS).sum()).sort(keys)
    d = d.with_columns([pl.col(c).cum_sum().over(['half', 'item']) for c in COUNTS])
    neg = d.select([(pl.col(c) < 0).sum() for c in COUNTS]).row(0)
    if any(neg):
        raise ValueError(f'negative cumulative counts {neg}: snapshot deltas are inconsistent')
    tables = []
    for side in (0, 1):
        one = d.filter(pl.col('half') == side)
        k = (one['item'].to_numpy().astype(np.int64) << SHIFT) | one['day'].to_numpy().astype(np.int64)
        if not np.all(k[1:] > k[:-1]):
            raise ValueError('keys not strictly increasing')
        tables.append((k, quantize(one.select(COUNTS).to_numpy())))
        log(f'half {side}: {one["item"].n_unique():,} items, {len(k):,} (item, change day) rows')
    return tables


def eval_cut(k, first, nday):
    return nday - 1 if k == 0 else LAST_DAY - k - first


def eval_age(day, k, first):
    ref = LAST_DAY - k
    return (np.asarray(day, np.int64) - ref).astype(np.float32), np.float32(ref - first + 1)


def lookup(table, items, cut):
    keys, vals = table
    items = np.asarray(items, np.int64)
    cut = np.broadcast_to(np.asarray(cut, np.int64), items.shape)
    q = (items << SHIFT) | np.clip(cut, 0, (1 << SHIFT) - 1)
    pos = np.searchsorted(keys, q, side='right') - 1
    pc = np.clip(pos, 0, len(keys) - 1)
    ok = (pos >= 0) & (cut >= 0) & ((keys[pc] >> SHIFT) == items)
    out = np.zeros((len(items), len(COUNTS)), np.uint8)
    out[ok] = vals[pc[ok]]
    return out


def write(path, rows_fn, n, block=1 << 20):
    tmp = path.with_suffix('.tmp.npy')
    cache = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.uint8, shape=(n, len(COUNTS)))
    for s in range(0, n, block):
        e = min(s + block, n)
        cache[s:e] = rows_fn(s, e)
    cache.flush()
    del cache
    os.replace(tmp, path)


def build(ages=AGES, ks=VAL_KS, chunk=32):
    paths = C.impression_files('train')
    train = [C.STORE / f'train_{a}_{min(a + chunk, len(paths))}' for a in range(0, len(paths), chunk)]
    marker = C.STORE / '.agepop_done'
    marker.unlink(missing_ok=True)
    days = [C.msk_day(np.load(p / 'feeds.npz')['ts']) for p in train]
    first, top = int(min(d.min() for d in days)), int(max(d.max() for d in days))
    nday = top - first + 1
    del days
    if nday > (1 << SHIFT):
        raise ValueError('too many train days for the key layout')
    log(f'train days {first}..{top} ({nday}, last full day {LAST_DAY}); ages {ages}; val ks {ks}')
    tables = build_tables(train, paths, chunk, first, nday)
    for p in train:
        with np.load(p / 'feeds.npz') as f, np.load(p / 'cand.npz') as c:
            rep = np.diff(f['c_off'])
            other = 1 - np.repeat(half(f['user_id']), rep).astype(np.int64)
            di = np.repeat(C.msk_day(f['ts']).astype(np.int64) - first, rep)
            items = c['item']
        for a in ages:

            def rows(s, e, a=a):
                out = np.empty((e - s, len(COUNTS)), np.uint8)
                for side in (0, 1):
                    m = other[s:e] == side
                    out[m] = lookup(tables[side], items[s:e][m], di[s:e][m] - a)
                return out

            write(p / f'crosspop_a{a}.npy', rows, len(items))
        zero = {a: float((np.load(p / f'crosspop_a{a}.npy', mmap_mode='r')[:, 0] == 0).mean()) for a in ages}
        log(
            f'{p.name}: written ages {list(ages)}; empty shown share {json.dumps({a: round(z, 3) for a, z in zero.items()})}'
        )
    for split, kk in (('val', ks), ('test', (0,))):
        with np.load(C.STORE / split / 'cand.npz') as c:
            items = c['item']
        for k in kk:
            cut = eval_cut(k, first, nday)
            for side, suffix in ((0, ''), (1, '_alt')):
                write(
                    C.STORE / split / f'crosspop_k{k}{suffix}.npy',
                    lambda s, e, side=side, cut=cut: lookup(tables[side], items[s:e], cut),
                    len(items),
                )
            z = float((np.load(C.STORE / split / f'crosspop_k{k}.npy', mmap_mode='r')[:, 0] == 0).mean())
            log(f'{split} k{k} (cut day {first + cut}): empty shown share {z:.3f}')
    check_k0()
    (C.STORE / META).write_text(
        json.dumps({'first_day': first, 'nday': nday, 'last_day': LAST_DAY, 'ages': list(ages), 'ks': list(ks), 'q': Q})
    )
    marker.write_text(f'ages {list(ages)} ks {list(ks)}\n')
    log('done')


def check_k0(tol=1 / 32 + 2e-3):
    """val / test k0 = crosspop.npy / crosspop_alt.npy (whole train, latest snapshots) up to the uint8 step"""
    for split in ('val', 'test'):
        for suffix in ('', '_alt'):
            ref = C.STORE / split / f'crosspop{suffix}.npy'
            if not ref.exists():
                log(f'sanity skipped: {ref} missing')
                continue
            a = np.load(ref).astype(np.float32)
            b = dequantize(np.load(C.STORE / split / f'crosspop_k0{suffix}.npy')).astype(np.float32)
            diff = np.abs(a - b).max()
            zero_mismatch = int(((a == 0) != (b == 0)).sum())
            log(f'sanity {split}{suffix}: max |k0 - crosspop| {diff:.4f}, zero pattern mismatches {zero_mismatch}')
            if diff > tol or zero_mismatch:
                raise SystemExit(f'agepop k0 does not reproduce {ref}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ages', type=int, nargs='+', default=list(AGES))
    ap.add_argument('--ks', type=int, nargs='+', default=list(VAL_KS))
    ap.add_argument('--chunk', type=int, default=32)
    ap.add_argument('--check_only', action='store_true')
    a = ap.parse_args()
    if a.check_only:
        check_k0()
    else:
        build(tuple(sorted(a.ages)), tuple(sorted(a.ks)), a.chunk)
