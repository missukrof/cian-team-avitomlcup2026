from __future__ import annotations

import argparse
import json
import time

import numpy as np
import polars as pl

from avito_ranker_v2 import common as C

H_COLS = ['history__item_id', 'history__item_id__embedding_idx', 'history__category_id', 'history__event_type']


def _flat(df: pl.DataFrame, col: str, dtype) -> np.ndarray:
    return df[col].explode().drop_nulls().to_numpy().astype(dtype)


def read_histories(files: list, with_rows: bool = True, log=print) -> dict:
    """feeds of the raw files and their histories as flat arrays (newest first, as stored)"""
    meta, parts = [], {k: [] for k in ('item', 'eidx', 'cat', 'typ')}
    for n, f in enumerate(files):
        df = pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp'] + (H_COLS if with_rows else H_COLS[:1]))
        meta.append(
            (
                df['feed_id'].to_numpy().astype(np.int64),
                df['user_id'].to_numpy().astype(np.int64),
                df['timestamp'].to_numpy().astype(np.int64),
                df[H_COLS[0]].list.len().fill_null(0).to_numpy().astype(np.int64),
            )
        )
        parts['item'].append(_flat(df, H_COLS[0], np.int32))
        if with_rows:
            for key, col, dt in (
                ('eidx', H_COLS[1], np.int32),
                ('cat', H_COLS[2], np.int8),
                ('typ', H_COLS[3], np.int8),
            ):
                parts[key].append(_flat(df, col, dt))
        if (n + 1) % 64 == 0:
            log(f'read {n + 1}/{len(files)} files')
    out = {k: np.concatenate([m[i] for m in meta]) for i, k in enumerate(('feed_id', 'user', 'ts', 'n'))}
    out['off'] = np.r_[0, np.cumsum(out['n'])]
    out.update({k: np.concatenate(v) for k, v in parts.items() if v})
    if with_rows and not (len(out['item']) == len(out['eidx']) == len(out['cat']) == len(out['typ']) == out['off'][-1]):
        raise ValueError('history columns of the raw files have different lengths')
    return out


def recover(own: np.ndarray, items: np.ndarray, eidx: np.ndarray, xlen: int) -> np.ndarray:
    """positions (into the concatenated source events, in their order) of the recovered events: a content vector, an item absent
    from the feed's own window, the first occurrence of each item, at most xlen"""
    keep = np.flatnonzero((eidx >= 0) & ~np.isin(items, own))
    if not len(keep):
        return keep
    _, first = np.unique(items[keep], return_index=True)
    return keep[np.sort(first)[:xlen]]


def build(name: str, stores: list, xlen: int = 128, k_feeds: int = 3, log=print) -> dict:
    tr = read_histories(C.impression_files('train'), log=log)
    order = np.lexsort((tr['feed_id'], tr['ts'], tr['user']))
    key = (tr['user'][order] << np.int64(32)) | tr['ts'][order]
    row_of = dict(zip(tr['feed_id'].tolist(), range(len(tr['feed_id']))))
    off, meta = tr['off'], {}
    own_other = {}
    for split in ('val', 'test'):
        if any(s == split for s in stores):
            h = read_histories(C.impression_files(split), with_rows=False, log=log)
            own_other[split] = (dict(zip(h['feed_id'].tolist(), range(len(h['feed_id'])))), h['off'], h['item'])
    for s in stores:
        with np.load(C.STORE / s / 'feeds.npz') as fe:
            feed_id, user, ts = (
                fe['feed_id'].astype(np.int64),
                fe['user_id'].astype(np.int64),
                fe['ts'].astype(np.int64),
            )
        split = 'train' if s.startswith('train') else s
        pos = np.searchsorted(key, (user << np.int64(32)) | ts, side='left')
        counts = np.zeros(len(feed_id), np.int64)
        out_e, out_c, out_t = [], [], []
        for i in range(len(feed_id)):
            if user[i] <= 0:
                continue
            src = [
                order[p]
                for p in range(pos[i] - 1, max(pos[i] - 1 - k_feeds, -1), -1)
                if tr['user'][order[p]] == user[i]
            ]
            if not src:
                continue
            if split == 'train':
                r = row_of[int(feed_id[i])]
                own = tr['item'][off[r] : off[r + 1]]
            else:
                rows, o_off, o_item = own_other[split]
                r = rows[int(feed_id[i])]
                own = o_item[o_off[r] : o_off[r + 1]]
            sl = [slice(off[r], off[r + 1]) for r in src]
            items = np.concatenate([tr['item'][x] for x in sl])
            eidx = np.concatenate([tr['eidx'][x] for x in sl])
            take = recover(own, items, eidx, xlen)
            if len(take):
                counts[i] = len(take)
                out_e.append(eidx[take])
                out_c.append(np.concatenate([tr['cat'][x] for x in sl])[take])
                out_t.append(np.concatenate([tr['typ'][x] for x in sl])[take])
        cat = lambda parts, dt: np.concatenate(parts).astype(dt) if parts else np.zeros(0, dt)
        np.savez(
            C.STORE / s / f'xhist_{name}.npz',
            x_off=np.r_[0, np.cumsum(counts)].astype(np.int64),
            eidx=cat(out_e, np.int32),
            cat=cat(out_c, np.int8),
            typ=cat(out_t, np.int8),
        )
        named = user > 0
        meta[s] = {
            'feeds': len(feed_id),
            'named': int(named.sum()),
            'covered': int((counts > 0).sum()),
            'covered_share_of_named': round(float((counts[named] > 0).mean()), 4) if named.any() else 0.0,
            'events': int(counts.sum()),
            'median_events_covered': float(np.median(counts[counts > 0])) if (counts > 0).any() else 0.0,
        }
        log(f'{s}: xhist_{name}.npz {meta[s]}')
    (C.STORE / f'xhist_{name}.json').write_text(
        json.dumps({'name': name, 'xlen': xlen, 'feeds': k_feeds, 'stores': meta}, indent=1)
    )
    return meta


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('name')
    ap.add_argument('--xlen', type=int, default=128)
    ap.add_argument('--feeds', type=int, default=3, help='nearest earlier train feeds of the user that are read')
    ap.add_argument('--train', action='append', default=None)
    ap.add_argument('--no_eval', action='store_true', help='skip the val / test stores')
    a = ap.parse_args(argv)
    t0 = time.time()
    stores = (a.train or [f'train_{i}_{i + 32}' for i in range(0, 512, 32)]) + ([] if a.no_eval else ['val', 'test'])
    build(a.name, stores, a.xlen, a.feeds, log=lambda m: print(f'[{time.time() - t0:6.0f}s] xhist: {m}', flush=True))


if __name__ == '__main__':
    main()
