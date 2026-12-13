from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from ln import data as D


def item_map(store: Path, tags: list[str]) -> pl.DataFrame:
    """item -> a row of the part's table (smallest row index among the rows that carry the item)"""
    parts = []
    for t in tags:
        with np.load(store / t / 'cand.npz') as c:
            it, e = c['item'].astype(np.int64), c['eidx'].astype(np.int64)
        m = (e >= 0) & (it > 0)
        parts.append(pl.DataFrame({'it': it[m], 'e': e[m]}).group_by('it').agg(pl.col('e').min()))
        with np.load(store / t / 'hist.npz') as h:
            he = h['eidx'].astype(np.int64)
        hi = np.load(store / t / 'hitem.npy').astype(np.int64)
        assert len(hi) == len(he), f'{t}: hitem.npy does not match hist.npz'
        m = (he >= 0) & (hi > 0)
        parts.append(pl.DataFrame({'it': hi[m], 'e': he[m]}).group_by('it').agg(pl.col('e').min()))
    return pl.concat(parts).group_by('it').agg(pl.col('e').min()).sort('it')


def lookup(mp: pl.DataFrame, items: np.ndarray) -> np.ndarray:
    k = mp['it'].to_numpy()
    e = mp['e'].to_numpy()
    if len(k) == 0:
        return np.full(len(items), -1, np.int64)
    j = np.searchsorted(k, items).clip(0, len(k) - 1)
    return np.where(k[j] == items, e[j], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--store', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tags', default='', help='train tags (default: all 16)')
    a = ap.parse_args()
    store, out = Path(a.store), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ttags = a.tags.split(',') if a.tags else D.train_tags()
    train_map = item_map(store, ttags)
    print(f'train item map: {train_map.height} items', flush=True)
    man = {}
    for part, tags in (('train', ttags), ('val', ['val']), ('test', ['test'])):
        own = train_map if part == 'train' else item_map(store, tags)
        for t in tags:
            with np.load(store / t / 'hist.npz') as h:
                he = h['eidx'].astype(np.int64)
            hi = np.load(store / t / 'hitem.npy').astype(np.int64)
            miss = np.flatnonzero((he < 0) & (hi > 0))
            e_own = lookup(own, hi[miss])
            e_tr = lookup(train_map, hi[miss]) if part != 'train' else np.full(len(miss), -1)
            src = np.where(e_own >= 0, 0, np.where(e_tr >= 0, 1, -1))
            ok = src >= 0
            pos, loc = miss[ok], np.where(src == 0, e_own, e_tr)[ok]
            np.savez_compressed(
                out / f'{t}.npz', pos=pos.astype(np.int64), src=src[ok].astype(np.int8), loc=loc.astype(np.int64)
            )
            man[t] = dict(
                events=int(len(he)),
                missing=int((he < 0).sum()),
                missing_with_item=int(len(miss)),
                restored=int(ok.sum()),
                from_own=int((src == 0).sum()),
                from_train=int((src == 1).sum()),
            )
            print(
                f'{t}: events {len(he)}, without a vector {man[t]["missing"] / max(len(he), 1):.4f}, restored {ok.sum()} '
                f'({ok.sum() / max(man[t]["missing"], 1):.3f} of them; own {man[t]["from_own"]}, train {man[t]["from_train"]})',
                flush=True,
            )
    (out / 'MANIFEST.json').write_text(json.dumps(man, indent=1))
    print('written', out)


if __name__ == '__main__':
    main()
