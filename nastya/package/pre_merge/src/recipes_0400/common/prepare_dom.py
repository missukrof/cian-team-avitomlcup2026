from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl


def feed_hash(feed_ids: np.ndarray, seed: int = 0) -> np.ndarray:
    h = (np.asarray(feed_ids, dtype=np.uint64) + np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15)) * np.uint64(
        0xBF58476D1CE4E5B9
    )
    h ^= h >> np.uint64(31)
    return (h * np.uint64(0x94D049BB133111EB)) >> np.uint64(11)


def ensure_dom_tables(
    store: Path,
    dom_table: Path,
    train_tags: list[str] | None = None,
    *,
    name: str = 'e11',
    holdout: int = 30000,
    hold_min: float = 0.9,
    hold_min_m: int = 5,
    seed: int = 0,
) -> dict:
    store = Path(store)
    tags = train_tags or sorted(p.name for p in store.iterdir() if p.is_dir() and p.name.startswith('train_'))
    if all(
        (store / t / f'dom_{name}.npy').exists()
        and (store / t / f'order_w_{name}.npy').exists()
        and (store / t / f'hold_{name}.npy').exists()
        for t in tags
    ):
        return {'status': 'already_present', 'stores': len(tags)}

    tab = pl.read_parquet(dom_table, columns=['feed_id', 'p', 'pc']).select(
        pl.col('feed_id').cast(pl.Int64),
        pl.col('p').cast(pl.Float32),
        pl.col('pc').cast(pl.Float32),
    )

    cand = []
    for t in tags:
        st = store / t
        with np.load(st / 'feeds.npz') as fe, np.load(st / 'cand.npz') as c:
            fid, c_off, tgt = fe['feed_id'].astype(np.int64), fe['c_off'], c['tgt']
        q = pl.DataFrame({'feed_id': fid, '_i': np.arange(len(fid))})
        j = q.join(tab, on='feed_id', how='left').sort('_i')
        dom = np.nan_to_num(j['pc'].to_numpy().astype(np.float32), nan=0.0).clip(0.0, 1.0)
        ow = (1.0 - np.nan_to_num(j['p'].to_numpy().astype(np.float32), nan=0.0)).clip(0.0, 1.0)
        np.save(st / f'dom_{name}.npy', dom)
        np.save(st / f'order_w_{name}.npy', ow)

        m = np.diff(c_off)
        npos = np.add.reduceat(tgt.astype(np.int64), c_off[:-1]) if len(tgt) else np.zeros(len(m), np.int64)
        ok = np.flatnonzero((dom >= hold_min) & (npos > 0) & (m >= hold_min_m))
        cand.append((t, ok, feed_hash(fid[ok], seed), len(m)))

    keys = np.concatenate([k for _, _, k, _ in cand]) if cand else np.zeros(0, np.uint64)
    k_use = min(int(holdout), len(keys))
    cut = np.partition(keys, k_use - 1)[k_use - 1] if k_use > 0 else np.uint64(0)
    tot_hold = 0
    for t, ok, k, nf in cand:
        hold = np.zeros(nf, dtype=np.bool_)
        if k_use > 0 and len(ok):
            hold[ok[k <= cut]] = True
        tot_hold += int(hold.sum())
        np.save(store / t / f'hold_{name}.npy', hold)

    meta = {'status': 'built', 'stores': len(tags), 'eligible': int(len(keys)), 'holdout': tot_hold}
    (store / f'domain_{name}_r0400.json').write_text(json.dumps(meta, indent=2))
    print(
        f'[prepare_dom] built dom/order_w/hold_{name} across {len(tags)} train stores (holdout={tot_hold})', flush=True
    )
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--store', required=True)
    ap.add_argument('--dom-table', required=True)
    ap.add_argument('--holdout', type=int, default=30000)
    a = ap.parse_args(argv)
    ensure_dom_tables(Path(a.store), Path(a.dom_table), holdout=a.holdout)


if __name__ == '__main__':
    main()
